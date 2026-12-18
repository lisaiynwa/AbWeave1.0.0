#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import math
import torch
import torch.nn as nn


def segment_softmax(dst: torch.Tensor, logits: torch.Tensor, n_nodes: int, eps: float = 1e-8):
    E, H = logits.shape
    device = logits.device

    max_per_dst = torch.full((n_nodes, H), -1e9, device=device, dtype=logits.dtype)
    max_per_dst.scatter_reduce_(
        0,
        dst[:, None].expand(E, H),
        logits,
        reduce="amax",
        include_self=True,
    )
    stable = logits - max_per_dst[dst]
    exp_logits = stable.exp()

    sum_per_dst = torch.zeros((n_nodes, H), device=device, dtype=logits.dtype)
    sum_per_dst.index_add_(0, dst, exp_logits)
    return exp_logits / (sum_per_dst[dst] + eps)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class InterfaceAwarePairProjector(nn.Module):
    """
    Build enhanced pair context from:
      - sparse pair z_ij
      - global g
      - chain roles
      - design / cdr masks
      - edge scalar
      - geometric distance bucket
    """

    def __init__(
        self,
        pair_dim: int,
        global_dim: int,
        edge_dim: int,
        chain_role_vocab: int = 8,
        dist_n_buckets: int = 16,
        out_dim: int = 128,
    ):
        super().__init__()
        self.dist_n_buckets = dist_n_buckets
        self.chain_role_vocab = int(chain_role_vocab)

        self.chain_pair_emb = nn.Embedding(chain_role_vocab * chain_role_vocab, 16)
        self.dist_emb = nn.Embedding(dist_n_buckets, 16)

        in_dim = (
            pair_dim
            + global_dim
            + edge_dim
            + 16  # chain-pair
            + 16  # dist bucket
            + 6   # mask features
        )
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(
        self,
        z: torch.Tensor,
        g: torch.Tensor,
        edge_scalar: torch.Tensor,
        edge_index: torch.Tensor,
        node_pos: torch.Tensor,
        chain_role_ids: torch.Tensor,
        node_mask_design: torch.Tensor,
        cdr_mask: torch.Tensor,
        epitope_mask: torch.Tensor | None = None,
    ):
        src, dst = edge_index
        g_e = g.expand(z.size(0), -1)

        src_role = chain_role_ids[src].long()
        dst_role = chain_role_ids[dst].long()
        pair_role = src_role * self.chain_role_vocab + dst_role
        pair_role = pair_role.clamp(max=self.chain_pair_emb.num_embeddings - 1)
        chain_pair_feat = self.chain_pair_emb(pair_role)

        dist = torch.norm(node_pos[src] - node_pos[dst], dim=-1)
        # 0~20A bucket
        dist_bucket = torch.clamp((dist / 20.0 * self.dist_n_buckets).long(), 0, self.dist_n_buckets - 1)
        dist_feat = self.dist_emb(dist_bucket)

        src_design = node_mask_design[src].float().unsqueeze(-1)
        dst_design = node_mask_design[dst].float().unsqueeze(-1)
        src_cdr = cdr_mask[src].float().unsqueeze(-1)
        dst_cdr = cdr_mask[dst].float().unsqueeze(-1)

        if epitope_mask is None:
            src_epi = torch.zeros_like(src_design)
            dst_epi = torch.zeros_like(dst_design)
        else:
            src_epi = epitope_mask[src].float().unsqueeze(-1)
            dst_epi = epitope_mask[dst].float().unsqueeze(-1)

        mask_feat = torch.cat([src_design, dst_design, src_cdr, dst_cdr, src_epi, dst_epi], dim=-1)

        pair_ctx = torch.cat(
            [
                z,
                g_e,
                edge_scalar,
                chain_pair_feat,
                dist_feat,
                mask_feat,
            ],
            dim=-1,
        )
        return self.proj(pair_ctx)


class TriContextBlock(nn.Module):
    """
    Node + Pair + Global block with:
      - sparse pair-conditioned attention
      - interface-aware pair update
      - memory-efficient chunked pair MLP
    """

    def __init__(
        self,
        node_dim: int,
        pair_dim: int,
        global_dim: int,
        edge_dim: int,
        n_heads: int = 8,
        dropout: float = 0.1,
        edge_chunk_size: int = 12000,
    ):
        super().__init__()
        assert node_dim % n_heads == 0

        self.node_dim = node_dim
        self.pair_dim = pair_dim
        self.global_dim = global_dim
        self.edge_dim = edge_dim
        self.n_heads = n_heads
        self.head_dim = node_dim // n_heads
        self.edge_chunk_size = edge_chunk_size

        self.norm_h = nn.LayerNorm(node_dim)
        self.norm_z = nn.LayerNorm(pair_dim)
        self.norm_g = nn.LayerNorm(global_dim)

        self.q_proj = nn.Linear(node_dim, node_dim)
        self.k_proj = nn.Linear(node_dim, node_dim)
        self.v_proj = nn.Linear(node_dim, node_dim)

        self.pair_projector = InterfaceAwarePairProjector(
            pair_dim=pair_dim,
            global_dim=global_dim,
            edge_dim=edge_dim,
            out_dim=pair_dim,
        )

        self.edge_bias_proj = nn.Linear(pair_dim, n_heads)
        self.edge_val_proj = nn.Linear(pair_dim, node_dim)

        self.o_proj = nn.Linear(node_dim, node_dim)
        self.ffn_h = FeedForward(node_dim, node_dim * 4, dropout=dropout)

        self.pair_update = nn.Sequential(
            nn.Linear(node_dim * 2 + pair_dim * 2 + 1, pair_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pair_dim, pair_dim),
        )

        self.global_from_h = nn.Sequential(
            nn.Linear(node_dim, global_dim),
            nn.GELU(),
            nn.Linear(global_dim, global_dim),
        )
        self.global_from_z = nn.Sequential(
            nn.Linear(pair_dim, global_dim),
            nn.GELU(),
            nn.Linear(global_dim, global_dim),
        )
        self.global_update = nn.Sequential(
            nn.Linear(global_dim * 3, global_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(global_dim, global_dim),
        )

        self.dropout = nn.Dropout(dropout)

    def _pair_update_chunked(self, h, z, pair_ctx, edge_index, node_pos):
        src, dst = edge_index
        E = z.size(0)
        if E == 0:
            return z
        out_chunks = []

        for start in range(0, E, self.edge_chunk_size):
            end = min(start + self.edge_chunk_size, E)

            src_c = src[start:end]
            dst_c = dst[start:end]
            z_c = z[start:end]
            pctx_c = pair_ctx[start:end]

            dist_c = torch.norm(node_pos[src_c] - node_pos[dst_c], dim=-1, keepdim=True)
            pair_input = torch.cat([h[src_c], h[dst_c], z_c, pctx_c, dist_c], dim=-1)
            dz_c = self.pair_update(pair_input)
            out_chunks.append(z_c + dz_c)

        z_new = torch.cat(out_chunks, dim=0)
        return self.norm_z(z_new)

    def forward(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        g: torch.Tensor,
        edge_index: torch.Tensor,
        node_pos: torch.Tensor,
        edge_scalar: torch.Tensor,
        chain_role_ids: torch.Tensor,
        node_mask_design: torch.Tensor,
        cdr_mask: torch.Tensor,
        epitope_mask: torch.Tensor | None = None,
    ):
        N = h.size(0)
        src, dst = edge_index

        h_norm = self.norm_h(h)
        z_norm = self.norm_z(z)
        g_norm = self.norm_g(g)

        pair_ctx = self.pair_projector(
            z=z_norm,
            g=g_norm,
            edge_scalar=edge_scalar,
            edge_index=edge_index,
            node_pos=node_pos,
            chain_role_ids=chain_role_ids,
            node_mask_design=node_mask_design,
            cdr_mask=cdr_mask,
            epitope_mask=epitope_mask,
        )

        q = self.q_proj(h_norm).view(N, self.n_heads, self.head_dim)
        k = self.k_proj(h_norm).view(N, self.n_heads, self.head_dim)
        v = self.v_proj(h_norm).view(N, self.n_heads, self.head_dim)

        q_dst = q[dst]
        k_src = k[src]
        v_src = v[src]

        edge_bias = self.edge_bias_proj(pair_ctx)
        edge_val = self.edge_val_proj(pair_ctx).view(-1, self.n_heads, self.head_dim)

        logits = (q_dst * k_src).sum(-1) / math.sqrt(self.head_dim) + edge_bias
        attn = segment_softmax(dst, logits, n_nodes=N)

        msg = attn.unsqueeze(-1) * (v_src + edge_val)
        agg = torch.zeros((N, self.n_heads, self.head_dim), device=h.device, dtype=h.dtype)
        agg.index_add_(0, dst, msg)
        agg = agg.reshape(N, self.node_dim)

        h = h + self.dropout(self.o_proj(agg))
        h = h + self.ffn_h(self.norm_h(h))

        z = self._pair_update_chunked(h, z, pair_ctx, edge_index, node_pos)

        h_pool = h.mean(dim=0, keepdim=True)
        z_pool = z.mean(dim=0, keepdim=True) if z.numel() > 0 else torch.zeros((1, self.pair_dim), device=h.device, dtype=h.dtype)

        g_msg = self.global_update(
            torch.cat(
                [
                    g_norm,
                    self.global_from_h(h_pool),
                    self.global_from_z(z_pool),
                ],
                dim=-1,
            )
        )
        g = self.norm_g(g + g_msg)

        return h, z, g, pair_ctx
