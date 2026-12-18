#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from models.modules.tri_context_block import TriContextBlock


AA_VOCAB_SIZE = 32
REGION_VOCAB_SIZE = 32
CHAIN_ROLE_VOCAB_SIZE = 8
MASK_TOKEN_ID = 21




def _clamp_delta_norm(delta: torch.Tensor, max_norm: float) -> torch.Tensor:
    """Clamp per-residue coordinate update norm for [N,3] or [N,4,3]."""
    if max_norm is None or max_norm <= 0:
        return delta
    shape = delta.shape
    flat = delta.reshape(delta.shape[0], -1)
    norm = torch.norm(flat, dim=-1, keepdim=True)
    scale = torch.clamp(float(max_norm) / (norm + 1e-8), max=1.0)
    return (flat * scale).reshape(shape)

class SparsePairInitializer(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, pair_dim: int):
        super().__init__()
        self.edge_proj = nn.Linear(edge_dim + 1, pair_dim)
        self.node_pair_proj = nn.Linear(node_dim * 2, pair_dim)
        self.out_ln = nn.LayerNorm(pair_dim)

    def forward(self, h, node_pos, edge_index, edge_scalar):
        if edge_index.numel() == 0:
            return h.new_zeros((0, self.out_ln.normalized_shape[0]))
        src, dst = edge_index
        dist = torch.norm(node_pos[src] - node_pos[dst], dim=-1, keepdim=True)
        z = self.node_pair_proj(torch.cat([h[src], h[dst]], dim=-1)) + self.edge_proj(torch.cat([edge_scalar, dist], dim=-1))
        return self.out_ln(z)


class StructureHeadV35(nn.Module):
    """
    Coarse structure head conditioned on node + pair + global.
    """

    def __init__(self, node_dim: int, pair_dim: int, global_dim: int):
        super().__init__()
        self.pair_to_node = nn.Linear(pair_dim, node_dim)
        self.global_to_node = nn.Linear(global_dim, node_dim)

        self.ca_delta = nn.Sequential(
            nn.Linear(node_dim * 3, node_dim),
            nn.GELU(),
            nn.Linear(node_dim, 3),
        )
        self.bb_delta = nn.Sequential(
            nn.Linear(node_dim * 3, node_dim),
            nn.GELU(),
            nn.Linear(node_dim, 12),
        )

    def forward(self, h, z, g, edge_index, node_pos, bb_coords, update_mask):
        src, dst = edge_index
        node_pair = torch.zeros((h.size(0), z.size(-1)), device=h.device, dtype=h.dtype)
        node_pair.index_add_(0, dst, z)
        pair_feat = self.pair_to_node(node_pair)
        global_feat = self.global_to_node(g.expand(h.size(0), -1))

        fused = torch.cat([h, pair_feat, global_feat], dim=-1)
        d_ca = self.ca_delta(fused)
        d_bb = self.bb_delta(fused).view(-1, 4, 3)

        update_f = update_mask.float().unsqueeze(-1)
        update_bb = update_mask.float().view(-1, 1, 1)

        new_node_pos = node_pos + d_ca * update_f
        new_bb_coords = bb_coords + d_bb * update_bb
        return new_node_pos, new_bb_coords


class TinyTheraEncoder(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 8, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.ln = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor):
        h = self.encoder(x, src_key_padding_mask=padding_mask)
        h = self.ln(h)
        valid = (~padding_mask).float().unsqueeze(-1)
        pooled = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return pooled, h


class PairAwareDiffusionRefiner(nn.Module):
    """
    Inlined here to keep v3.5 self-contained in case you prefer fewer files.
    """

    def __init__(self, node_dim: int, pair_dim: int, global_dim: int, hidden_dim: int = 256, max_step: float = 2.0):
        super().__init__()
        self.max_step = float(max_step)
        self.max_bb_step = float(max_step) * 2.0

        self.time_mlp = nn.Sequential(
            nn.Linear(1, 16),
            nn.GELU(),
            nn.Linear(16, 16),
        )

        self.pair_to_node = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, node_dim),
        )

        self.node_fuse = nn.Sequential(
            nn.Linear(node_dim * 2 + global_dim + 16 + 3 + 12, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

        self.pos_head = nn.Linear(hidden_dim, 3)
        self.bb_head = nn.Linear(hidden_dim, 12)

    def forward(self, h, pair_ctx, g, edge_index, node_pos, bb_coords, t_scalar: float):
        N = h.size(0)
        src, dst = edge_index

        pair_msg = self.pair_to_node(pair_ctx)
        node_pair = torch.zeros((N, pair_msg.size(-1)), device=h.device, dtype=h.dtype)
        node_pair.index_add_(0, dst, pair_msg)

        t = torch.full((N, 1), float(t_scalar), device=h.device, dtype=h.dtype)
        t_feat = self.time_mlp(t)
        g_feat = g.expand(N, -1)

        x = torch.cat([h, node_pair, g_feat, t_feat, node_pos, bb_coords.reshape(N, 12)], dim=-1)
        fused = self.node_fuse(x)

        d_pos = self.pos_head(fused)
        d_bb = self.bb_head(fused).view(-1, 4, 3)

        d_pos = _clamp_delta_norm(d_pos, self.max_step)
        d_bb = _clamp_delta_norm(d_bb, self.max_bb_step)
        return d_pos, d_bb


class JointSeqStructTransformerV35(nn.Module):
    """
    v3.5:
      - tri-context encoder (node + pair + global)
      - recycle x 3
      - pair-aware diffusion refinement
      - same output interface as v2/v3 for downstream OpenMM + rerank
    """

    def __init__(
        self,
        d_model: int = 256,
        pair_dim: int = 64,
        global_dim: int = 64,
        n_heads: int = 8,
        n_layers: int = 6,
        edge_dim: int = 5,
        scalar_dim: int = 7,
        plm_dim: int = 1280,
        epitope_dim: int = 4,
        dropout: float = 0.1,
        recycle_steps: int = 3,
        diffusion_steps: int = 2,
        edge_chunk_size: int = 12000,
        diffusion_max_step: float = 2.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.pair_dim = pair_dim
        self.global_dim = global_dim
        self.recycle_steps = recycle_steps
        self.diffusion_steps = diffusion_steps
        self.diffusion_max_step = float(diffusion_max_step)

        self.aa_emb = nn.Embedding(AA_VOCAB_SIZE, d_model)
        self.region_emb = nn.Embedding(REGION_VOCAB_SIZE, d_model)
        self.chain_emb = nn.Embedding(CHAIN_ROLE_VOCAB_SIZE, d_model)

        self.scalar_proj = nn.Linear(scalar_dim, d_model)
        self.plm_proj = nn.Linear(plm_dim, d_model)
        self.epi_proj = nn.Linear(epitope_dim, d_model)

        self.input_ln = nn.LayerNorm(d_model)
        self.input_drop = nn.Dropout(dropout)

        self.pair_init = SparsePairInitializer(d_model, edge_dim, pair_dim)

        self.global_init = nn.Sequential(
            nn.Linear(d_model + pair_dim, global_dim),
            nn.GELU(),
            nn.Linear(global_dim, global_dim),
            nn.LayerNorm(global_dim),
        )

        self.blocks = nn.ModuleList([
            TriContextBlock(
                node_dim=d_model,
                pair_dim=pair_dim,
                global_dim=global_dim,
                edge_dim=edge_dim,
                n_heads=n_heads,
                dropout=dropout,
                edge_chunk_size=edge_chunk_size,
            )
            for _ in range(n_layers)
        ])

        self.struct_head = StructureHeadV35(d_model, pair_dim, global_dim)
        self.diffusion_head = PairAwareDiffusionRefiner(d_model, pair_dim, global_dim, max_step=diffusion_max_step)

        self.aa_head = nn.Linear(d_model, 21)
        self.contact_head = nn.Linear(d_model, 1)
        self.paratope_head = nn.Linear(d_model, 1)

        self.thera_seq_encoder = TinyTheraEncoder(d_model, n_heads=n_heads, n_layers=2, dropout=dropout)
        self.thera_misc_proj = nn.Linear(4, d_model)
        self.thera_fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.thera_approved_head = nn.Linear(d_model, 1)
        self.thera_active_head = nn.Linear(d_model, 1)

    def build_input_h(self, batch: Dict[str, torch.Tensor]):
        seq_tokens = batch.get("seq_tokens_masked", batch["seq_tokens"]).long()
        node_scalar = batch.get("node_scalar_masked", batch["node_scalar"]).float()

        node_plm_emb = batch.get("node_plm_emb_masked", batch.get("node_plm_emb", None))
        plm_term = 0.0 if node_plm_emb is None else self.plm_proj(node_plm_emb.float())

        node_epitope_feat = batch.get("node_epitope_feat_masked", batch.get("node_epitope_feat", None))
        epi_term = 0.0 if node_epitope_feat is None else self.epi_proj(node_epitope_feat.float())

        h = (
            self.aa_emb(seq_tokens)
            + self.region_emb(batch["region_ids"].long())
            + self.chain_emb(batch["chain_role_ids"].long())
            + self.scalar_proj(node_scalar)
            + plm_term
            + epi_term
        )
        h = self.input_ln(h)
        h = self.input_drop(h)
        return h

    def _run_one_pass(self, h, node_pos, bb_coords, batch):
        edge_index = batch["edge_index"].long()
        edge_scalar = batch["edge_scalar"].float()
        chain_role_ids = batch["chain_role_ids"].long()
        node_mask_design = batch["node_mask_design"].bool()
        cdr_mask = batch["cdr_mask"].bool()
        epitope_mask = batch["epitope_mask"].bool() if "epitope_mask" in batch else None

        z = self.pair_init(h, node_pos, edge_index, edge_scalar)

        h_pool = h.mean(dim=0, keepdim=True)
        if z.numel() == 0:
            z_pool = h.new_zeros((1, self.pair_dim))
        else:
            z_pool = z.mean(dim=0, keepdim=True)
        g = self.global_init(torch.cat([h_pool, z_pool], dim=-1))

        last_pair_ctx = None
        for blk in self.blocks:
            h, z, g, pair_ctx = blk(
                h=h,
                z=z,
                g=g,
                edge_index=edge_index,
                node_pos=node_pos,
                edge_scalar=edge_scalar,
                chain_role_ids=chain_role_ids,
                node_mask_design=node_mask_design,
                cdr_mask=cdr_mask,
                epitope_mask=epitope_mask,
            )
            last_pair_ctx = pair_ctx

        update_mask = cdr_mask | node_mask_design
        node_pos_coarse, bb_coords_coarse = self.struct_head(h, z, g, edge_index, node_pos, bb_coords, update_mask)

        return h, z, g, last_pair_ctx, node_pos_coarse, bb_coords_coarse


    def _pseudo_bb_from_ca(self, node_pos: torch.Tensor) -> torch.Tensor:
        offsets = node_pos.new_tensor([
            [-0.52, 1.20, 0.00],
            [0.00, 0.00, 0.00],
            [1.52, 0.00, 0.00],
            [2.05, 0.55, 0.00],
        ])
        return node_pos[:, None, :] + offsets[None, :, :]

    def _safe_structure_inputs(self, batch: Dict[str, torch.Tensor]):
        """Always prefer leakage-safe masked structural inputs.

        node_pos / bb_coords remain true labels in the batch. Forward must use
        node_pos_input / bb_coords_input when present. If bb_coords_input is
        absent, create a pseudo backbone from node_pos_input rather than falling
        back to true bb_coords.
        """
        if "node_pos_input" in batch:
            node_pos = batch["node_pos_input"].float()
        else:
            node_pos = batch["node_pos"].float()

        if "bb_coords_input" in batch:
            bb_coords = batch["bb_coords_input"].float()
        elif "bb_coords" in batch and "node_pos_input" not in batch:
            # Fallback for old code paths only. Proper training/inference should
            # call prepare_graph_inputs() first.
            bb_coords = batch["bb_coords"].float()
        else:
            bb_coords = self._pseudo_bb_from_ca(node_pos)
        return node_pos, bb_coords

    def forward_graph(self, batch: Dict[str, torch.Tensor]):
        h = self.build_input_h(batch)

        node_pos, bb_coords = self._safe_structure_inputs(batch)

        recycle_aux = []
        for r in range(self.recycle_steps):
            h, z, g, pair_ctx, node_pos_coarse, bb_coords_coarse = self._run_one_pass(h, node_pos, bb_coords, batch)
            node_pos = node_pos_coarse
            bb_coords = bb_coords_coarse
            recycle_aux.append({
                "node_pos": node_pos,
                "bb_coords": bb_coords,
            })

        update_mask = batch["cdr_mask"].bool() | batch["node_mask_design"].bool()

        node_pos_ref = node_pos
        bb_coords_ref = bb_coords
        diffusion_aux = []

        for s in range(self.diffusion_steps):
            t_scalar = 1.0 - float(s) / max(self.diffusion_steps, 1)
            d_pos, d_bb = self.diffusion_head(
                h=h,
                pair_ctx=pair_ctx,
                g=g,
                edge_index=batch["edge_index"].long(),
                node_pos=node_pos_ref,
                bb_coords=bb_coords_ref,
                t_scalar=t_scalar,
            )

            update_f = update_mask.float().unsqueeze(-1)
            update_bb = update_mask.float().view(-1, 1, 1)

            node_pos_ref = node_pos_ref + d_pos * update_f
            bb_coords_ref = bb_coords_ref + d_bb * update_bb
            diffusion_aux.append({
                "node_pos": node_pos_ref,
                "bb_coords": bb_coords_ref,
            })

        aa_logits = self.aa_head(h)
        contact_logits = self.contact_head(h).squeeze(-1)
        paratope_logits = self.paratope_head(h).squeeze(-1)

        antibody_mask = batch["chain_role_ids"].long() <= 1
        if antibody_mask.sum() > 0:
            g_ab = h[antibody_mask].mean(dim=0, keepdim=True)
        else:
            g_ab = h.mean(dim=0, keepdim=True)

        dev_app_logit = self.thera_approved_head(g_ab).view(-1)
        dev_act_logit = self.thera_active_head(g_ab).view(-1)
        dev_proxy = 0.5 * torch.sigmoid(dev_app_logit) + 0.5 * torch.sigmoid(dev_act_logit)

        return {
            "hidden": h,
            "pair": z,
            "pair_ctx": pair_ctx,
            "global_state": g,
            "aa_logits": aa_logits,
            "contact_logits": contact_logits,
            "paratope_logits": paratope_logits,
            "node_pos_coarse": node_pos,
            "bb_coords_coarse": bb_coords,
            "node_pos_pred": node_pos_ref,
            "bb_coords_pred": bb_coords_ref,
            "recycle_aux": recycle_aux,
            "diffusion_aux": diffusion_aux,
            "dev_approved_logit": dev_app_logit,
            "dev_active_logit": dev_act_logit,
            "dev_proxy_raw": dev_proxy.view(-1),
        }

    def forward_thera(self, batch: Dict[str, torch.Tensor]):
        seq_tokens = batch["seq_tokens"].long()
        padding_mask = batch["padding_mask"].bool()
        misc_feat = batch["misc_feat"].float()

        x = self.aa_emb(seq_tokens)
        pooled, _ = self.thera_seq_encoder(x, padding_mask)
        misc = self.thera_misc_proj(misc_feat)
        h = self.thera_fuse(torch.cat([pooled, misc], dim=-1))

        app = self.thera_approved_head(h).squeeze(-1)
        act = self.thera_active_head(h).squeeze(-1)
        dev_proxy = 0.5 * torch.sigmoid(app) + 0.5 * torch.sigmoid(act)

        return {
            "approved_logit": app,
            "active_logit": act,
            "dev_proxy_raw": dev_proxy,
        }

    def forward(self, batch: Dict[str, torch.Tensor], mode: str = "graph"):
        if mode == "graph":
            return self.forward_graph(batch)
        elif mode == "thera":
            return self.forward_thera(batch)
        raise ValueError(f"Unknown mode: {mode}")

