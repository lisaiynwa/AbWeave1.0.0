#!/usr/bin/env python3
"""
Runtime-only controlled gates for AbWeave ablations.

This module does not edit the production model files. It binds alternative
forward methods only to the instantiated model for node_only/node_pair.

Full/recycle/no_interface/no_oas/no_pairdist retain the production model
forward implementation unchanged (except recycle_steps is a normal constructor
argument for recycle1).

Pair/global gates remove dynamic information paths while retaining tensor
dimensions and nominal parameterization:
- pair off: no pair-conditioned attention bias/value, no pair update, exact-zero
  pair contribution to coarse/refinement heads.
- global off: exact-zero global state and exact-zero global contribution to
  pair/coarse/refinement paths.
"""
from __future__ import annotations
import math
import types
import torch

def _segment_softmax(dst: torch.Tensor, logits: torch.Tensor, n_nodes: int, eps: float = 1e-8):
    E, H = logits.shape
    max_per_dst = torch.full((n_nodes, H), -1e9, device=logits.device, dtype=logits.dtype)
    max_per_dst.scatter_reduce_(0, dst[:, None].expand(E, H), logits, reduce="amax", include_self=True)
    stable = logits - max_per_dst[dst]
    exp_logits = stable.exp()
    sum_per_dst = torch.zeros((n_nodes, H), device=logits.device, dtype=logits.dtype)
    sum_per_dst.index_add_(0, dst, exp_logits)
    return exp_logits / (sum_per_dst[dst] + eps)

def _clamp_delta_norm(delta: torch.Tensor, max_norm):
    if max_norm is None or float(max_norm) <= 0:
        return delta
    shape = delta.shape
    flat = delta.reshape(delta.shape[0], -1)
    norm = torch.norm(flat, dim=-1, keepdim=True)
    scale = torch.clamp(float(max_norm) / (norm + 1e-8), max=1.0)
    return (flat * scale).reshape(shape)

def _block_forward(self, h, z, g, edge_index, node_pos, edge_scalar,
                   chain_role_ids, node_mask_design, cdr_mask, epitope_mask=None):
    use_pair = bool(getattr(self, "_ablation_use_pair_context", True))
    use_global = bool(getattr(self, "_ablation_use_global_context", True))
    N = h.size(0)
    src, dst = edge_index
    E = int(edge_index.shape[1])

    h_norm = self.norm_h(h)
    z_norm = self.norm_z(z)
    g_norm = self.norm_g(g) if use_global else torch.zeros_like(g)

    if use_pair:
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
        edge_bias = self.edge_bias_proj(pair_ctx)
        edge_val = self.edge_val_proj(pair_ctx).view(-1, self.n_heads, self.head_dim)
    else:
        # Exact bypass: do not feed zeros through biased linear layers.
        pair_ctx = h.new_zeros((E, self.pair_dim))
        edge_bias = h.new_zeros((E, self.n_heads))
        edge_val = h.new_zeros((E, self.n_heads, self.head_dim))

    q = self.q_proj(h_norm).view(N, self.n_heads, self.head_dim)
    k = self.k_proj(h_norm).view(N, self.n_heads, self.head_dim)
    v = self.v_proj(h_norm).view(N, self.n_heads, self.head_dim)
    logits = (q[dst] * k[src]).sum(-1) / math.sqrt(self.head_dim) + edge_bias
    attn = _segment_softmax(dst, logits, n_nodes=N)
    msg = attn.unsqueeze(-1) * (v[src] + edge_val)
    agg = torch.zeros((N, self.n_heads, self.head_dim), device=h.device, dtype=h.dtype)
    agg.index_add_(0, dst, msg)
    agg = agg.reshape(N, self.node_dim)

    h = h + self.dropout(self.o_proj(agg))
    h = h + self.ffn_h(self.norm_h(h))

    if use_pair:
        z = self._pair_update_chunked(h, z, pair_ctx, edge_index, node_pos)
    else:
        z = torch.zeros_like(z)

    if use_global:
        h_pool = h.mean(dim=0, keepdim=True)
        h_term = self.global_from_h(h_pool)
        if use_pair and z.numel() > 0:
            z_pool = z.mean(dim=0, keepdim=True)
            z_term = self.global_from_z(z_pool)
        else:
            z_term = torch.zeros_like(h_term)
        g_msg = self.global_update(torch.cat([g_norm, h_term, z_term], dim=-1))
        g = self.norm_g(g + g_msg)
    else:
        g = torch.zeros_like(g)

    return h, z, g, pair_ctx

def _model_run_one_pass(self, h, node_pos, bb_coords, batch):
    use_pair = bool(getattr(self, "_ablation_use_pair_context", True))
    use_global = bool(getattr(self, "_ablation_use_global_context", True))
    edge_index = batch["edge_index"].long()
    edge_scalar = batch["edge_scalar"].float()
    chain_role_ids = batch["chain_role_ids"].long()
    node_mask_design = batch["node_mask_design"].bool()
    cdr_mask = batch["cdr_mask"].bool()
    epitope_mask = batch["epitope_mask"].bool() if "epitope_mask" in batch else None

    if use_pair:
        z = self.pair_init(h, node_pos, edge_index, edge_scalar)
    else:
        z = h.new_zeros((edge_index.shape[1], int(self.pair_dim)))

    h_pool = h.mean(dim=0, keepdim=True)
    if use_global:
        if use_pair and z.numel() > 0:
            z_pool = z.mean(dim=0, keepdim=True)
        else:
            z_pool = h.new_zeros((1, int(self.pair_dim)))
        g = self.global_init(torch.cat([h_pool, z_pool], dim=-1))
    else:
        g = h.new_zeros((1, int(self.global_dim)))

    last_pair_ctx = h.new_zeros((edge_index.shape[1], int(self.pair_dim)))
    for blk in self.blocks:
        h, z, g, pair_ctx = blk(
            h=h, z=z, g=g, edge_index=edge_index, node_pos=node_pos,
            edge_scalar=edge_scalar, chain_role_ids=chain_role_ids,
            node_mask_design=node_mask_design, cdr_mask=cdr_mask,
            epitope_mask=epitope_mask,
        )
        last_pair_ctx = pair_ctx

    update_mask = cdr_mask | node_mask_design
    node_pos_coarse, bb_coords_coarse = self.struct_head(
        h, z, g, edge_index, node_pos, bb_coords, update_mask
    )
    return h, z, g, last_pair_ctx, node_pos_coarse, bb_coords_coarse

def _struct_head_forward(self, h, z, g, edge_index, node_pos, bb_coords, update_mask):
    use_pair = bool(getattr(self, "_ablation_use_pair_context", True))
    use_global = bool(getattr(self, "_ablation_use_global_context", True))
    _, dst = edge_index

    if use_pair:
        node_pair = torch.zeros((h.size(0), z.size(-1)), device=h.device, dtype=h.dtype)
        node_pair.index_add_(0, dst, z)
        pair_feat = self.pair_to_node(node_pair)
    else:
        pair_feat = torch.zeros_like(h)

    if use_global:
        global_feat = self.global_to_node(g.expand(h.size(0), -1))
    else:
        global_feat = torch.zeros_like(h)

    fused = torch.cat([h, pair_feat, global_feat], dim=-1)
    d_ca = self.ca_delta(fused)
    d_bb = self.bb_delta(fused).view(-1, 4, 3)

    # Preserve deployed coarse-head clamps if present.
    if hasattr(self, "max_step"):
        d_ca = _clamp_delta_norm(d_ca, getattr(self, "max_step"))
    if hasattr(self, "max_bb_step"):
        d_bb = _clamp_delta_norm(d_bb, getattr(self, "max_bb_step"))

    update_f = update_mask.float().unsqueeze(-1)
    update_bb = update_mask.float().view(-1, 1, 1)
    return node_pos + d_ca * update_f, bb_coords + d_bb * update_bb

def _diffusion_head_forward(self, h, pair_ctx, g, edge_index, node_pos, bb_coords, t_scalar: float):
    use_pair = bool(getattr(self, "_ablation_use_pair_context", True))
    use_global = bool(getattr(self, "_ablation_use_global_context", True))
    N = h.size(0)
    _, dst = edge_index

    if use_pair:
        pair_msg = self.pair_to_node(pair_ctx)
        node_pair = torch.zeros((N, pair_msg.size(-1)), device=h.device, dtype=h.dtype)
        node_pair.index_add_(0, dst, pair_msg)
    else:
        node_pair = torch.zeros_like(h)

    t = torch.full((N, 1), float(t_scalar), device=h.device, dtype=h.dtype)
    t_feat = self.time_mlp(t)
    g_feat = g.expand(N, -1) if use_global else h.new_zeros((N, g.shape[-1]))

    x = torch.cat([h, node_pair, g_feat, t_feat, node_pos, bb_coords.reshape(N, 12)], dim=-1)
    fused = self.node_fuse(x)
    d_pos = self.pos_head(fused)
    d_bb = self.bb_head(fused).view(-1, 4, 3)

    # Stable v3.5/v3.6 refiner exposes these limits.
    if hasattr(self, "max_step"):
        d_pos = _clamp_delta_norm(d_pos, getattr(self, "max_step"))
    if hasattr(self, "max_bb_step"):
        d_bb = _clamp_delta_norm(d_bb, getattr(self, "max_bb_step"))
    return d_pos, d_bb

def configure_model(model, use_pair_context: bool, use_global_context: bool):
    """Bind controlled gates to one already-instantiated production model."""
    model._ablation_use_pair_context = bool(use_pair_context)
    model._ablation_use_global_context = bool(use_global_context)

    if use_pair_context and use_global_context:
        # Matched full path: leave production numerics untouched.
        return model

    required_model = [
        "blocks", "pair_init", "global_init", "struct_head", "diffusion_head",
        "pair_dim", "global_dim", "_run_one_pass",
    ]
    missing = [x for x in required_model if not hasattr(model, x)]
    if missing:
        raise RuntimeError(f"STOP: model missing required ablation attributes: {missing}")

    for i, blk in enumerate(model.blocks):
        required_blk = [
            "norm_h","norm_z","norm_g","q_proj","k_proj","v_proj","o_proj","ffn_h",
            "global_from_h","global_from_z","global_update","pair_projector",
            "edge_bias_proj","edge_val_proj","_pair_update_chunked",
            "n_heads","head_dim","pair_dim","node_dim",
        ]
        miss = [x for x in required_blk if not hasattr(blk, x)]
        if miss:
            raise RuntimeError(f"STOP: block {i} incompatible: missing={miss}")
        blk._ablation_use_pair_context = bool(use_pair_context)
        blk._ablation_use_global_context = bool(use_global_context)
        blk.forward = types.MethodType(_block_forward, blk)

    model._run_one_pass = types.MethodType(_model_run_one_pass, model)

    model.struct_head._ablation_use_pair_context = bool(use_pair_context)
    model.struct_head._ablation_use_global_context = bool(use_global_context)
    model.struct_head.forward = types.MethodType(_struct_head_forward, model.struct_head)

    model.diffusion_head._ablation_use_pair_context = bool(use_pair_context)
    model.diffusion_head._ablation_use_global_context = bool(use_global_context)
    model.diffusion_head.forward = types.MethodType(_diffusion_head_forward, model.diffusion_head)
    return model
