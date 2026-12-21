#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Leakage-safe graph input preparation for XAbGen-D v3.5.

This module is shared by training and inference. It keeps true labels in
sample['node_pos'] / sample['bb_coords'], while creating masked inputs:
  sample['node_pos_input']
  sample['bb_coords_input']
  sample['seq_tokens_masked']
  sample['node_scalar_masked']
  sample['node_plm_emb_masked']
  sample['node_epitope_feat_masked']

It also removes/zeros native CDR/design geometry edges and optionally rebuilds
CDR/design-to-context KNN edges from the masked node_pos_input.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

try:
    from models.joint_seq_struct_transformer_v3_5 import MASK_TOKEN_ID
except Exception:
    MASK_TOKEN_ID = 21


def _to_pylist(x: Any) -> List[Any]:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if isinstance(x, (list, tuple)):
        return list(x)
    return list(x)


def _pseudo_bb_from_ca(node_pos: torch.Tensor) -> torch.Tensor:
    """Create a finite N/CA/C/O placeholder from CA coordinates.

    Used only as an input fallback when bb_coords is missing. It is not a true
    training label.
    """
    offsets = node_pos.new_tensor([
        [-0.52, 1.20, 0.00],
        [0.00, 0.00, 0.00],
        [1.52, 0.00, 0.00],
        [2.05, 0.55, 0.00],
    ])
    return node_pos[:, None, :] + offsets[None, :, :]


def _get_design_mask(sample: Dict[str, Any]) -> Optional[torch.Tensor]:
    masks = []
    if "node_mask_design" in sample and isinstance(sample["node_mask_design"], torch.Tensor):
        masks.append(sample["node_mask_design"].bool())
    if "cdr_mask" in sample and isinstance(sample["cdr_mask"], torch.Tensor):
        masks.append(sample["cdr_mask"].bool())
    if not masks:
        return None
    out = masks[0].clone()
    for m in masks[1:]:
        out = out | m
    return out


def _interpolate_masked_positions(
    node_pos: torch.Tensor,
    bb_coords: torch.Tensor,
    design_mask: torch.Tensor,
    chain_ids: Optional[Sequence[Any]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Replace design/CDR positions by framework-context interpolation.

    The replacement uses nearest non-design residues on the same chain. This
    prevents the model from directly seeing native CDR coordinates.
    """
    node_pos_in = node_pos.clone()
    bb_coords_in = bb_coords.clone()
    N = int(node_pos.shape[0])

    if chain_ids is None:
        chain_ids = ["_"] * N
    else:
        chain_ids = [str(x) for x in chain_ids]
        if len(chain_ids) != N:
            chain_ids = ["_"] * N

    for chain in sorted(set(chain_ids)):
        idxs = [i for i in range(N) if chain_ids[i] == chain]
        if not idxs:
            continue
        for i in idxs:
            if not bool(design_mask[i].item()):
                continue
            left = None
            right = None
            for j in reversed(idxs):
                if j < i and not bool(design_mask[j].item()):
                    left = j
                    break
            for j in idxs:
                if j > i and not bool(design_mask[j].item()):
                    right = j
                    break
            if left is not None and right is not None and right > left:
                alpha = float(i - left) / float(right - left)
                node_pos_in[i] = (1.0 - alpha) * node_pos[left] + alpha * node_pos[right]
                bb_coords_in[i] = (1.0 - alpha) * bb_coords[left] + alpha * bb_coords[right]
            elif left is not None:
                node_pos_in[i] = node_pos[left]
                bb_coords_in[i] = bb_coords[left]
            elif right is not None:
                node_pos_in[i] = node_pos[right]
                bb_coords_in[i] = bb_coords[right]
            else:
                # Entire chain is design-masked. Use global non-design centroid when possible.
                context = (~design_mask).nonzero(as_tuple=False).view(-1)
                if context.numel() > 0:
                    node_pos_in[i] = node_pos[context].mean(dim=0)
                    bb_coords_in[i] = bb_coords[context].mean(dim=0)
    return node_pos_in, bb_coords_in


def _edge_touch_mask(edge_index: torch.Tensor, design_mask: torch.Tensor) -> torch.Tensor:
    if edge_index.numel() == 0:
        return torch.zeros((0,), dtype=torch.bool, device=edge_index.device)
    src, dst = edge_index.long()
    return design_mask[src] | design_mask[dst]


def _dedup_edges(edge_index: torch.Tensor, edge_scalar: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if edge_index.numel() == 0:
        return edge_index, edge_scalar
    seen = set()
    keep = []
    ei_cpu = edge_index.detach().cpu()
    for k in range(ei_cpu.shape[1]):
        key = (int(ei_cpu[0, k]), int(ei_cpu[1, k]))
        if key not in seen:
            seen.add(key)
            keep.append(k)
    idx = torch.tensor(keep, dtype=torch.long, device=edge_index.device)
    return edge_index[:, idx], edge_scalar[idx]


def _sanitize_and_rebuild_edges(
    sample: Dict[str, Any],
    design_mask: torch.Tensor,
    node_pos_input: torch.Tensor,
    mode: str = "rebuild",
    rebuild_knn: int = 16,
) -> Dict[str, Any]:
    if "edge_index" not in sample or "edge_scalar" not in sample:
        return sample
    if mode not in {"none", "zero", "drop", "rebuild"}:
        raise ValueError(f"Unknown edge_sanitize_mode={mode}")
    if mode == "none":
        return sample

    edge_index = sample["edge_index"].long()
    edge_scalar = sample["edge_scalar"].float()
    device = edge_index.device
    edge_dim = int(edge_scalar.shape[-1]) if edge_scalar.ndim == 2 else 5

    if edge_index.numel() == 0:
        return sample

    src, dst = edge_index
    touches = _edge_touch_mask(edge_index, design_mask)

    # Sequential edges are allowed because they reveal chain order, not native CDR geometry.
    if edge_scalar.ndim == 2 and edge_scalar.shape[1] >= 1:
        is_seq = edge_scalar[:, 0] > 0.5
    else:
        is_seq = torch.zeros_like(touches)

    new_edge_index = edge_index
    new_edge_scalar = edge_scalar.clone()

    if mode in {"zero", "drop", "rebuild"}:
        # Zero all scalar features for any edge touching design/CDR. This removes
        # native distance/contact/interface indicators. Pair initializer will still
        # recompute distance from masked node_pos_input, which is safe.
        if new_edge_scalar.numel() > 0:
            new_edge_scalar[touches] = 0.0

    if mode in {"drop", "rebuild"}:
        # Remove native spatial/interface edges touching design/CDR while keeping
        # sequential design edges.
        keep = (~touches) | is_seq
        new_edge_index = new_edge_index[:, keep]
        new_edge_scalar = new_edge_scalar[keep]

    if mode == "rebuild" and int(rebuild_knn) > 0:
        N = int(node_pos_input.shape[0])
        design_idx = design_mask.nonzero(as_tuple=False).view(-1)
        context_idx = (~design_mask).nonzero(as_tuple=False).view(-1)
        if design_idx.numel() > 0 and context_idx.numel() > 0:
            k = min(int(rebuild_knn), int(context_idx.numel()))
            d = torch.cdist(node_pos_input[design_idx], node_pos_input[context_idx])
            nn_local = torch.topk(d, k=k, largest=False).indices
            src_list = []
            dst_list = []
            for row_i in range(design_idx.numel()):
                i = int(design_idx[row_i].item())
                for j_local in nn_local[row_i].tolist():
                    j = int(context_idx[j_local].item())
                    src_list.extend([i, j])
                    dst_list.extend([j, i])
            add_ei = torch.tensor([src_list, dst_list], dtype=torch.long, device=device)
            add_es = torch.zeros((add_ei.shape[1], edge_dim), dtype=new_edge_scalar.dtype, device=new_edge_scalar.device)
            new_edge_index = torch.cat([new_edge_index, add_ei], dim=1)
            new_edge_scalar = torch.cat([new_edge_scalar, add_es], dim=0)

    new_edge_index, new_edge_scalar = _dedup_edges(new_edge_index, new_edge_scalar)
    sample["edge_index"] = new_edge_index
    sample["edge_scalar"] = new_edge_scalar
    sample["edge_sanitized"] = True
    sample["edge_sanitize_mode"] = mode
    return sample


def prepare_graph_inputs(
    sample: Dict[str, Any],
    mask_plm: bool = True,
    mask_scalar_dims: Optional[List[int]] = None,
    mask_structure: bool = True,
    structure_noise_std: float = 0.0,
    mask_epitope: bool = True,
    edge_sanitize_mode: str = "rebuild",
    edge_rebuild_knn: int = 16,
) -> Dict[str, Any]:
    """Create leakage-safe model inputs from a PT sample.

    True structural labels remain in sample['node_pos'] and sample['bb_coords'].
    The model should read sample['node_pos_input'] and sample['bb_coords_input'].
    """
    sample = dict(sample)
    design_mask = _get_design_mask(sample)
    if design_mask is None:
        return sample

    if "seq_tokens" in sample:
        seq = sample["seq_tokens"].clone()
        seq[design_mask] = MASK_TOKEN_ID
        sample["seq_tokens_masked"] = seq

    if "node_plm_emb" in sample:
        if sample["node_plm_emb"] is None:
            sample["node_plm_emb_masked"] = None
        elif mask_plm:
            plm = sample["node_plm_emb"].clone()
            plm[design_mask] = 0.0
            sample["node_plm_emb_masked"] = plm
        else:
            sample["node_plm_emb_masked"] = sample["node_plm_emb"]

    if "node_scalar" in sample:
        sc = sample["node_scalar"].clone()
        if mask_scalar_dims is not None and len(mask_scalar_dims) > 0:
            idx = torch.tensor(mask_scalar_dims, dtype=torch.long, device=sc.device)
            valid = idx[(idx >= 0) & (idx < sc.shape[-1])]
            if valid.numel() > 0 and design_mask.sum() > 0:
                sc_design = sc[design_mask].clone()
                sc_design[:, valid] = 0.0
                sc[design_mask] = sc_design
        sample["node_scalar_masked"] = sc

    if mask_epitope:
        if "node_epitope_feat" in sample and sample["node_epitope_feat"] is not None:
            ef = sample["node_epitope_feat"].clone()
            ef[design_mask] = 0.0
            sample["node_epitope_feat_masked"] = ef
        if "node_epitope_distance" in sample:
            ed = sample["node_epitope_distance"].clone()
            ed[design_mask] = 30.0
            sample["node_epitope_distance_masked"] = ed
        if "node_epitope_contact_count" in sample:
            cc = sample["node_epitope_contact_count"].clone()
            cc[design_mask] = 0
            sample["node_epitope_contact_count_masked"] = cc
        if "epitope_mask" in sample and isinstance(sample["epitope_mask"], torch.Tensor):
            em = sample["epitope_mask"].clone().bool()
            em[design_mask] = False
            sample["epitope_mask_masked"] = em
            # Most model code reads epitope_mask directly, so overwrite it with
            # the safe version at input-preparation time.
            sample["epitope_mask"] = em

    if mask_structure and "node_pos" in sample:
        node_pos = sample["node_pos"].float()
        if "bb_coords" in sample and sample["bb_coords"] is not None:
            bb_coords = sample["bb_coords"].float()
        else:
            bb_coords = _pseudo_bb_from_ca(node_pos)

        if "node_chain_id_str" in sample:
            chain_ids = _to_pylist(sample["node_chain_id_str"])
        else:
            chain_ids = ["_"] * int(node_pos.shape[0])

        node_pos_input, bb_coords_input = _interpolate_masked_positions(
            node_pos=node_pos,
            bb_coords=bb_coords,
            design_mask=design_mask,
            chain_ids=chain_ids,
        )

        if structure_noise_std and structure_noise_std > 0:
            node_noise = torch.randn_like(node_pos_input) * float(structure_noise_std)
            bb_noise = torch.randn_like(bb_coords_input) * float(structure_noise_std)
            node_pos_input[design_mask] = node_pos_input[design_mask] + node_noise[design_mask]
            bb_coords_input[design_mask] = bb_coords_input[design_mask] + bb_noise[design_mask]

        sample["node_pos_input"] = node_pos_input
        sample["bb_coords_input"] = bb_coords_input

        sample = _sanitize_and_rebuild_edges(
            sample=sample,
            design_mask=design_mask,
            node_pos_input=node_pos_input,
            mode=edge_sanitize_mode,
            rebuild_knn=edge_rebuild_knn,
        )

    return sample

