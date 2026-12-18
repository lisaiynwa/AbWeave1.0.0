#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
XAbGen-D v3.5 protocol-controlled candidate generation and structure refinement.

Protocols
---------
1) --protocol fair100
   - 20 independent MC-dropout forward passes.
   - 5 samples from each pass by default (100 raw draws per input).
   - Logits from different passes are NEVER averaged.
   - The canonical benchmark table keeps all 100 raw draws, including duplicates,
     so unique rate and collapse are measured fairly against other methods.
   - A separate unique table is written for optional structure generation.

2) --protocol mc50000_top100
   - 20 independent MC-dropout forward passes.
   - 2,500 samples from each pass by default (50,000 raw draws per input).
   - Deduplicate by candidate_seq.
   - Re-score every unique sequence using one ordinary model.eval() forward pass
     with dropout disabled, temperature=1, no top-k/top-p truncation.
   - Keep deterministic Top-10,000 unique sequences.
   - Select diverse Top-100 using greedy max-min Hamming distance, seeded and
     tie-broken by deterministic mean log-likelihood.

Structure stage
---------------
For selected candidates, the candidate CDR sequence is written back into the
leakage-safe masked graph and the trained joint model is re-run in model.eval().
The model returns both coarse coordinates and the checkpoint-trained pair-aware
iterative refinement output:

  bb_coords_coarse / node_pos_coarse
  bb_coords_pred   / node_pos_pred

The uploaded v3.5 checkpoint calls this residual coordinate updater a diffusion
head. This script uses that trained head exactly as saved. It does NOT create a
new mathematically stochastic diffusion model and should not increase the number
of refinement steps beyond the trained checkpoint without separate validation.

Typical usage
-------------
Candidate generation only:
  python infer_xabgen_v35_mc_protocols.py --stage sample --protocol fair100 ...
  python infer_xabgen_v35_mc_protocols.py --stage sample --protocol mc50000_top100 ...

Structure generation from an existing selected CSV:
  python infer_xabgen_v35_mc_protocols.py --stage structure --protocol mc50000_top100 \
      --selected_csv <out>/sample_level_designs.csv ...
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.joint_seq_struct_transformer import JointSeqStructTransformerV35
from utils.structure_inputs_v35 import prepare_graph_inputs


AA_ALPHABET = list("ACDEFGHIKLMNPQRSTVWY")
AA20 = set(AA_ALPHABET)
AA_LABEL_TO_CHAR = {i: aa for i, aa in enumerate(AA_ALPHABET)}
AA_LABEL_TO_CHAR[20] = "X"
AA_CHAR_TO_LABEL = {aa: i for i, aa in enumerate(AA_ALPHABET)}
DROPOUT_TYPES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)


@dataclass(frozen=True)
class ProtocolConfig:
    raw_draws: int
    mc_passes: int
    preselect_top_k: int
    final_top_n: int
    canonical_keeps_duplicates: bool
    selection_method: str


PROTOCOL_DEFAULTS: Dict[str, ProtocolConfig] = {
    "fair100": ProtocolConfig(
        raw_draws=100,
        mc_passes=20,
        preselect_top_k=100,
        final_top_n=100,
        canonical_keeps_duplicates=True,
        selection_method="raw_budget",
    ),
    "mc50000_top100": ProtocolConfig(
        raw_draws=50000,
        mc_passes=20,
        preselect_top_k=10000,
        final_top_n=100,
        canonical_keeps_duplicates=False,
        selection_method="greedy_maxmin_hamming",
    ),
}


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def safe_filename(text: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text))
    return value[:180] if value else "sample"


def stable_seed(base_seed: int, sample_id: str, stream: int = 0) -> int:
    digest = hashlib.sha256(str(sample_id).encode("utf-8")).digest()
    sid_value = int.from_bytes(digest[:8], byteorder="little", signed=False)
    return int((int(base_seed) + sid_value + 1_000_003 * int(stream)) % (2**63 - 1))


def as_string(x: Any) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, bytes):
        return x.decode("utf-8")
    if torch.is_tensor(x) and x.numel() == 1:
        return str(x.item())
    return str(x)


def to_pylist(x: Any) -> List[Any]:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (list, tuple)):
        return list(x)
    return list(x)


def parse_sample_ids(text: Optional[str]) -> Optional[Set[str]]:
    if text is None or not str(text).strip():
        return None
    text = str(text).strip()
    if os.path.exists(text):
        values: List[str] = []
        with open(text, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    values.append(line.split(",")[0])
        return set(values)
    return {x.strip() for x in text.split(",") if x.strip()}


class PtFolderDataset:
    def __init__(self, root: str, sample_ids: Optional[Set[str]] = None, max_inputs: int = 0):
        files = sorted(glob(os.path.join(root, "*.pt")))
        if sample_ids:
            files = [f for f in files if Path(f).stem in sample_ids]
        if max_inputs and max_inputs > 0:
            files = files[: int(max_inputs)]
        if not files:
            raise FileNotFoundError(f"No .pt files found under {root} after filtering")
        self.files = files

    def __len__(self) -> int:
        return len(self.files)

    def __iter__(self):
        for path in self.files:
            yield torch.load(path, map_location="cpu")

    def path_map(self) -> Dict[str, str]:
        result: Dict[str, str] = {}
        for path in self.files:
            stem = Path(path).stem
            result[stem] = path
            try:
                sample = torch.load(path, map_location="cpu")
                sample_id = as_string(sample.get("sample_id", stem))
                result[sample_id] = path
                meta = sample.get("meta", {}) if isinstance(sample.get("meta", {}), dict) else {}
                pdb_id = as_string(meta.get("pdb_id", sample_id))
                result[pdb_id] = path
            except Exception:
                pass
        return result


def move_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def ensure_oas_context_modules(model, state_dict=None, default_max_len: int = 512):
    if state_dict is None:
        return model
    has_oas = any(
        key in state_dict
        for key in ("oas_pos_emb.weight", "oas_chain_emb.weight", "oas_cdr_tag_emb.weight")
    )
    if not has_oas:
        return model
    d_model = model.aa_emb.embedding_dim
    max_len = default_max_len
    if "oas_pos_emb.weight" in state_dict:
        max_len = int(state_dict["oas_pos_emb.weight"].shape[0])
        d_model = int(state_dict["oas_pos_emb.weight"].shape[1])
    if not hasattr(model, "oas_pos_emb"):
        model.oas_pos_emb = nn.Embedding(max_len, d_model)
    if not hasattr(model, "oas_chain_emb"):
        model.oas_chain_emb = nn.Embedding(3, d_model)
    if not hasattr(model, "oas_cdr_tag_emb"):
        model.oas_cdr_tag_emb = nn.Embedding(2, d_model)
    return model


def load_oas_prior_json(path: Optional[str]) -> Optional[dict]:
    if path is None or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        obj = json.load(handle)
    return {
        "heavy": {k: float(v) for k, v in obj.get("heavy", {}).items()},
        "light": {k: float(v) for k, v in obj.get("light", {}).items()},
    }


def compute_oas_score(seq: str, designed_positions: str, prior: Optional[dict]) -> float:
    if prior is None or not seq or not designed_positions:
        return float("nan")
    items = [x for x in str(designed_positions).split(";") if x]
    if len(items) != len(seq):
        return float("nan")
    values: List[float] = []
    for aa, item in zip(seq, items):
        chain = str(item.split(":")[0]).upper()
        prior_map = prior["heavy"] if chain in {"H", "D"} else prior["light"]
        p = max(float(prior_map.get(aa, 1e-8)), 1e-8)
        values.append(math.log(p))
    return float(np.mean(values)) if values else float("nan")


def build_model_from_checkpoint(
    checkpoint_path: str,
    device: torch.device,
    diffusion_steps_override: Optional[int],
    require_structure_heads: bool,
) -> Tuple[nn.Module, Dict[str, Any], int]:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    cfg = dict(ckpt.get("config", {})) if isinstance(ckpt, dict) else {}
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    cfg["_checkpoint_diffusion_steps"] = int(cfg.get("diffusion_steps", 2))
    if diffusion_steps_override is not None:
        cfg["diffusion_steps"] = int(diffusion_steps_override)

    kwargs = dict(
        d_model=cfg.get("d_model", 256),
        pair_dim=cfg.get("pair_dim", 64),
        global_dim=cfg.get("global_dim", 64),
        n_heads=cfg.get("n_heads", 8),
        n_layers=cfg.get("n_layers", 6),
        edge_dim=cfg.get("edge_dim", 5),
        scalar_dim=cfg.get("scalar_dim", 7),
        plm_dim=cfg.get("plm_dim", 1280),
        epitope_dim=cfg.get("epitope_dim", 4),
        dropout=cfg.get("dropout", 0.1),
        recycle_steps=cfg.get("recycle_steps", 3),
        diffusion_steps=cfg.get("diffusion_steps", 2),
        edge_chunk_size=cfg.get("edge_chunk_size", 12000),
    )
    try:
        model = JointSeqStructTransformerV35(
            **kwargs,
            diffusion_max_step=cfg.get("diffusion_max_step", 2.0),
        )
    except TypeError:
        model = JointSeqStructTransformerV35(**kwargs)

    model = ensure_oas_context_modules(
        model,
        state_dict=state_dict,
        default_max_len=int(cfg.get("oas_max_len", 512)),
    ).to(device)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"[INFO] checkpoint loaded strict=False: missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print("[INFO] missing preview:", missing[:20])
    if unexpected:
        print("[INFO] unexpected preview:", unexpected[:20])
    if require_structure_heads:
        critical = [k for k in missing if k.startswith("struct_head.") or k.startswith("diffusion_head.")]
        if critical:
            raise RuntimeError(
                "Checkpoint is missing trained structure/refinement parameters: "
                + ", ".join(critical[:20])
            )
    model.eval()
    return model, cfg, int(cfg.get("diffusion_steps", 2))


def dropout_inventory(model: nn.Module) -> List[Tuple[str, float]]:
    return [(name, float(module.p)) for name, module in model.named_modules() if isinstance(module, DROPOUT_TYPES)]


def validate_dropout(model: nn.Module, expected: float, strict: bool) -> List[Tuple[str, float]]:
    inventory = dropout_inventory(model)
    if not inventory:
        raise RuntimeError("No nn.Dropout modules were found; MC dropout cannot be performed")
    mismatches = [(name, p) for name, p in inventory if abs(p - float(expected)) > 1e-8]
    if mismatches:
        message = f"Dropout probabilities differ from expected {expected}: {mismatches[:20]}"
        if strict:
            raise RuntimeError(message)
        print("[WARN]", message)
    print(f"[INFO] MC-dropout modules={len(inventory)} probabilities={sorted(set(p for _, p in inventory))}")
    return inventory


def set_eval(model: nn.Module) -> None:
    model.eval()


def enable_mc_dropout_only(model: nn.Module) -> None:
    """Keep the whole network in eval mode, then activate only Dropout modules."""
    model.eval()
    for module in model.modules():
        if isinstance(module, DROPOUT_TYPES):
            module.train()


def prepare_masked_input(raw_sample: Dict[str, Any], structure_noise_std: float, edge_rebuild_knn: int) -> Dict[str, Any]:
    return prepare_graph_inputs(
        raw_sample,
        mask_plm=True,
        mask_scalar_dims=None,
        mask_structure=True,
        structure_noise_std=float(structure_noise_std),
        mask_epitope=True,
        edge_sanitize_mode="rebuild",
        edge_rebuild_knn=int(edge_rebuild_knn),
    )


def make_sequence_conditioned_input(
    raw_sample: Dict[str, Any],
    candidate_seq: str,
    structure_noise_std: float,
    edge_rebuild_knn: int,
) -> Dict[str, Any]:
    sample = prepare_masked_input(raw_sample, structure_noise_std, edge_rebuild_knn)
    design_mask = sample["node_mask_design"].bool()
    indices = design_mask.nonzero(as_tuple=False).view(-1).tolist()
    if len(indices) != len(candidate_seq):
        raise ValueError(
            f"candidate length={len(candidate_seq)} does not match design positions={len(indices)} "
            f"for sample={raw_sample.get('sample_id')}"
        )
    seq_tokens = sample["seq_tokens_masked"].clone()
    for node_index, aa in zip(indices, candidate_seq):
        if aa not in AA_CHAR_TO_LABEL:
            raise ValueError(f"Non-standard amino acid {aa!r} in candidate sequence")
        seq_tokens[node_index] = AA_CHAR_TO_LABEL[aa]
    sample["seq_tokens_masked"] = seq_tokens
    sample["sequence_conditioned_on_sampled_cdr"] = True
    return sample


def build_target_seq(raw_sample: Dict[str, Any]) -> str:
    mask = raw_sample["node_mask_design"].bool()
    labels = raw_sample["node_label_aa"].long()
    return "".join(
        AA_LABEL_TO_CHAR.get(int(labels[i].item()), "X")
        for i in mask.nonzero(as_tuple=False).view(-1).tolist()
    )


def build_designed_positions(raw_sample: Dict[str, Any]) -> str:
    mask = raw_sample["node_mask_design"].bool()
    indices = mask.nonzero(as_tuple=False).view(-1).tolist()
    chain_values = to_pylist(raw_sample.get("node_chain_id_str", [""] * len(mask)))
    number_values = to_pylist(raw_sample.get("node_numbering_str", list(range(len(mask)))))
    labels = raw_sample["node_label_aa"].long()
    result: List[str] = []
    for i in indices:
        chain = str(chain_values[i]) if i < len(chain_values) else ""
        number = str(number_values[i]) if i < len(number_values) else str(i)
        aa = AA_LABEL_TO_CHAR.get(int(labels[i].item()), "X")
        result.append(f"{chain}:{number}:{aa}")
    return ";".join(result)


def recovery(seq: str, target: str) -> Tuple[float, int, int]:
    if len(seq) != len(target) or not target:
        return float("nan"), 0, 0
    valid = [(a, b) for a, b in zip(seq, target) if b in AA20]
    if not valid:
        return float("nan"), 0, 0
    correct = sum(int(a == b) for a, b in valid)
    return float(correct / len(valid)), int(correct), int(len(valid))


def hamming_distance(a: str, b: str) -> int:
    n = min(len(a), len(b))
    return sum(x != y for x, y in zip(a[:n], b[:n])) + abs(len(a) - len(b))


def suppress_x_and_normalize(probs: torch.Tensor) -> torch.Tensor:
    result = probs.clone()
    if result.shape[-1] > 20:
        result[..., 20] = 0.0
    result = result / result.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return result


def prepare_sampling_probs(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    probs = F.softmax(logits / max(float(temperature), 1e-6), dim=-1)
    probs = suppress_x_and_normalize(probs)[..., :20]
    if 0 < int(top_k) < 20:
        values, indices = torch.topk(probs, k=int(top_k), dim=-1)
        kept = torch.zeros_like(probs)
        kept.scatter_(-1, indices, values)
        probs = kept
    if float(top_p) < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        kept = torch.zeros_like(probs)
        kept.scatter_(-1, sorted_indices, sorted_probs)
        probs = kept
    return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)


def deterministic_probs_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Unified scoring distribution: eval logits, T=1, no top-k/top-p."""
    return suppress_x_and_normalize(F.softmax(logits, dim=-1))[..., :20]


def draws_per_pass(total: int, n_passes: int) -> List[int]:
    base, remainder = divmod(int(total), int(n_passes))
    return [base + (1 if i < remainder else 0) for i in range(int(n_passes))]


def draw_label_matrix(
    probs20: torch.Tensor,
    design_indices: torch.Tensor,
    n_draws: int,
    generator: torch.Generator,
) -> np.ndarray:
    if int(n_draws) <= 0:
        return np.zeros((0, int(design_indices.numel())), dtype=np.uint8)
    columns: List[np.ndarray] = []
    for node_index in design_indices.tolist():
        values = torch.multinomial(
            probs20[node_index],
            num_samples=int(n_draws),
            replacement=True,
            generator=generator,
        )
        columns.append(values.detach().cpu().numpy().astype(np.uint8, copy=False))
    if not columns:
        return np.zeros((int(n_draws), 0), dtype=np.uint8)
    return np.stack(columns, axis=1)


def labels_to_sequences(labels: np.ndarray) -> List[str]:
    if labels.shape[1] == 0:
        return [""] * labels.shape[0]
    alphabet = np.asarray(AA_ALPHABET, dtype="<U1")
    return ["".join(row.tolist()) for row in alphabet[labels]]


def score_label_matrix(labels: np.ndarray, probs_design: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, length = labels.shape
    if length == 0:
        nan = np.full(n, np.nan, dtype=np.float64)
        return nan, nan, nan
    prob_sum = np.zeros(n, dtype=np.float64)
    logp_sum = np.zeros(n, dtype=np.float64)
    min_logp = np.full(n, np.inf, dtype=np.float64)
    for j in range(length):
        values = probs_design[j, labels[:, j]].astype(np.float64, copy=False)
        values = np.clip(values, 1e-12, 1.0)
        logs = np.log(values)
        prob_sum += values
        logp_sum += logs
        min_logp = np.minimum(min_logp, logs)
    return prob_sum / length, logp_sum / length, min_logp


def encode_sequences(sequences: Sequence[str]) -> np.ndarray:
    if not sequences:
        return np.zeros((0, 0), dtype=np.uint8)
    lengths = {len(s) for s in sequences}
    if len(lengths) != 1:
        raise ValueError(f"Expected equal sequence lengths, found {sorted(lengths)}")
    return np.asarray([[AA_CHAR_TO_LABEL[a] for a in seq] for seq in sequences], dtype=np.uint8)


def deterministic_score_unique_sequences(
    sequences: List[str],
    det_probs_design: np.ndarray,
    chunk_size: int = 10000,
) -> pd.DataFrame:
    rows: List[pd.DataFrame] = []
    for start in range(0, len(sequences), int(chunk_size)):
        chunk = sequences[start : start + int(chunk_size)]
        labels = encode_sequences(chunk)
        mean_prob, mean_logp, min_logp = score_label_matrix(labels, det_probs_design)
        rows.append(
            pd.DataFrame(
                {
                    "candidate_seq": chunk,
                    "deterministic_mean_prob": mean_prob,
                    "deterministic_mean_logp": mean_logp,
                    "deterministic_min_position_logp": min_logp,
                    "deterministic_perplexity": np.exp(-mean_logp),
                }
            )
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def greedy_maxmin_select(preselected: pd.DataFrame, n_select: int) -> pd.DataFrame:
    if preselected.empty or int(n_select) <= 0:
        return preselected.head(0).copy()
    frame = preselected.reset_index(drop=True).copy()
    n_select = min(int(n_select), len(frame))
    matrix = encode_sequences(frame["candidate_seq"].astype(str).tolist())
    quality = pd.to_numeric(frame["deterministic_mean_logp"], errors="coerce").to_numpy(float)
    quality = np.nan_to_num(quality, nan=-np.inf)

    seed = int(np.argmax(quality))
    selected = [seed]
    distance_at_add = [np.nan]
    selected_mask = np.zeros(len(frame), dtype=bool)
    selected_mask[seed] = True
    min_distance = np.sum(matrix != matrix[seed], axis=1).astype(np.int16)

    while len(selected) < n_select:
        available = np.where(~selected_mask)[0]
        if available.size == 0:
            break
        best_distance = int(min_distance[available].max())
        tied = available[min_distance[available] == best_distance]
        tied_quality = quality[tied]
        best_quality = np.max(tied_quality)
        winner = int(tied[tied_quality == best_quality].min())
        selected.append(winner)
        distance_at_add.append(float(best_distance))
        selected_mask[winner] = True
        new_distance = np.sum(matrix != matrix[winner], axis=1).astype(np.int16)
        min_distance = np.minimum(min_distance, new_distance)

    selected_matrix = matrix[selected]
    output = frame.iloc[selected].copy().reset_index(drop=True)
    output["greedy_rank"] = np.arange(len(output), dtype=int)
    output["greedy_min_hamming_at_selection"] = distance_at_add
    final_min: List[float] = []
    final_mean: List[float] = []
    for i in range(len(selected)):
        distances = np.sum(selected_matrix != selected_matrix[i], axis=1)
        distances = distances[np.arange(len(distances)) != i]
        final_min.append(float(distances.min()) if len(distances) else float("nan"))
        final_mean.append(float(distances.mean()) if len(distances) else float("nan"))
    output["selected_min_hamming_final"] = final_min
    output["selected_mean_hamming_final"] = final_mean
    return output


def pairwise_diversity_summary(sequences: Sequence[str]) -> Tuple[float, float]:
    unique = list(dict.fromkeys(str(s) for s in sequences))
    if len(unique) < 2:
        return float("nan"), float("nan")
    matrix = encode_sequences(unique)
    distances: List[np.ndarray] = []
    for i in range(len(matrix) - 1):
        distances.append(np.sum(matrix[i + 1 :] != matrix[i], axis=1))
    values = np.concatenate(distances) if distances else np.asarray([], dtype=float)
    return (
        float(values.min()) if values.size else float("nan"),
        float(values.mean()) if values.size else float("nan"),
    )


def write_dataframe_atomic(df: pd.DataFrame, path: str | Path, compression: Optional[str] = None) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    temp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(temp, index=False, compression=compression)
    os.replace(temp, path)


def raw_pool_writer(path: Path):
    ensure_dir(path.parent)
    handle = gzip.open(path, "wt", newline="", encoding="utf-8")
    fields = [
        "sample_id",
        "pdb_id",
        "raw_draw_id",
        "mc_pass",
        "draw_in_pass",
        "candidate_seq",
        "mc_sampling_mean_prob",
        "mc_sampling_mean_logp",
    ]
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    return handle, writer


def build_common_candidate_fields(
    sample_id: str,
    pdb_id: str,
    seq: str,
    target_seq: str,
    designed_positions: str,
    target_hamming: int,
    oas_prior: Optional[dict],
) -> Dict[str, Any]:
    aar, correct, total = recovery(seq, target_seq)
    return {
        "sample_id": sample_id,
        "pdb_id": pdb_id,
        "pred_seq_top1": seq,
        "pred_seq_sampled": seq,
        "candidate_seq": seq,
        "target_seq": target_seq,
        "designed_positions": designed_positions,
        "n_design_positions": len(seq),
        "candidate_recovery_standardAA": aar,
        "top1_recovery": aar,
        "sample_recovery": aar,
        "candidate_correct_standardAA": correct,
        "candidate_total_standardAA": total,
        "hamming_to_template": int(target_hamming),
        "identity_to_template": float(1.0 - target_hamming / max(len(seq), 1)),
        "valid_20aa": bool(all(aa in AA20 for aa in seq)),
        "n_X": int(seq.count("X")),
        "oas_score_raw": compute_oas_score(seq, designed_positions, oas_prior),
        "sequence_conditioned_backbone": False,
        "dev_proxy_raw": np.nan,
        "thera_score_raw": np.nan,
        "skempi_score_raw": np.nan,
    }


def generate_one_sample(
    model: nn.Module,
    raw_sample: Dict[str, Any],
    device: torch.device,
    args: argparse.Namespace,
    protocol: ProtocolConfig,
    oas_prior: Optional[dict],
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    sample_id = as_string(raw_sample.get("sample_id", "unknown"))
    meta = raw_sample.get("meta", {}) if isinstance(raw_sample.get("meta", {}), dict) else {}
    pdb_id = as_string(meta.get("pdb_id", sample_id))
    sid = safe_filename(sample_id)

    masked_cpu = prepare_masked_input(raw_sample, args.structure_noise_std, args.edge_rebuild_knn)
    masked_dev = move_to_device(masked_cpu, device)
    design_mask = masked_dev["node_mask_design"].bool()
    design_indices = design_mask.nonzero(as_tuple=False).view(-1)
    if design_indices.numel() == 0:
        raise RuntimeError(f"No design residues for sample {sample_id}")

    target_seq = build_target_seq(raw_sample)
    designed_positions = build_designed_positions(raw_sample)

    raw_path = Path(args.output_dir) / "candidate_pool_raw" / f"{sid}.csv.gz"
    handle = None
    writer = None
    if args.save_raw_pool:
        handle, writer = raw_pool_writer(raw_path)

    total_draws = int(args.raw_draws)
    per_pass = draws_per_pass(total_draws, int(args.mc_passes))
    stats: Dict[str, Dict[str, Any]] = {}
    raw_rows_fair: List[Dict[str, Any]] = []
    raw_draw_id = 0

    try:
        for mc_pass, n_draws in enumerate(per_pass):
            dropout_seed = stable_seed(args.sample_seed, sample_id, stream=10_000 + mc_pass)
            torch.manual_seed(dropout_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(dropout_seed)
            enable_mc_dropout_only(model)
            with torch.inference_mode():
                mc_out = model(masked_dev, mode="graph")
            mc_logits = mc_out["aa_logits"].detach()
            mc_probs = prepare_sampling_probs(mc_logits, args.temperature, args.top_k, args.top_p)

            sample_generator = torch.Generator(device=device)
            sample_generator.manual_seed(stable_seed(args.sample_seed, sample_id, stream=20_000 + mc_pass))
            labels = draw_label_matrix(mc_probs, design_indices, n_draws, sample_generator)
            sequences = labels_to_sequences(labels)
            mc_design = mc_probs[design_indices].detach().cpu().numpy()
            mc_mean_prob, mc_mean_logp, _ = score_label_matrix(labels, mc_design)

            output_rows: List[Dict[str, Any]] = []
            for local_index, (seq, mean_prob, mean_logp) in enumerate(
                zip(sequences, mc_mean_prob.tolist(), mc_mean_logp.tolist())
            ):
                record = {
                    "sample_id": sample_id,
                    "pdb_id": pdb_id,
                    "raw_draw_id": int(raw_draw_id),
                    "mc_pass": int(mc_pass),
                    "draw_in_pass": int(local_index),
                    "candidate_seq": seq,
                    "mc_sampling_mean_prob": float(mean_prob),
                    "mc_sampling_mean_logp": float(mean_logp),
                }
                if writer is not None:
                    output_rows.append(record)
                if args.protocol == "fair100":
                    raw_rows_fair.append(record)

                if seq not in stats:
                    stats[seq] = {
                        "draw_count": 0,
                        "first_raw_draw_id": int(raw_draw_id),
                        "first_mc_pass": int(mc_pass),
                        "mc_pass_mask": 0,
                        "mc_sampling_logp_sum": 0.0,
                        "mc_sampling_prob_sum": 0.0,
                    }
                item = stats[seq]
                item["draw_count"] += 1
                item["mc_pass_mask"] |= 1 << int(mc_pass)
                item["mc_sampling_logp_sum"] += float(mean_logp)
                item["mc_sampling_prob_sum"] += float(mean_prob)
                raw_draw_id += 1
            if writer is not None and output_rows:
                writer.writerows(output_rows)
            print(
                f"[MC] sample={sample_id} pass={mc_pass + 1}/{args.mc_passes} "
                f"draws={n_draws} cumulative={raw_draw_id} unique={len(stats)}",
                flush=True,
            )
    finally:
        if handle is not None:
            handle.close()
        set_eval(model)

    if raw_draw_id != total_draws:
        raise RuntimeError(f"Expected {total_draws} raw draws but generated {raw_draw_id}")

    # Fresh post-sampling deterministic forward for unified candidate rescoring.
    # Dropout is fully disabled and candidate scores use T=1 without top-k/top-p.
    set_eval(model)
    with torch.inference_mode():
        deterministic_out = model(masked_dev, mode="graph")
    deterministic_logits = deterministic_out["aa_logits"].detach()
    deterministic_probs = deterministic_probs_from_logits(deterministic_logits)
    deterministic_design = deterministic_probs[design_indices].detach().cpu().numpy()
    deterministic_argmax = deterministic_probs.argmax(dim=-1)
    deterministic_argmax_seq = "".join(
        AA_LABEL_TO_CHAR[int(deterministic_argmax[i].item())] for i in design_indices.tolist()
    )
    deterministic_argmax_aar, _, _ = recovery(deterministic_argmax_seq, target_seq)
    det_entropy = -(
        deterministic_probs[design_indices]
        * deterministic_probs[design_indices].clamp(min=1e-12).log()
    ).sum(dim=-1)

    unique_sequences = list(stats.keys())
    score_df = deterministic_score_unique_sequences(
        unique_sequences,
        det_probs_design=deterministic_design,
        chunk_size=args.score_chunk_size,
    )
    meta_rows: List[Dict[str, Any]] = []
    for seq in unique_sequences:
        item = stats[seq]
        meta_rows.append(
            {
                "candidate_seq": seq,
                "draw_count": int(item["draw_count"]),
                "empirical_frequency": float(item["draw_count"] / max(total_draws, 1)),
                "first_raw_draw_id": int(item["first_raw_draw_id"]),
                "first_mc_pass": int(item["first_mc_pass"]),
                "mc_passes_seen": int(int(item["mc_pass_mask"]).bit_count()),
                "mc_sampling_mean_logp_over_occurrences": float(
                    item["mc_sampling_logp_sum"] / max(item["draw_count"], 1)
                ),
                "mc_sampling_mean_prob_over_occurrences": float(
                    item["mc_sampling_prob_sum"] / max(item["draw_count"], 1)
                ),
            }
        )
    unique_df = score_df.merge(pd.DataFrame(meta_rows), on="candidate_seq", how="left")
    unique_df = unique_df.sort_values(
        ["deterministic_mean_logp", "candidate_seq"], ascending=[False, True]
    ).reset_index(drop=True)
    unique_df["deterministic_rank"] = np.arange(len(unique_df), dtype=int)
    unique_df["hamming_to_template"] = unique_df["candidate_seq"].map(
        lambda seq: hamming_distance(str(seq), target_seq)
    )
    unique_df["identity_to_template"] = unique_df.apply(
        lambda row: 1.0 - float(row["hamming_to_template"]) / max(len(str(row["candidate_seq"])), 1),
        axis=1,
    )
    unique_df["candidate_recovery_standardAA"] = unique_df["candidate_seq"].map(
        lambda seq: recovery(str(seq), target_seq)[0]
    )
    unique_df["oas_score_raw"] = unique_df["candidate_seq"].map(
        lambda seq: compute_oas_score(str(seq), designed_positions, oas_prior)
    )
    unique_df["sample_id"] = sample_id
    unique_df["pdb_id"] = pdb_id
    unique_df["target_seq"] = target_seq
    unique_df["designed_positions"] = designed_positions
    unique_df["n_design_positions"] = len(target_seq)

    unique_path = Path(args.output_dir) / "candidate_pool_unique" / f"{sid}.csv.gz"
    if args.save_unique_pool:
        write_dataframe_atomic(unique_df, unique_path, compression="gzip")

    preselect_n = min(int(args.preselect_top_k), len(unique_df))
    preselected = unique_df.head(preselect_n).copy().reset_index(drop=True)
    preselected["preselect_rank"] = np.arange(len(preselected), dtype=int)
    preselect_path = Path(args.output_dir) / "candidate_pool_preselected" / f"{sid}.csv.gz"
    if args.save_preselected_pool:
        write_dataframe_atomic(preselected, preselect_path, compression="gzip")

    if args.protocol == "fair100":
        score_map = unique_df.set_index("candidate_seq").to_dict(orient="index")
        occurrence_counter: Counter[str] = Counter()
        canonical_rows: List[Dict[str, Any]] = []
        for candidate_id, raw_record in enumerate(raw_rows_fair):
            seq = str(raw_record["candidate_seq"])
            occurrence_counter[seq] += 1
            u = score_map[seq]
            common = build_common_candidate_fields(
                sample_id,
                pdb_id,
                seq,
                target_seq,
                designed_positions,
                target_hamming=int(u["hamming_to_template"]),
                oas_prior=oas_prior,
            )
            design_id = f"{sample_id}__raw{candidate_id:03d}"
            canonical_rows.append(
                {
                    **common,
                    "protocol": args.protocol,
                    "selection_method": "raw_budget_no_dedup",
                    "candidate_id": int(candidate_id),
                    "design_id": design_id,
                    "backbone_key": design_id,
                    "raw_draw_id": int(raw_record["raw_draw_id"]),
                    "mc_pass": int(raw_record["mc_pass"]),
                    "draw_in_pass": int(raw_record["draw_in_pass"]),
                    "mc_sampling_mean_prob": float(raw_record["mc_sampling_mean_prob"]),
                    "mc_sampling_mean_logp": float(raw_record["mc_sampling_mean_logp"]),
                    "duplicate_occurrence_index": int(occurrence_counter[seq] - 1),
                    "is_repeated_occurrence": bool(occurrence_counter[seq] > 1),
                    "draw_count_in_raw_pool": int(u["draw_count"]),
                    "empirical_frequency": float(u["empirical_frequency"]),
                    "mc_passes_seen": int(u["mc_passes_seen"]),
                    "deterministic_rank": int(u["deterministic_rank"]),
                    "deterministic_mean_prob": float(u["deterministic_mean_prob"]),
                    "deterministic_mean_logp": float(u["deterministic_mean_logp"]),
                    "deterministic_min_position_logp": float(u["deterministic_min_position_logp"]),
                    "deterministic_perplexity": float(u["deterministic_perplexity"]),
                    "raw_pool_size": int(total_draws),
                    "unique_pool_size": int(len(unique_df)),
                }
            )
        canonical_df = pd.DataFrame(canonical_rows)

        # Separate unique, deterministic-ranked table for optional structure work.
        unique_selected = preselected.head(int(args.final_top_n)).copy().reset_index(drop=True)
        structure_rows: List[Dict[str, Any]] = []
        for candidate_id, row in unique_selected.iterrows():
            seq = str(row["candidate_seq"])
            common = build_common_candidate_fields(
                sample_id,
                pdb_id,
                seq,
                target_seq,
                designed_positions,
                target_hamming=int(row["hamming_to_template"]),
                oas_prior=oas_prior,
            )
            design_id = f"{sample_id}__uniq{candidate_id:03d}"
            structure_rows.append(
                {
                    **common,
                    "protocol": args.protocol,
                    "selection_method": "deduplicated_deterministic_rank_for_structure",
                    "candidate_id": int(candidate_id),
                    "design_id": design_id,
                    "backbone_key": design_id,
                    "draw_count": int(row["draw_count"]),
                    "empirical_frequency": float(row["empirical_frequency"]),
                    "mc_passes_seen": int(row["mc_passes_seen"]),
                    "deterministic_rank": int(row["deterministic_rank"]),
                    "deterministic_mean_prob": float(row["deterministic_mean_prob"]),
                    "deterministic_mean_logp": float(row["deterministic_mean_logp"]),
                    "deterministic_min_position_logp": float(row["deterministic_min_position_logp"]),
                    "deterministic_perplexity": float(row["deterministic_perplexity"]),
                    "raw_pool_size": int(total_draws),
                    "unique_pool_size": int(len(unique_df)),
                }
            )
        structure_df = pd.DataFrame(structure_rows)
    else:
        selected = greedy_maxmin_select(preselected, int(args.final_top_n))
        selected_rows: List[Dict[str, Any]] = []
        for candidate_id, row in selected.iterrows():
            seq = str(row["candidate_seq"])
            common = build_common_candidate_fields(
                sample_id,
                pdb_id,
                seq,
                target_seq,
                designed_positions,
                target_hamming=int(row["hamming_to_template"]),
                oas_prior=oas_prior,
            )
            design_id = f"{sample_id}__cand{candidate_id:03d}"
            selected_rows.append(
                {
                    **common,
                    "protocol": args.protocol,
                    "selection_method": "deterministic_top10000_then_greedy_maxmin",
                    "candidate_id": int(candidate_id),
                    "design_id": design_id,
                    "backbone_key": design_id,
                    "greedy_rank": int(row["greedy_rank"]),
                    "greedy_min_hamming_at_selection": row["greedy_min_hamming_at_selection"],
                    "selected_min_hamming_final": row["selected_min_hamming_final"],
                    "selected_mean_hamming_final": row["selected_mean_hamming_final"],
                    "draw_count": int(row["draw_count"]),
                    "empirical_frequency": float(row["empirical_frequency"]),
                    "mc_passes_seen": int(row["mc_passes_seen"]),
                    "deterministic_rank": int(row["deterministic_rank"]),
                    "preselect_rank": int(row["preselect_rank"]),
                    "deterministic_mean_prob": float(row["deterministic_mean_prob"]),
                    "deterministic_mean_logp": float(row["deterministic_mean_logp"]),
                    "deterministic_min_position_logp": float(row["deterministic_min_position_logp"]),
                    "deterministic_perplexity": float(row["deterministic_perplexity"]),
                    "raw_pool_size": int(total_draws),
                    "unique_pool_size": int(len(unique_df)),
                    "preselected_pool_size": int(len(preselected)),
                }
            )
        canonical_df = pd.DataFrame(selected_rows)
        structure_df = canonical_df.copy()

    canonical_min_hamming, canonical_mean_hamming = pairwise_diversity_summary(
        canonical_df["candidate_seq"].astype(str).tolist() if not canonical_df.empty else []
    )
    summary = {
        "sample_id": sample_id,
        "pdb_id": pdb_id,
        "protocol": args.protocol,
        "raw_pool_size": int(total_draws),
        "unique_pool_size": int(len(unique_df)),
        "unique_fraction": float(len(unique_df) / max(total_draws, 1)),
        "preselected_pool_size": int(len(preselected)),
        "final_candidate_rows": int(len(canonical_df)),
        "final_unique_sequences": int(canonical_df["candidate_seq"].nunique()) if len(canonical_df) else 0,
        "deterministic_argmax_seq": deterministic_argmax_seq,
        "deterministic_argmax_recovery": deterministic_argmax_aar,
        "deterministic_mean_position_entropy": float(det_entropy.mean().item()),
        "selected_min_pairwise_hamming": canonical_min_hamming,
        "selected_mean_pairwise_hamming": canonical_mean_hamming,
        "dropout_passes": int(args.mc_passes),
        "temperature": float(args.temperature),
        "top_k": int(args.top_k),
        "top_p": float(args.top_p),
    }

    sample_dir = Path(args.output_dir) / "selected_by_sample"
    ensure_dir(sample_dir)
    write_dataframe_atomic(canonical_df, sample_dir / f"{sid}.csv")
    if args.protocol == "fair100":
        structure_dir = Path(args.output_dir) / "structure_candidates_by_sample"
        ensure_dir(structure_dir)
        write_dataframe_atomic(structure_df, structure_dir / f"{sid}.csv")
    done_dir = Path(args.output_dir) / "done"
    ensure_dir(done_dir)
    with open(done_dir / f"{sid}.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return canonical_df, structure_df, summary


def ideal_geometry_metrics(bb: torch.Tensor, design_indices: torch.Tensor) -> Dict[str, float]:
    if design_indices.numel() == 0:
        return {
            "geometry_n_ca_mae": np.nan,
            "geometry_ca_c_mae": np.nan,
            "geometry_c_o_mae": np.nan,
            "geometry_intraresidue_mae": np.nan,
        }
    selected = bb[design_indices]
    n_ca = torch.norm(selected[:, 0] - selected[:, 1], dim=-1)
    ca_c = torch.norm(selected[:, 1] - selected[:, 2], dim=-1)
    c_o = torch.norm(selected[:, 2] - selected[:, 3], dim=-1)
    e1 = torch.abs(n_ca - 1.458)
    e2 = torch.abs(ca_c - 1.525)
    e3 = torch.abs(c_o - 1.231)
    return {
        "geometry_n_ca_mae": float(e1.mean().item()),
        "geometry_ca_c_mae": float(e2.mean().item()),
        "geometry_c_o_mae": float(e3.mean().item()),
        "geometry_intraresidue_mae": float(torch.cat([e1, e2, e3]).mean().item()),
    }


def structure_stage(
    model: nn.Module,
    dataset_root: str,
    split: str,
    selected_csv: str,
    output_dir: str,
    device: torch.device,
    args: argparse.Namespace,
    effective_diffusion_steps: int,
) -> pd.DataFrame:
    candidates = pd.read_csv(selected_csv, dtype={"sample_id": str, "pdb_id": str, "design_id": str, "backbone_key": str})
    required = {"sample_id", "candidate_seq"}
    missing = required - set(candidates.columns)
    if missing:
        raise KeyError(f"selected CSV is missing columns: {sorted(missing)}")
    if "design_id" not in candidates.columns:
        candidates["design_id"] = [f"{sid}__cand{i:03d}" for i, sid in enumerate(candidates["sample_id"].astype(str))]
    if "backbone_key" not in candidates.columns:
        candidates["backbone_key"] = candidates["design_id"]

    dataset = PtFolderDataset(os.path.join(dataset_root, split))
    path_map = dataset.path_map()
    set_eval(model)

    shard_dir = Path(output_dir) / "backbone_shards"
    ensure_dir(shard_dir)
    structure_rows: List[Dict[str, Any]] = []
    shard_map: Dict[str, Dict[str, Any]] = {}
    shard_row_indices: List[int] = []
    shard_id = 0

    def flush_shard() -> None:
        nonlocal shard_map, shard_row_indices, shard_id
        if not shard_map:
            return
        shard_path = shard_dir / f"backbone_shard_{shard_id:05d}.pt"
        torch.save(shard_map, shard_path)
        for row_index in shard_row_indices:
            structure_rows[row_index]["backbone_pred_pt"] = str(shard_path)
        print(f"[INFO] saved backbone shard {shard_path} entries={len(shard_map)}", flush=True)
        shard_map = {}
        shard_row_indices = []
        shard_id += 1

    for sample_index, (sample_id, group) in enumerate(candidates.groupby("sample_id", sort=False), 1):
        path = path_map.get(str(sample_id))
        if path is None:
            pdb_ids = group["pdb_id"].dropna().astype(str).unique().tolist() if "pdb_id" in group else []
            for pdb_id in pdb_ids:
                if pdb_id in path_map:
                    path = path_map[pdb_id]
                    break
        if path is None:
            raise FileNotFoundError(f"No PT sample found for sample_id={sample_id}")
        raw_sample = torch.load(path, map_location="cpu")
        raw_design_mask = raw_sample["node_mask_design"].bool()
        design_indices_cpu = raw_design_mask.nonzero(as_tuple=False).view(-1)

        for _, source_row in group.iterrows():
            row = source_row.to_dict()
            seq = str(row.get("candidate_seq", row.get("pred_seq_top1", "")))
            conditioned = make_sequence_conditioned_input(
                raw_sample,
                seq,
                structure_noise_std=args.structure_noise_std,
                edge_rebuild_knn=args.edge_rebuild_knn,
            )
            conditioned_dev = move_to_device(conditioned, device)
            with torch.inference_mode():
                out = model(conditioned_dev, mode="graph")

            coarse_bb = out["bb_coords_coarse"].detach().cpu()
            coarse_ca = out["node_pos_coarse"].detach().cpu()
            refined_bb = out["bb_coords_pred"].detach().cpu()
            refined_ca = out["node_pos_pred"].detach().cpu()
            key = str(row.get("backbone_key") or row.get("design_id"))

            ca_shift = torch.norm(refined_ca[design_indices_cpu] - coarse_ca[design_indices_cpu], dim=-1)
            bb_shift = torch.norm(
                (refined_bb[design_indices_cpu] - coarse_bb[design_indices_cpu]).reshape(len(design_indices_cpu), -1),
                dim=-1,
            )
            ca_consistency = torch.norm(refined_ca[design_indices_cpu] - refined_bb[design_indices_cpu, 1], dim=-1)
            coarse_geometry = ideal_geometry_metrics(coarse_bb, design_indices_cpu)
            refined_geometry = ideal_geometry_metrics(refined_bb, design_indices_cpu)

            item: Dict[str, Any] = {
                "sample_id": str(sample_id),
                "pdb_id": str(row.get("pdb_id", sample_id)),
                "design_id": str(row.get("design_id", key)),
                "candidate_id": int(row.get("candidate_id", 0)),
                "backbone_key": key,
                "pred_seq_sampled": seq,
                "sequence_conditioned_backbone": True,
                "diffusion_steps": int(effective_diffusion_steps),
                "bb_coords_coarse": coarse_bb,
                "node_pos_coarse": coarse_ca,
                "bb_coords_pred": refined_bb,
                "node_pos_pred": refined_ca,
            }
            if args.save_diffusion_trajectory:
                item["diffusion_aux"] = [
                    {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in step.items()}
                    for step in out.get("diffusion_aux", [])
                ]
            shard_map[key] = item

            row.update(
                {
                    "sequence_conditioned_backbone": True,
                    "diffusion_steps": int(effective_diffusion_steps),
                    "dev_proxy_raw": float(out["dev_proxy_raw"].view(-1)[0].item())
                    if "dev_proxy_raw" in out
                    else np.nan,
                    "thera_score_raw": float(out["dev_proxy_raw"].view(-1)[0].item())
                    if "dev_proxy_raw" in out
                    else np.nan,
                    "cdr_ca_refine_shift_mean": float(ca_shift.mean().item()),
                    "cdr_ca_refine_shift_max": float(ca_shift.max().item()),
                    "cdr_bb_refine_shift_norm_mean": float(bb_shift.mean().item()),
                    "cdr_bb_refine_shift_norm_max": float(bb_shift.max().item()),
                    "refined_ca_backbone_consistency_mean": float(ca_consistency.mean().item()),
                    "coarse_geometry_intraresidue_mae": coarse_geometry["geometry_intraresidue_mae"],
                    "refined_geometry_intraresidue_mae": refined_geometry["geometry_intraresidue_mae"],
                    "geometry_mae_change_refined_minus_coarse": (
                        refined_geometry["geometry_intraresidue_mae"]
                        - coarse_geometry["geometry_intraresidue_mae"]
                    ),
                }
            )
            structure_rows.append(row)
            shard_row_indices.append(len(structure_rows) - 1)
            if len(shard_map) >= int(args.backbone_shard_size):
                flush_shard()

        print(
            f"[STRUCT] processed sample {sample_index}/{candidates['sample_id'].nunique()} "
            f"sample_id={sample_id} candidates={len(group)}",
            flush=True,
        )
    flush_shard()

    result = pd.DataFrame(structure_rows)
    result_path = Path(output_dir) / "sample_level_designs_with_structure.csv"
    write_dataframe_atomic(result, result_path)
    manifest = result[["sample_id", "design_id", "backbone_key", "backbone_pred_pt"]].copy()
    write_dataframe_atomic(manifest, Path(output_dir) / "backbone_shard_manifest.csv")

    if args.save_combined_backbone_pt:
        combined: Dict[str, Any] = {}
        for shard_path in sorted(shard_dir.glob("backbone_shard_*.pt")):
            combined.update(torch.load(shard_path, map_location="cpu"))
        combined_path = Path(output_dir) / "joint_backbone_predictions.pt"
        torch.save(combined, combined_path)
        print(f"[INFO] saved combined backbone file {combined_path} entries={len(combined)}")
    return result


def load_resumed_sample(output_dir: str, sample_id: str, protocol: str) -> Optional[Tuple[pd.DataFrame, pd.DataFrame, dict]]:
    sid = safe_filename(sample_id)
    done = Path(output_dir) / "done" / f"{sid}.json"
    selected = Path(output_dir) / "selected_by_sample" / f"{sid}.csv"
    if not (done.exists() and selected.exists()):
        return None
    with open(done, "r", encoding="utf-8") as handle:
        summary = json.load(handle)
    canonical = pd.read_csv(selected)
    if protocol == "fair100":
        structure_path = Path(output_dir) / "structure_candidates_by_sample" / f"{sid}.csv"
        structure = pd.read_csv(structure_path) if structure_path.exists() else canonical.drop_duplicates("candidate_seq")
    else:
        structure = canonical.copy()
    return canonical, structure, summary


def configure_protocol(args: argparse.Namespace) -> ProtocolConfig:
    defaults = PROTOCOL_DEFAULTS[args.protocol]
    args.mc_passes = int(args.mc_passes if args.mc_passes is not None else defaults.mc_passes)
    args.raw_draws = int(args.raw_draws if args.raw_draws is not None else defaults.raw_draws)
    args.preselect_top_k = int(
        args.preselect_top_k if args.preselect_top_k is not None else defaults.preselect_top_k
    )
    args.final_top_n = int(args.final_top_n if args.final_top_n is not None else defaults.final_top_n)
    if args.mc_passes <= 0 or args.raw_draws <= 0:
        raise ValueError("mc_passes and raw_draws must be positive")
    if args.protocol == "fair100" and args.raw_draws != 100:
        print("[WARN] fair100 was overridden to a raw budget different from 100")
    if args.protocol == "mc50000_top100" and args.raw_draws != 50000:
        print("[WARN] mc50000_top100 was overridden to a raw budget different from 50,000")
    return defaults


def main() -> None:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--protocol", required=True, choices=sorted(PROTOCOL_DEFAULTS))
    parser.add_argument("--stage", default="sample", choices=["sample", "structure", "all"])
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--sample_ids", default=None)
    parser.add_argument("--max_inputs", type=int, default=0)
    parser.add_argument("--selected_csv", default=None)
    parser.add_argument("--oas_prior_json", default=None)

    parser.add_argument("--mc_passes", type=int, default=None)
    parser.add_argument("--raw_draws", type=int, default=None)
    parser.add_argument("--preselect_top_k", type=int, default=None)
    parser.add_argument("--final_top_n", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--top_k", type=int, default=0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--sample_seed", type=int, default=2026)
    parser.add_argument("--score_chunk_size", type=int, default=10000)

    parser.add_argument("--expected_dropout", type=float, default=0.1)
    parser.set_defaults(strict_dropout=True)
    parser.add_argument("--strict_dropout", dest="strict_dropout", action="store_true")
    parser.add_argument("--allow_dropout_mismatch", dest="strict_dropout", action="store_false")

    parser.set_defaults(save_raw_pool=True, save_unique_pool=True, save_preselected_pool=True)
    parser.add_argument("--save_raw_pool", dest="save_raw_pool", action="store_true")
    parser.add_argument("--no_save_raw_pool", dest="save_raw_pool", action="store_false")
    parser.add_argument("--save_unique_pool", dest="save_unique_pool", action="store_true")
    parser.add_argument("--no_save_unique_pool", dest="save_unique_pool", action="store_false")
    parser.add_argument("--save_preselected_pool", dest="save_preselected_pool", action="store_true")
    parser.add_argument("--no_save_preselected_pool", dest="save_preselected_pool", action="store_false")
    parser.add_argument("--resume", action="store_true")

    parser.add_argument("--structure_noise_std", type=float, default=0.0)
    parser.add_argument("--edge_rebuild_knn", type=int, default=16)
    parser.add_argument("--diffusion_steps_override", type=int, default=None)
    parser.add_argument("--save_diffusion_trajectory", action="store_true")
    parser.add_argument("--backbone_shard_size", type=int, default=1000)
    parser.add_argument("--save_combined_backbone_pt", action="store_true")
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    protocol_defaults = configure_protocol(args)
    device = torch.device(args.device)
    require_structure = args.stage in {"structure", "all"}
    model, checkpoint_config, effective_diffusion_steps = build_model_from_checkpoint(
        args.checkpoint,
        device=device,
        diffusion_steps_override=args.diffusion_steps_override,
        require_structure_heads=require_structure,
    )
    inventory = validate_dropout(model, args.expected_dropout, args.strict_dropout)
    if args.diffusion_steps_override is not None:
        trained_steps = int(checkpoint_config.get("_checkpoint_diffusion_steps", effective_diffusion_steps))
        if int(args.diffusion_steps_override) != trained_steps:
            print(
                "[WARN] diffusion_steps_override differs from the checkpoint config. "
                "The current head is an iterative residual refiner; extra untrained iterations can drift."
            )

    run_config = {
        **vars(args),
        "effective_diffusion_steps": int(effective_diffusion_steps),
        "checkpoint_dropout": checkpoint_config.get("dropout", 0.1),
        "dropout_modules": inventory,
        "protocol_defaults": protocol_defaults.__dict__,
        "logits_averaged_across_mc_passes": False,
        "deterministic_rescoring": True,
        "deterministic_rescoring_temperature": 1.0,
        "deterministic_rescoring_top_k": 0,
        "deterministic_rescoring_top_p": 1.0,
    }
    with open(Path(args.output_dir) / "run_config.json", "w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2, default=str)

    oas_prior = load_oas_prior_json(args.oas_prior_json)
    sample_ids = parse_sample_ids(args.sample_ids)

    canonical_all: List[pd.DataFrame] = []
    structure_candidates_all: List[pd.DataFrame] = []
    summaries: List[dict] = []

    if args.stage in {"sample", "all"}:
        dataset = PtFolderDataset(
            os.path.join(args.dataset_root, args.split),
            sample_ids=sample_ids,
            max_inputs=args.max_inputs,
        )
        print(
            f"[INFO] protocol={args.protocol} stage={args.stage} inputs={len(dataset)} "
            f"raw_draws={args.raw_draws} mc_passes={args.mc_passes} "
            f"draws_per_pass={draws_per_pass(args.raw_draws, args.mc_passes)}",
            flush=True,
        )
        for index, raw_sample in enumerate(dataset, 1):
            sample_id = as_string(raw_sample.get("sample_id", f"sample_{index}"))
            resumed = load_resumed_sample(args.output_dir, sample_id, args.protocol) if args.resume else None
            if resumed is not None:
                canonical, structure_candidates, summary = resumed
                print(f"[RESUME] {sample_id}", flush=True)
            else:
                canonical, structure_candidates, summary = generate_one_sample(
                    model=model,
                    raw_sample=raw_sample,
                    device=device,
                    args=args,
                    protocol=protocol_defaults,
                    oas_prior=oas_prior,
                )
            canonical_all.append(canonical)
            structure_candidates_all.append(structure_candidates)
            summaries.append(summary)
            print(f"[INFO] completed {index}/{len(dataset)} sample={sample_id}", flush=True)

        canonical_df = pd.concat(canonical_all, ignore_index=True) if canonical_all else pd.DataFrame()
        structure_candidate_df = (
            pd.concat(structure_candidates_all, ignore_index=True) if structure_candidates_all else pd.DataFrame()
        )
        write_dataframe_atomic(canonical_df, Path(args.output_dir) / "sample_level_designs.csv")
        write_dataframe_atomic(
            structure_candidate_df,
            Path(args.output_dir) / "sample_level_designs_unique.csv",
        )
        write_dataframe_atomic(pd.DataFrame(summaries), Path(args.output_dir) / "pool_summary_by_sample.csv")

        overall = {
            "protocol": args.protocol,
            "checkpoint": args.checkpoint,
            "split": args.split,
            "n_input_samples": int(canonical_df["sample_id"].nunique()) if len(canonical_df) else 0,
            "n_candidate_rows": int(len(canonical_df)),
            "n_unique_candidate_sequences": int(canonical_df[["sample_id", "candidate_seq"]].drop_duplicates().shape[0])
            if len(canonical_df)
            else 0,
            "mean_unique_fraction": float(pd.DataFrame(summaries)["unique_fraction"].mean()) if summaries else np.nan,
            "min_unique_pool_size": int(pd.DataFrame(summaries)["unique_pool_size"].min()) if summaries else 0,
            "raw_draws_per_input": int(args.raw_draws),
            "mc_passes": int(args.mc_passes),
            "logits_averaged": False,
            "deterministic_rescoring": True,
        }
        with open(Path(args.output_dir) / "summary.json", "w", encoding="utf-8") as handle:
            json.dump(overall, handle, indent=2)
        print(json.dumps(overall, indent=2), flush=True)

    if args.stage in {"structure", "all"}:
        if args.selected_csv:
            selected_csv = args.selected_csv
        elif args.protocol == "fair100":
            selected_csv = str(Path(args.output_dir) / "sample_level_designs_unique.csv")
        else:
            selected_csv = str(Path(args.output_dir) / "sample_level_designs.csv")
        if not os.path.exists(selected_csv):
            raise FileNotFoundError(f"Structure input CSV does not exist: {selected_csv}")
        structure_stage(
            model=model,
            dataset_root=args.dataset_root,
            split=args.split,
            selected_csv=selected_csv,
            output_dir=args.output_dir,
            device=device,
            args=args,
            effective_diffusion_steps=effective_diffusion_steps,
        )


if __name__ == "__main__":
    main()
