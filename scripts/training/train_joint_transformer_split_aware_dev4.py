#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_joint_transformer_split_aware_dev4.py

Stable XAbGen-D v3.5 trainer with:
  1. OAS-CDR masked language pretraining / auxiliary training.
  2. OAS position + chain + CDR-tag context embeddings.
  3. Leakage-safe graph input preparation.
  4. CDR/design-only CA and backbone losses.
  5. Intra-CDR pairwise distance loss.
  6. CDR start/end anchor loss.
  7. node_pos_pred vs bb_coords_pred[:, CA] consistency loss.
  8. Delta guard to suppress structure explosions.
  9. Optional graph-dev4, OAS-dev4 and Thera-dev4 auxiliary developability regression.
     dev4 = [FvNetCharge, FvCSP, FvChargeAsymmetry, HISum].
     Thera-dev4 uses a separate thera_dev4_head by default to avoid disturbing
     the shared graph/OAS dev4 latent space.
 10. Multiple best checkpoints:
       best.pt
       best_val_ca_l1.pt
       best_structure_score.pt
       best_val_cdr_acc.pt
       best_oas_cdr_acc.pt

Assumptions:
  - models/joint_seq_struct_transformer.py defines
    JointSeqStructTransformerV35 and MASK_TOKEN_ID.
  - utils/structure_inputs_v35.py defines prepare_graph_inputs.
  - TinyTheraEncoder.forward() returns (pooled, h_seq), where h_seq is [B, L, D].
    If it does not, this script raises an explicit error during OAS-CDR training.

Recommended two-stage workflow:
  Stage A:
    --train_mode oas_pretrain
  Stage B:
    --train_mode joint --load_weights /path/to/oas_pretrain/checkpoint.pt
"""

from __future__ import annotations

import os
import sys
import re
import ast
import json
import time
import random
import argparse
import hashlib
from glob import glob
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

def resolve_scripts_root() -> Path:
    """Locate the Python package root that contains ``models`` and ``utils``.

    The production layout is:

        /data/lis/xabgen_v2/scripts/
        ├── models/
        ├── utils/
        ├── developability/
        └── training/

    ``XABGEN_SCRIPTS_ROOT`` is authoritative when set.  Otherwise, walk the
    trainer's ancestors so the script also works from a versioned directory
    nested below ``scripts/developability``.
    """
    candidates: List[Path] = []
    configured = os.environ.get("XABGEN_SCRIPTS_ROOT", "").strip()
    if configured:
        candidates.append(Path(configured).expanduser())

    script_path = Path(__file__).resolve()
    candidates.extend(script_path.parents)
    candidates.append(Path("/data/lis/xabgen_v2/scripts"))

    checked: List[str] = []
    seen = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        checked.append(str(candidate))
        if (
            (candidate / "models" / "joint_seq_struct_transformer.py").is_file()
            and (candidate / "models" / "modules" / "tri_context_block.py").is_file()
            and (candidate / "utils" / "structure_inputs_v35.py").is_file()
            and (candidate / "developability" / "dev4_metrics.py").is_file()
        ):
            return candidate

    raise RuntimeError(
        "Cannot locate the XAbGen scripts package root. Expected models/ and "
        "utils/ below /data/lis/xabgen_v2/scripts. Set "
        "XABGEN_SCRIPTS_ROOT=/data/lis/xabgen_v2/scripts. Checked: "
        + ", ".join(checked)
    )


SCRIPTS_ROOT = resolve_scripts_root()
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))
os.environ.setdefault("XABGEN_SCRIPTS_ROOT", str(SCRIPTS_ROOT))

from models.joint_seq_struct_transformer import (
    JointSeqStructTransformerV35,
    MASK_TOKEN_ID,
)

try:
    from utils.structure_inputs_v35 import prepare_graph_inputs
except Exception as e:
    raise RuntimeError(
        "Missing utils.structure_inputs_v35.prepare_graph_inputs. "
        "Leakage-safe training requires this utility."
    ) from e

try:
    from developability.dev4_metrics import graph_pt_filename_mode
except Exception as e:
    raise RuntimeError(
        "Missing developability.dev4_metrics.graph_pt_filename_mode. "
        "Expected it below XABGEN_SCRIPTS_ROOT/developability/."
    ) from e


AA_TO_ID = {
    "A": 0, "C": 1, "D": 2, "E": 3, "F": 4,
    "G": 5, "H": 6, "I": 7, "K": 8, "L": 9,
    "M": 10, "N": 11, "P": 12, "Q": 13, "R": 14,
    "S": 15, "T": 16, "V": 17, "W": 18, "Y": 19,
    "X": 20,
}
SEP_TOKEN_ID = 30
PAD_TOKEN_ID = 31
CDR_REGIONS = ["HCDR1", "HCDR2", "HCDR3", "LCDR1", "LCDR2", "LCDR3"]
DEV4_NAMES = ["FvNetCharge", "FvCSP", "FvChargeAsymmetry", "HISum"]
ARCH_CONFIG_KEYS = (
    "d_model",
    "pair_dim",
    "global_dim",
    "n_heads",
    "n_layers",
    "dropout",
    "recycle_steps",
    "diffusion_steps",
    "diffusion_max_step",
    "oas_max_len",
)
SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "dev": "val",
    "test": "test",
    "testing": "test",
}


# -----------------------------------------------------------------------------
# General helpers
# -----------------------------------------------------------------------------

def ensure_dir(path: str | Path) -> None:
    os.makedirs(path, exist_ok=True)


def torch_load_compat(path: str, map_location: Any = "cpu") -> Any:
    try:
        return torch.load(
            path, map_location=map_location, weights_only=False
        )
    except TypeError:
        return torch.load(path, map_location=map_location)


def canonical_split(value: Any) -> str:
    text = str(value).strip().lower()
    return SPLIT_ALIASES.get(text, text)


def stable_bucket(value: Any, n_buckets: int = 1000) -> int:
    digest = hashlib.blake2b(
        str(value).encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(digest, byteorder="big") % int(n_buckets)


def move_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def norm_col(c: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(c).lower())


def pick_col(cols: Iterable[str], candidates: Iterable[str]) -> Optional[str]:
    cols = list(cols)
    normed = {c: norm_col(c) for c in cols}
    cand_norm = [norm_col(x) for x in candidates]
    for cand in cand_norm:
        for c in cols:
            if normed[c] == cand:
                return c
    for cand in cand_norm:
        for c in cols:
            if cand in normed[c]:
                return c
    return None


def clean_seq(x: Any) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip().upper().replace(" ", "")
    return "".join([aa if aa in AA_TO_ID else "X" for aa in s if aa.isalpha()])


def encode_aa(seq: str) -> List[int]:
    return [AA_TO_ID.get(aa, AA_TO_ID["X"]) for aa in seq]


def parse_region_labels(x: Any) -> List[str]:
    if x is None or pd.isna(x):
        return []
    if isinstance(x, list):
        return [str(v) for v in x]
    s = str(x).strip()
    if not s:
        return []
    try:
        v = ast.literal_eval(s)
        if isinstance(v, list):
            return [str(t) for t in v]
    except Exception:
        pass
    if ";" in s:
        return [t.strip() for t in s.split(";") if t.strip()]
    if "," in s:
        return [t.strip() for t in s.split(",") if t.strip()]
    return []


def cdr_mask_from_labels(labels: List[str], seq_len: int) -> List[bool]:
    if len(labels) != seq_len:
        return [False] * seq_len
    out = []
    for lab in labels:
        lab_u = str(lab).upper().replace("_", "").replace("-", "")
        out.append("CDR" in lab_u)
    return out


def mark_subseq(mask: List[bool], seq: str, subseq: str, start_from: int = 0) -> int:
    subseq = clean_seq(subseq)
    if not subseq:
        return start_from
    pos = seq.find(subseq, start_from)
    if pos < 0:
        pos = seq.find(subseq)
    if pos >= 0:
        for i in range(pos, pos + len(subseq)):
            if 0 <= i < len(mask):
                mask[i] = True
        return pos + len(subseq)
    return start_from


def cdr_mask_from_cdr_strings(seq: str, cdrs: List[Any]) -> List[bool]:
    mask = [False] * len(seq)
    cursor = 0
    for cdr in cdrs:
        cursor = mark_subseq(mask, seq, cdr, cursor)
    return mask


# -----------------------------------------------------------------------------
# Datasets
# -----------------------------------------------------------------------------

def load_graph_dev4_map(
    graph_dev4_csv: str | None,
) -> Optional[Dict[str, Dict[str, Any]]]:
    if graph_dev4_csv is None:
        return None
    if not os.path.exists(graph_dev4_csv):
        raise FileNotFoundError(
            f"--graph_dev4_csv not found: {graph_dev4_csv}"
        )
    frame = pd.read_csv(graph_dev4_csv, low_memory=False)
    required = {"sample_id", "split", *DEV4_NAMES}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            f"Graph DEV4 CSV is missing required columns: {missing}"
        )
    ids = frame["sample_id"].astype(str)
    if ids.duplicated().any():
        examples = ids[ids.duplicated(False)].head(10).tolist()
        raise ValueError(
            f"Graph DEV4 CSV contains duplicate sample_id values: {examples}"
        )
    result: Dict[str, Dict[str, Any]] = {}
    for _, row in frame.iterrows():
        sample_id = str(row["sample_id"])
        target = torch.tensor(
            [float(row[name]) for name in DEV4_NAMES],
            dtype=torch.float32,
        )
        if target.numel() != 4 or not bool(torch.isfinite(target).all()):
            raise ValueError(
                f"Graph DEV4 target is invalid for sample_id={sample_id}"
            )
        result[sample_id] = {
            "split": canonical_split(row["split"]),
            "target": target,
        }
    print(
        f"[INFO] Loaded graph DEV4 sidecar: {len(result)} rows from "
        f"{graph_dev4_csv}",
        flush=True,
    )
    return result


class PtFolderDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str | None = None,
        graph_dev4_csv: str | None = None,
    ):
        self.files = sorted(glob(os.path.join(root, "*.pt")))
        if not self.files:
            raise FileNotFoundError(f"No .pt files found in {root}")
        self.split = canonical_split(split or Path(root).name)
        self.graph_dev4_map = load_graph_dev4_map(graph_dev4_csv)
        self.sample_ids: List[str] = []
        if self.graph_dev4_map is not None:
            file_ids = set()
            for path in self.files:
                sample = torch_load_compat(path, map_location="cpu")
                if not isinstance(sample, dict):
                    raise TypeError(
                        f"Graph PT sample is not dict-like: {path}"
                    )
                sample_id = str(
                    sample.get("sample_id", Path(path).stem)
                ).strip()
                filename_mode = graph_pt_filename_mode(
                    Path(path).stem,
                    sample_id,
                )
                if filename_mode is None:
                    raise ValueError(
                        "Graph PT filename is not a valid readable or "
                        "collision-safe mapping for sample_id: "
                        f"{Path(path).stem} / {sample_id}"
                    )
                if sample_id in file_ids:
                    raise ValueError(
                        f"Duplicate graph sample_id={sample_id} "
                        f"in split={self.split}"
                    )
                file_ids.add(sample_id)
                self.sample_ids.append(sample_id)
                label = self.graph_dev4_map.get(sample_id)
                if label is None:
                    raise ValueError(
                        f"Graph DEV4 sidecar lacks sample_id={sample_id} "
                        f"for split={self.split}"
                    )
                if label["split"] != self.split:
                    raise ValueError(
                        f"Graph DEV4 split mismatch for {sample_id}: "
                        f"{label['split']} != {self.split}"
                    )
            expected_ids = {
                sample_id
                for sample_id, label in self.graph_dev4_map.items()
                if label["split"] == self.split
            }
            extra = expected_ids - file_ids
            if extra:
                raise ValueError(
                    f"Graph DEV4 sidecar has {len(extra)} labels without PT "
                    f"files in split={self.split}; "
                    f"examples={sorted(extra)[:10]}"
                )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = torch_load_compat(self.files[idx], map_location="cpu")
        if self.graph_dev4_map is not None:
            sample_id = str(
                sample.get("sample_id", Path(self.files[idx]).stem)
            ).strip()
            expected_sample_id = self.sample_ids[idx]
            if sample_id != expected_sample_id:
                raise ValueError(
                    "Graph PT sample_id changed after dataset validation: "
                    f"{sample_id} != {expected_sample_id}"
                )
            filename_mode = graph_pt_filename_mode(
                Path(self.files[idx]).stem,
                sample_id,
            )
            if filename_mode is None:
                raise ValueError(
                    "Graph PT filename is not a valid readable or "
                    "collision-safe mapping for sample_id: "
                    f"{Path(self.files[idx]).stem} / {sample_id}"
                )
            sample["dev4_targets"] = self.graph_dev4_map[sample_id][
                "target"
            ].clone()
            sample["dev4_names"] = list(DEV4_NAMES)
        return sample



_OAS_DEV4_CACHE: Dict[str, Dict[str, torch.Tensor]] = {}


def load_oas_dev4_map(oas_dev4_csv: str | None):
    """Load OAS dev4 targets by sample_id.

    Expected columns:
      sample_id, FvNetCharge, FvCSP, FvChargeAsymmetry, HISum

    The map is cached because the train and validation OAS datasets may be
    constructed from the same large CSV.
    """
    if oas_dev4_csv is None:
        return None
    oas_dev4_csv = os.path.abspath(oas_dev4_csv)
    if oas_dev4_csv in _OAS_DEV4_CACHE:
        return _OAS_DEV4_CACHE[oas_dev4_csv]
    if not os.path.exists(oas_dev4_csv):
        raise FileNotFoundError(f"--oas_dev4_csv not found: {oas_dev4_csv}")

    header = pd.read_csv(oas_dev4_csv, nrows=0)
    if "sample_id" not in header.columns:
        raise ValueError(f"OAS dev4 CSV must contain sample_id column: {oas_dev4_csv}")

    missing = [c for c in DEV4_NAMES if c not in header.columns]
    if missing:
        raise ValueError(f"OAS dev4 CSV missing columns: {missing}")

    usecols = ["sample_id"] + DEV4_NAMES
    if "split" in header.columns:
        usecols.append("split")
    df = pd.read_csv(oas_dev4_csv, usecols=usecols, low_memory=False)
    ids = df["sample_id"].astype(str)
    if ids.duplicated().any():
        examples = ids[ids.duplicated(False)].head(10).tolist()
        raise ValueError(
            f"OAS DEV4 CSV contains duplicate sample_id values: {examples}"
        )

    out: Dict[str, torch.Tensor] = {}
    for _, r in df.iterrows():
        sid = str(r["sample_id"])
        target = torch.tensor(
            [float(r[c]) for c in DEV4_NAMES],
            dtype=torch.float32,
        )
        if not bool(torch.isfinite(target).all()):
            raise ValueError(
                f"OAS DEV4 target is non-finite for sample_id={sid}"
            )
        out[sid] = target

    _OAS_DEV4_CACHE[oas_dev4_csv] = out
    print(f"[INFO] Loaded OAS-dev4 map: {len(out)} rows from {oas_dev4_csv}", flush=True)
    return out


class OASCDRMaskedDataset(Dataset):
    """OAS paired heavy/light CDR-only MLM dataset.

    Reads oas_cdr_numbered.csv generated by build_oas_cdr_numbered_dataset.py.
    It supports both explicit region-label columns and cdr_h*/cdr_l* columns.
    """

    def __init__(
        self,
        csv_path: str,
        split: str = "train",
        max_rows: int = 0,
        max_len: int = 280,
        mask_prob: float = 0.30,
        mask_token_id: int = MASK_TOKEN_ID,
        seed: int = 42,
        drop_empty_cdr: bool = True,
        dev4_csv: str | None = None,
        require_predefined_split: bool = False,
        full_mask_probability: float = 0.0,
        deterministic_mask: bool = False,
        mask_all_cdr: bool = False,
    ):
        # Read, select the frozen split, and only then apply max_rows.  Applying
        # nrows before split filtering changes the effective validation set and
        # may even make it empty when the CSV is ordered by split.
        df = pd.read_csv(csv_path, low_memory=False)

        split_col = pick_col(df.columns, ["split"])
        if split_col is not None:
            split_values = df[split_col].map(canonical_split)
            df = df[split_values.eq(canonical_split(split))].copy()
        elif require_predefined_split:
            raise ValueError(
                f"--require_predefined_splits was set, but OAS CSV has no "
                f"split column: {csv_path}"
            )

        if max_rows is not None and int(max_rows) > 0:
            df = df.iloc[: int(max_rows)].copy()

        sid_col = pick_col(df.columns, ["sample_id", "entry", "id"])
        h_col = pick_col(df.columns, ["heavy_seq", "heavy_seq_aa", "vh_seq", "h_seq"])
        l_col = pick_col(df.columns, ["light_seq", "light_seq_aa", "vl_seq", "l_seq"])
        if h_col is None or l_col is None:
            raise ValueError(f"Cannot find heavy/light sequence columns in {csv_path}. Columns={df.columns.tolist()}")

        dev4_map = load_oas_dev4_map(dev4_csv)

        h_label_col = pick_col(df.columns, ["heavy_region_labels", "h_region_labels"])
        l_label_col = pick_col(df.columns, ["light_region_labels", "l_region_labels"])
        cdr_cols = {
            "h1": pick_col(df.columns, ["hcdr1", "cdr_h1", "h_cdr1"]),
            "h2": pick_col(df.columns, ["hcdr2", "cdr_h2", "h_cdr2"]),
            "h3": pick_col(df.columns, ["hcdr3", "cdr_h3", "h_cdr3"]),
            "l1": pick_col(df.columns, ["lcdr1", "cdr_l1", "l_cdr1"]),
            "l2": pick_col(df.columns, ["lcdr2", "cdr_l2", "l_cdr2"]),
            "l3": pick_col(df.columns, ["lcdr3", "cdr_l3", "l_cdr3"]),
        }

        rows: List[Tuple[str, str, List[bool], List[bool], str, Optional[torch.Tensor]]] = []
        for _, r in df.iterrows():
            sid = str(r.get(sid_col, f"oas_{_}")) if sid_col is not None else f"oas_{_}"
            heavy = clean_seq(r.get(h_col, ""))
            light = clean_seq(r.get(l_col, ""))
            if len(heavy) < 70 or len(light) < 45:
                continue

            h_mask = cdr_mask_from_labels(parse_region_labels(r.get(h_label_col, "")), len(heavy)) if h_label_col else [False] * len(heavy)
            l_mask = cdr_mask_from_labels(parse_region_labels(r.get(l_label_col, "")), len(light)) if l_label_col else [False] * len(light)

            if not any(h_mask):
                h_mask = cdr_mask_from_cdr_strings(heavy, [r.get(cdr_cols[k], "") for k in ["h1", "h2", "h3"] if cdr_cols[k]])
            if not any(l_mask):
                l_mask = cdr_mask_from_cdr_strings(light, [r.get(cdr_cols[k], "") for k in ["l1", "l2", "l3"] if cdr_cols[k]])

            if drop_empty_cdr and (not any(h_mask) or not any(l_mask)):
                continue

            dev4_target = dev4_map.get(sid) if dev4_map is not None else None
            rows.append((heavy, light, h_mask, l_mask, sid, dev4_target))

        if not rows:
            raise ValueError(f"OASCDRMaskedDataset is empty after filtering: {csv_path}, split={split}")

        self.rows = rows
        self.max_len = int(max_len)
        self.mask_prob = float(mask_prob)
        self.mask_token_id = int(mask_token_id)
        self.seed = int(seed)
        self.full_mask_probability = float(full_mask_probability)
        self.deterministic_mask = bool(deterministic_mask)
        self.mask_all_cdr = bool(mask_all_cdr)
        self.rng = random.Random(seed + (0 if split == "train" else 1237))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        heavy, light, h_mask, l_mask, sid, dev4_target = self.rows[idx]
        tokens = encode_aa(heavy) + [SEP_TOKEN_ID] + encode_aa(light)
        cdr_mask = h_mask + [False] + l_mask

        if len(tokens) > self.max_len:
            tokens = tokens[: self.max_len]
            cdr_mask = cdr_mask[: self.max_len]

        target = torch.tensor(tokens, dtype=torch.long)
        cdr_mask_t = torch.tensor(cdr_mask, dtype=torch.bool)
        mask_positions = torch.zeros_like(cdr_mask_t)

        cdr_idx = cdr_mask_t.nonzero(as_tuple=False).view(-1).tolist()
        rng = (
            random.Random(self.seed + 104729 * int(idx))
            if self.deterministic_mask
            else self.rng
        )
        use_full_mask = self.mask_all_cdr or (
            self.full_mask_probability > 0
            and rng.random() < self.full_mask_probability
        )
        if use_full_mask:
            mask_positions = cdr_mask_t.clone()
        else:
            for i in cdr_idx:
                if rng.random() < self.mask_prob:
                    mask_positions[i] = True
            if mask_positions.sum().item() == 0 and cdr_idx:
                mask_positions[rng.choice(cdr_idx)] = True

        inp = target.clone()
        inp[mask_positions] = self.mask_token_id

        return {
            "seq_tokens_input": inp,
            "seq_tokens_target": target,
            "cdr_mask": cdr_mask_t,
            "mask_positions": mask_positions,
            "sample_id": sid,
            "dev4_targets": dev4_target if dev4_target is not None else torch.full((4,), float("nan"), dtype=torch.float32),
        }


def oas_cdr_collate(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    max_len = max(x["seq_tokens_input"].numel() for x in batch)
    B = len(batch)
    seq_in = torch.full((B, max_len), PAD_TOKEN_ID, dtype=torch.long)
    seq_tgt = torch.full((B, max_len), PAD_TOKEN_ID, dtype=torch.long)
    cdr_mask = torch.zeros((B, max_len), dtype=torch.bool)
    mask_positions = torch.zeros((B, max_len), dtype=torch.bool)
    padding_mask = torch.ones((B, max_len), dtype=torch.bool)
    dev4_targets = torch.stack([x.get("dev4_targets", torch.full((4,), float("nan"))) for x in batch]).float()

    for i, x in enumerate(batch):
        L = x["seq_tokens_input"].numel()
        seq_in[i, :L] = x["seq_tokens_input"]
        seq_tgt[i, :L] = x["seq_tokens_target"]
        cdr_mask[i, :L] = x["cdr_mask"]
        mask_positions[i, :L] = x["mask_positions"]
        padding_mask[i, :L] = False

    return {
        "seq_tokens_input": seq_in,
        "seq_tokens_target": seq_tgt,
        "cdr_mask": cdr_mask,
        "mask_positions": mask_positions,
        "padding_mask": padding_mask,
        "dev4_targets": dev4_targets,
    }



_THERA_DEV4_CACHE: Dict[str, Dict[str, Any]] = {}


def seq_pair_key(heavy: str, light: str) -> str:
    return clean_seq(heavy) + "|" + clean_seq(light)


def load_thera_dev4_lookup(thera_dev4_csv: str | None) -> Optional[Dict[str, Any]]:
    """Load Thera-dev4 targets.

    Supports lookup by:
      - sample_id / therapeutic-like name fields
      - cleaned heavy_seq|light_seq sequence pair

    Expected dev4 columns:
      FvNetCharge, FvCSP, FvChargeAsymmetry, HISum

    The input is typically:
      data/processed/developability/thera_dev4_imgt_v1/thera_numbered_dev4.csv
    """
    if thera_dev4_csv is None:
        return None

    thera_dev4_csv = os.path.abspath(thera_dev4_csv)
    if thera_dev4_csv in _THERA_DEV4_CACHE:
        return _THERA_DEV4_CACHE[thera_dev4_csv]

    if not os.path.exists(thera_dev4_csv):
        raise FileNotFoundError(f"--thera_dev4_csv not found: {thera_dev4_csv}")

    df = pd.read_csv(thera_dev4_csv, low_memory=False)
    missing = [c for c in DEV4_NAMES if c not in df.columns]
    if missing:
        raise ValueError(f"Thera-dev4 CSV missing columns: {missing}")

    sid_cols = [
        c for c in ["sample_id", "Therapeutic", "therapeutic", "name", "antibody_name", "entry", "id"]
        if c in df.columns
    ]
    h_col = pick_col(df.columns, ["heavy_seq", "heavy_sequence", "vh_seq", "vh_sequence", "h_seq", "Sequence VH", "VH"])
    l_col = pick_col(df.columns, ["light_seq", "light_sequence", "vl_seq", "vl_sequence", "l_seq", "Sequence VL", "VL"])

    by_id: Dict[str, torch.Tensor] = {}
    by_seq: Dict[str, torch.Tensor] = {}
    ambiguous_ids: set[str] = set()

    for _, r in df.iterrows():
        target = torch.tensor([float(r[c]) for c in DEV4_NAMES], dtype=torch.float32)
        if not bool(torch.isfinite(target).all()):
            raise ValueError("Thera DEV4 CSV contains non-finite targets")

        for c in sid_cols:
            try:
                v = r.get(c)
                if pd.notna(v):
                    sid = str(v).strip()
                    if sid:
                        for key in {sid, sid.lower()}:
                            old = by_id.get(key)
                            if old is not None and not torch.allclose(
                                old,
                                target,
                                atol=1e-6,
                                rtol=1e-6,
                            ):
                                ambiguous_ids.add(key)
                            else:
                                by_id[key] = target
            except Exception:
                pass

        if h_col is not None and l_col is not None:
            key = seq_pair_key(r.get(h_col, ""), r.get(l_col, ""))
            if key != "|":
                old = by_seq.get(key)
                if old is not None and not torch.allclose(
                    old,
                    target,
                    atol=1e-6,
                    rtol=1e-6,
                ):
                    raise ValueError(
                        "Thera DEV4 CSV assigns conflicting targets to the "
                        "same exact VH|VL sequence"
                    )
                by_seq[key] = target

    for key in ambiguous_ids:
        by_id.pop(key, None)

    lookup = {
        "by_id": by_id,
        "by_seq": by_seq,
        "ambiguous_ids": ambiguous_ids,
    }
    _THERA_DEV4_CACHE[thera_dev4_csv] = lookup
    print(
        f"[INFO] Loaded Thera-dev4 lookup: id_keys={len(by_id)} "
        f"seq_keys={len(by_seq)} ambiguous_ids={len(ambiguous_ids)} "
        f"from {thera_dev4_csv}",
        flush=True,
    )
    return lookup


def lookup_thera_dev4_target(lookup: Optional[Dict[str, Any]], row: pd.Series, sid_col: Optional[str], heavy: str, light: str) -> Optional[torch.Tensor]:
    if lookup is None:
        return None

    by_id = lookup.get("by_id", {})
    by_seq = lookup.get("by_seq", {})

    # Exact sequence-pair matching is unambiguous for multi-arm therapeutics.
    # Name/sample_id fields may be shared by multiple arms.
    key = seq_pair_key(heavy, light)
    if key in by_seq:
        return by_seq[key]

    candidate_ids: List[str] = []
    if sid_col is not None:
        try:
            v = row.get(sid_col)
            if pd.notna(v):
                candidate_ids.append(str(v).strip())
        except Exception:
            pass

    for c in ["sample_id", "Therapeutic", "therapeutic", "name", "antibody_name", "entry", "id"]:
        if c in row.index:
            try:
                v = row.get(c)
                if pd.notna(v):
                    candidate_ids.append(str(v).strip())
            except Exception:
                pass

    for sid in candidate_ids:
        if sid in by_id:
            return by_id[sid]
        if sid.lower() in by_id:
            return by_id[sid.lower()]

    return None


class TheraCsvDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        split: str = "train",
        val_frac: float = 0.1,
        seed: int = 42,
        dev4_csv: str | None = None,
        require_predefined_split: bool = False,
        pair_reweight: bool = False,
    ):
        df = pd.read_csv(csv_path, low_memory=False)
        thera_dev4_lookup = load_thera_dev4_lookup(dev4_csv)
        sid_col = pick_col(df.columns, ["sample_id", "Therapeutic", "therapeutic", "name", "antibody_name", "entry", "id"])
        required = ["heavy_seq", "light_seq", "is_approved", "is_active"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Thera CSV missing columns: {missing}")

        df = df.dropna(subset=["heavy_seq", "light_seq"]).reset_index(drop=True)
        split_col = pick_col(df.columns, ["split"])
        if split_col is not None:
            split_values = df[split_col].map(canonical_split)
            self.df = df.loc[
                split_values.eq(canonical_split(split))
            ].reset_index(drop=True)
        else:
            if require_predefined_split:
                raise ValueError(
                    f"--require_predefined_splits was set, but Thera CSV has "
                    f"no split column: {csv_path}"
                )
            # Backward-compatible legacy fallback.  Do not use this route for
            # publication training because it ignores component boundaries.
            rng = random.Random(seed)
            idxs = list(range(len(df)))
            rng.shuffle(idxs)
            n_val = max(1, int(len(df) * val_frac))
            val_set = set(idxs[:n_val])
            keep = (
                [i not in val_set for i in range(len(df))]
                if canonical_split(split) == "train"
                else [i in val_set for i in range(len(df))]
            )
            self.df = df.loc[keep].reset_index(drop=True)

        if len(self.df) == 0:
            raise ValueError(
                f"TheraCsvDataset is empty after split filtering: "
                f"{csv_path}, split={split}"
            )

        self.sid_col = sid_col
        self.hum_col = pick_col(
            self.df.columns,
            ["humanness_proxy", "humanness_class", "humanness"],
        )
        self.format_col = pick_col(
            self.df.columns,
            ["format", "format_class", "antibody_format"],
        )

        base_weight = (
            pd.to_numeric(self.df["sample_weight"], errors="coerce")
            if "sample_weight" in self.df.columns
            else pd.Series(1.0, index=self.df.index)
        )
        base_weight = base_weight.fillna(1.0).clip(lower=0.0)
        if pair_reweight:
            pair_keys = (
                self.df["heavy_seq"].map(clean_seq)
                + "|"
                + self.df["light_seq"].map(clean_seq)
            )
            pair_frequency = pair_keys.map(pair_keys.value_counts()).clip(lower=1)
            base_weight = base_weight / pair_frequency.astype(float)
        self.sample_weights = base_weight.astype(float).tolist()

        self.dev4_targets: List[Optional[torch.Tensor]] = []
        for _, r in self.df.iterrows():
            heavy = clean_seq(r.get("heavy_seq", ""))
            light = clean_seq(r.get("light_seq", ""))
            self.dev4_targets.append(lookup_thera_dev4_target(thera_dev4_lookup, r, sid_col, heavy, light))

        if dev4_csv is not None:
            n_match = sum(t is not None for t in self.dev4_targets)
            print(f"[INFO] Thera-dev4 matched split={split}: {n_match}/{len(self.dev4_targets)}", flush=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        heavy = encode_aa(clean_seq(row["heavy_seq"]))
        light = encode_aa(clean_seq(row["light_seq"]))
        seq = heavy + [SEP_TOKEN_ID] + light

        hum = (
            row.get(self.hum_col, "unknown")
            if self.hum_col is not None
            else "unknown"
        )
        fmt = (
            row.get(self.format_col, "unknown")
            if self.format_col is not None
            else "unknown"
        )
        hum_map = {"humanized": 0, "human": 1, "chimeric": 2, "murine": 3, "other": 4, "unknown": 5}
        hum_id = hum_map.get(str(hum).lower(), 5)
        fmt_id = stable_bucket(fmt, 1000)

        dev4_target = self.dev4_targets[idx] if hasattr(self, "dev4_targets") else None
        sid = str(row.get(self.sid_col, f"thera_{idx}")) if getattr(self, "sid_col", None) is not None else f"thera_{idx}"
        approved_mask = float(row.get("is_approved_mask", 1.0))
        active_mask = float(row.get("is_active_mask", 1.0))

        return {
            "seq_tokens": torch.tensor(seq, dtype=torch.long),
            "padding_mask": torch.zeros(len(seq), dtype=torch.bool),
            "misc_feat": torch.tensor([len(heavy), len(light), float(hum_id), float(fmt_id) / 1000.0], dtype=torch.float32),
            "target_approved": torch.tensor(float(row["is_approved"]), dtype=torch.float32),
            "target_active": torch.tensor(float(row["is_active"]), dtype=torch.float32),
            "target_approved_mask": torch.tensor(approved_mask, dtype=torch.float32),
            "target_active_mask": torch.tensor(active_mask, dtype=torch.float32),
            "sample_weight": torch.tensor(self.sample_weights[idx], dtype=torch.float32),
            "sample_id": sid,
            "dev4_targets": dev4_target if dev4_target is not None else torch.full((4,), float("nan"), dtype=torch.float32),
        }


def thera_collate(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    max_len = max(x["seq_tokens"].numel() for x in batch)
    B = len(batch)
    seq = torch.full((B, max_len), PAD_TOKEN_ID, dtype=torch.long)
    padding_mask = torch.ones((B, max_len), dtype=torch.bool)
    misc = torch.zeros((B, 4), dtype=torch.float32)
    app = torch.zeros(B, dtype=torch.float32)
    act = torch.zeros(B, dtype=torch.float32)
    app_mask = torch.zeros(B, dtype=torch.float32)
    act_mask = torch.zeros(B, dtype=torch.float32)
    sample_weight = torch.ones(B, dtype=torch.float32)
    dev4_targets = torch.stack([x.get("dev4_targets", torch.full((4,), float("nan"))) for x in batch]).float()

    for i, x in enumerate(batch):
        L = x["seq_tokens"].numel()
        seq[i, :L] = x["seq_tokens"]
        padding_mask[i, :L] = False
        misc[i] = x["misc_feat"]
        app[i] = x["target_approved"]
        act[i] = x["target_active"]
        app_mask[i] = x.get("target_approved_mask", torch.tensor(1.0))
        act_mask[i] = x.get("target_active_mask", torch.tensor(1.0))
        sample_weight[i] = x.get("sample_weight", torch.tensor(1.0))

    return {
        "seq_tokens": seq,
        "padding_mask": padding_mask,
        "misc_feat": misc,
        "target_approved": app,
        "target_active": act,
        "target_approved_mask": app_mask,
        "target_active_mask": act_mask,
        "sample_weight": sample_weight,
        "dev4_targets": dev4_targets,
    }


# -----------------------------------------------------------------------------
# Model helpers
# -----------------------------------------------------------------------------

def ensure_oas_context_modules(model: torch.nn.Module, max_len: int = 512) -> torch.nn.Module:
    """Register trainable OAS-specific context embeddings.

    These modules inject sequence order, heavy/light chain identity, and CDR tags
    into OAS-CDR MLM. They are intentionally only used by the OAS loss branch.
    """
    d_model = model.aa_emb.embedding_dim

    if not hasattr(model, "oas_pos_emb"):
        model.oas_pos_emb = torch.nn.Embedding(max_len, d_model)
    if not hasattr(model, "oas_chain_emb"):
        # 0=heavy, 1=light, 2=separator/pad
        model.oas_chain_emb = torch.nn.Embedding(3, d_model)
    if not hasattr(model, "oas_cdr_tag_emb"):
        # 0=framework/non-CDR, 1=CDR
        model.oas_cdr_tag_emb = torch.nn.Embedding(2, d_model)

    return model



def ensure_dev4_head(model):
    """Register four-property developability regression head.

    Targets:
      FvNetCharge, FvCSP, FvChargeAsymmetry, HISum
    """
    import torch.nn as nn

    d_model = model.d_model if hasattr(model, "d_model") else model.aa_emb.embedding_dim

    if not hasattr(model, "dev4_head"):
        model.dev4_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, 4),
        )

    return model


def ensure_thera_dev4_head(model):
    """Register a separate Thera-dev4 head.

    We intentionally do not share this head with graph/OAS dev4 in the first
    Thera-calibration experiment, because Thera-SAbDab is much smaller and
    should weakly calibrate therapeutic developability without perturbing the
    main graph/OAS developability latent space.
    """
    import torch.nn as nn

    d_model = model.d_model if hasattr(model, "d_model") else model.aa_emb.embedding_dim

    if not hasattr(model, "thera_dev4_head"):
        model.thera_dev4_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, 4),
        )

    return model


def load_dev4_norm(norm_json, device):
    if norm_json is None:
        return None

    import json
    import torch

    with open(norm_json, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if "normalization" in obj:
        norm = obj["normalization"]
    elif "stats" in obj:
        norm = obj["stats"]
    else:
        norm = obj

    mean = []
    std = []
    for name in DEV4_NAMES:
        mean.append(float(norm[name]["mean"]))
        s = float(norm[name]["std"])
        if s <= 1e-8:
            s = 1.0
        std.append(s)

    return {
        "names": DEV4_NAMES,
        "mean": torch.tensor(mean, dtype=torch.float32, device=device),
        "std": torch.tensor(std, dtype=torch.float32, device=device),
    }


def make_model(args: argparse.Namespace, device: torch.device) -> torch.nn.Module:
    kwargs = dict(
        d_model=args.d_model,
        pair_dim=args.pair_dim,
        global_dim=args.global_dim,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        recycle_steps=args.recycle_steps,
        diffusion_steps=args.diffusion_steps,
        edge_chunk_size=args.edge_chunk_size,
    )

    try:
        model = JointSeqStructTransformerV35(**kwargs, diffusion_max_step=args.diffusion_max_step)
    except TypeError:
        print("[WARN] Model does not accept diffusion_max_step. Run the stable diffusion patch if you need step-wise clamp.")
        model = JointSeqStructTransformerV35(**kwargs)

    model = ensure_oas_context_modules(model, max_len=args.oas_max_len)
    model = ensure_dev4_head(model)
    model = ensure_thera_dev4_head(model)
    return model.to(device)


def validate_checkpoint_architecture(
    ckpt: Any,
    args: argparse.Namespace,
    checkpoint_path: str,
) -> None:
    """Fail when a staged checkpoint was produced by another architecture."""
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get("config"), dict):
        print(
            f"[WARN] Checkpoint has no architecture config to validate: "
            f"{checkpoint_path}",
            flush=True,
        )
        return

    saved = ckpt["config"]
    mismatches = {}
    for key in ARCH_CONFIG_KEYS:
        if key not in saved or not hasattr(args, key):
            continue
        old = saved[key]
        new = getattr(args, key)
        if isinstance(old, float) or isinstance(new, float):
            equal = abs(float(old) - float(new)) <= 1e-12
        else:
            equal = old == new
        if not equal:
            mismatches[key] = {"checkpoint": old, "current": new}

    if mismatches:
        raise ValueError(
            "Checkpoint architecture/config does not match the current stage: "
            f"{json.dumps(mismatches, ensure_ascii=False)}"
        )


def load_resume(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    resume_path: Optional[str],
    device: torch.device,
    args: argparse.Namespace,
    strict: bool = True,
) -> int:
    """Resume the same stage, including optimizer state and epoch number."""
    if not resume_path:
        return 0

    ckpt = torch_load_compat(resume_path, map_location=device)
    validate_checkpoint_architecture(ckpt, args, resume_path)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=strict)
    print(f"[INFO] Loaded resume from {resume_path}; missing={len(missing)} unexpected={len(unexpected)}")

    if not isinstance(ckpt, dict) or "optimizer_state_dict" not in ckpt:
        raise ValueError(
            "--resume_exact requires a checkpoint with optimizer_state_dict. "
            "Use last.pt from the same stage, or use --load_weights for a "
            "new stage."
        )
    if optimizer is None:
        raise ValueError("--resume_exact requires an optimizer")
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    print("[INFO] Optimizer state loaded.", flush=True)

    return int(ckpt.get("epoch", 0)) if isinstance(ckpt, dict) else 0


def load_weights_only(
    model: torch.nn.Module,
    checkpoint_path: Optional[str],
    device: torch.device,
    args: argparse.Namespace,
    strict: bool = True,
) -> None:
    """Load model parameters for a new stage without optimizer/epoch state."""
    if not checkpoint_path:
        return
    ckpt = torch_load_compat(checkpoint_path, map_location=device)
    validate_checkpoint_architecture(ckpt, args, checkpoint_path)
    state = (
        ckpt["model_state_dict"]
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt
        else ckpt
    )
    missing, unexpected = model.load_state_dict(state, strict=strict)
    print(
        f"[INFO] Loaded weights-only from {checkpoint_path}; "
        f"missing={len(missing)} unexpected={len(unexpected)}",
        flush=True,
    )


def build_oas_prior(path: Optional[str], device: torch.device) -> Optional[torch.Tensor]:
    if not path or not os.path.exists(path):
        return None

    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    aa_order = list("ACDEFGHIKLMNPQRSTVWY")
    prior = torch.ones(21, dtype=torch.float32, device=device)
    src = obj.get("heavy", obj) if isinstance(obj, dict) else {}
    for i, aa in enumerate(aa_order):
        prior[i] = float(src.get(aa, 0.0))
    if prior.sum() <= 0:
        return torch.ones_like(prior) / prior.numel()
    return prior / prior.sum()


# -----------------------------------------------------------------------------
# Losses
# -----------------------------------------------------------------------------

def compute_oas_kl(logits: torch.Tensor, prior: Optional[torch.Tensor], framework_mask: torch.Tensor, cdr_mask: torch.Tensor, fw_weight: float = 0.01, cdr_weight: float = 0.001) -> torch.Tensor:
    if prior is None:
        return logits.new_tensor(0.0)

    logp = F.log_softmax(logits, dim=-1)
    prior = prior.view(1, -1).expand_as(logp).clamp(min=1e-8)
    kl = (logp.exp() * (logp - prior.log())).sum(dim=-1)

    loss = logits.new_tensor(0.0)
    if framework_mask.sum() > 0:
        loss = loss + fw_weight * kl[framework_mask].mean()
    if cdr_mask.sum() > 0:
        loss = loss + cdr_weight * kl[cdr_mask].mean()
    return loss


def weighted_design_ce(logits: torch.Tensor, targets: torch.Tensor, design_mask: torch.Tensor, region_str: Optional[Any] = None, epitope_distance: Optional[torch.Tensor] = None) -> torch.Tensor:
    if design_mask.sum() == 0:
        return logits.new_tensor(0.0)

    ce = F.cross_entropy(logits[design_mask], targets[design_mask], reduction="none")
    weights = torch.ones_like(ce)

    if region_str is not None:
        region_list = region_str.tolist() if isinstance(region_str, torch.Tensor) else list(region_str)
        design_idx = design_mask.nonzero(as_tuple=False).view(-1).tolist()
        for k, idx in enumerate(design_idx):
            r = str(region_list[idx])
            if r == "HCDR3":
                weights[k] *= 2.0
            elif r in {"HCDR1", "HCDR2"}:
                weights[k] *= 1.4
            elif r in {"LCDR1", "LCDR2", "LCDR3"}:
                weights[k] *= 1.2

    if epitope_distance is not None:
        d = epitope_distance[design_mask].view(-1)
        weights = weights * (1.0 + torch.exp(-0.2 * d.clamp(min=0.0, max=30.0)))

    return (weights * ce).mean()


def masked_smooth_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    if mask.sum() == 0:
        return pred.new_tensor(0.0)
    return F.smooth_l1_loss(pred[mask], target[mask], beta=beta)


def to_region_list(region_str: Optional[Any]) -> Optional[List[str]]:
    if region_str is None:
        return None
    if isinstance(region_str, torch.Tensor):
        return [str(x) for x in region_str.detach().cpu().tolist()]
    return [str(x) for x in list(region_str)]


def intra_cdr_pair_distance_loss(pred_ca: torch.Tensor, true_ca: torch.Tensor, region_str: Optional[Any], struct_mask: torch.Tensor, k_neighbors: int = 16) -> torch.Tensor:
    regions = to_region_list(region_str)
    if regions is None:
        return pred_ca.new_tensor(0.0)

    losses = []
    for r in CDR_REGIONS:
        idx = [i for i, lab in enumerate(regions) if lab == r and bool(struct_mask[i].item())]
        if len(idx) < 3:
            continue
        idx_t = torch.tensor(idx, device=pred_ca.device, dtype=torch.long)
        p = pred_ca[idx_t]
        t = true_ca[idx_t]
        d_pred = torch.cdist(p, p)
        d_true = torch.cdist(t, t)

        kn = min(k_neighbors, d_true.size(0) - 1)
        nbr = torch.topk(d_true, k=kn + 1, largest=False).indices[:, 1:]
        row = torch.arange(d_true.size(0), device=d_true.device).unsqueeze(1).expand_as(nbr)
        losses.append(F.smooth_l1_loss(d_pred[row, nbr], d_true[row, nbr], beta=1.0))

    if not losses:
        return pred_ca.new_tensor(0.0)
    return torch.stack(losses).mean()


def cdr_anchor_loss(pred_ca: torch.Tensor, true_ca: torch.Tensor, region_str: Optional[Any], struct_mask: torch.Tensor) -> torch.Tensor:
    regions = to_region_list(region_str)
    if regions is None:
        return pred_ca.new_tensor(0.0)

    idxs: List[int] = []
    for r in CDR_REGIONS:
        ids = [i for i, lab in enumerate(regions) if lab == r and bool(struct_mask[i].item())]
        if ids:
            idxs.append(ids[0])
            idxs.append(ids[-1])

    if not idxs:
        return pred_ca.new_tensor(0.0)

    idx_t = torch.tensor(sorted(set(idxs)), device=pred_ca.device, dtype=torch.long)
    return F.smooth_l1_loss(pred_ca[idx_t], true_ca[idx_t], beta=1.0)


def delta_guard_loss(pred_ca: torch.Tensor, input_ca: torch.Tensor, struct_mask: torch.Tensor, threshold: float = 8.0) -> torch.Tensor:
    if struct_mask.sum() == 0:
        return pred_ca.new_tensor(0.0)
    delta = torch.norm(pred_ca[struct_mask] - input_ca[struct_mask], dim=-1)
    return torch.relu(delta - threshold).pow(2).mean()


def backbone_bond_loss(bb_coords: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    idx = mask.nonzero(as_tuple=False).view(-1)
    if idx.numel() == 0:
        return bb_coords.new_tensor(0.0)

    bb = bb_coords[idx]
    n_ca = torch.norm(bb[:, 0] - bb[:, 1], dim=-1)
    ca_c = torch.norm(bb[:, 1] - bb[:, 2], dim=-1)
    c_o = torch.norm(bb[:, 2] - bb[:, 3], dim=-1)

    return (
        F.smooth_l1_loss(n_ca, torch.full_like(n_ca, 1.46), beta=0.1)
        + F.smooth_l1_loss(ca_c, torch.full_like(ca_c, 1.53), beta=0.1)
        + F.smooth_l1_loss(c_o, torch.full_like(c_o, 1.24), beta=0.1)
    ) / 3.0



def dev4_loss_from_graph_output(model, out, sample, args):
    """Normalized SmoothL1 loss for four developability descriptors.

    dev4_targets raw order:
      [FvNetCharge, FvCSP, FvChargeAsymmetry, HISum]
    """
    if not hasattr(model, "dev4_head"):
        return out["aa_logits"].new_tensor(0.0), {
            "loss_dev4": 0.0,
            "dev4_mae_raw": 0.0,
        }

    if "dev4_targets" not in sample:
        return out["aa_logits"].new_tensor(0.0), {
            "loss_dev4": 0.0,
            "dev4_mae_raw": 0.0,
        }

    target_raw = sample["dev4_targets"].float().to(out["aa_logits"].device).view(-1)

    if target_raw.numel() != 4:
        return out["aa_logits"].new_tensor(0.0), {
            "loss_dev4": 0.0,
            "dev4_mae_raw": 0.0,
        }

    h = out["hidden"]

    if "chain_role_ids" in sample:
        # Usually 0/1 correspond to antibody heavy/light chains and antigen has larger role id.
        ab_mask = sample["chain_role_ids"].long().to(h.device) <= 1
    else:
        ab_mask = torch.ones(h.shape[0], dtype=torch.bool, device=h.device)

    if ab_mask.sum() > 0:
        pooled = h[ab_mask].mean(dim=0, keepdim=True)
    else:
        pooled = h.mean(dim=0, keepdim=True)

    pred_norm = model.dev4_head(pooled).view(-1)

    norm = getattr(args, "_dev4_norm", None)
    if norm is not None:
        mean = norm["mean"]
        std = norm["std"]
        target_norm = (target_raw - mean) / std
        pred_raw = pred_norm * std + mean
    else:
        target_norm = target_raw
        pred_raw = pred_norm

    loss = F.smooth_l1_loss(pred_norm, target_norm, beta=1.0)
    mae_raw = torch.mean(torch.abs(pred_raw.detach() - target_raw.detach())).item()

    return loss, {
        "loss_dev4": float(loss.item()),
        "dev4_mae_raw": float(mae_raw),
    }


def graph_loss(
    model: torch.nn.Module,
    sample: Dict[str, Any],
    args: argparse.Namespace,
    oas_prior: Optional[torch.Tensor] = None,
    structure_noise_std: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    effective_noise = (
        args.structure_noise_std
        if structure_noise_std is None
        else float(structure_noise_std)
    )
    sample = prepare_graph_inputs(
        sample,
        mask_plm=True,
        mask_scalar_dims=None,
        mask_structure=True,
        structure_noise_std=effective_noise,
    )
    sample = move_to_device(sample, args._device)
    out = model(sample, mode="graph")

    aa_logits = out["aa_logits"]
    bb_pred = out["bb_coords_pred"]
    node_pos_pred = out["node_pos_pred"]
    bb_coarse = out["bb_coords_coarse"]
    node_pos_coarse = out["node_pos_coarse"]

    design_mask = sample["node_mask_design"].bool()
    cdr_mask = sample["cdr_mask"].bool()
    struct_mask = design_mask | cdr_mask
    framework_mask = sample["framework_mask"].bool()

    aa_target = sample["node_label_aa"].long()
    bb_target = sample["bb_coords"].float()
    ca_target = bb_target[:, 1, :]
    ca_input = sample["node_pos_input"].float()

    region_str = sample.get("node_region_str", None)
    epi_dist = sample["node_epitope_distance"].view(-1) if "node_epitope_distance" in sample else None
    epi_contact = sample.get("node_epitope_contact_count", torch.zeros_like(design_mask, dtype=torch.float32))
    epi_target = (epi_contact.view(-1) > 0).float()

    mask_ca = struct_mask.view(-1, 1).expand_as(ca_target)
    mask_bb = struct_mask.view(-1, 1, 1).expand_as(bb_target)

    loss_aa = weighted_design_ce(aa_logits, aa_target, design_mask, region_str=region_str, epitope_distance=epi_dist)
    loss_bb = masked_smooth_l1(bb_pred, bb_target, mask_bb)
    loss_ca = masked_smooth_l1(node_pos_pred, ca_target, mask_ca)
    loss_bb_coarse = masked_smooth_l1(bb_coarse, bb_target, mask_bb)
    loss_ca_coarse = masked_smooth_l1(node_pos_coarse, ca_target, mask_ca)
    loss_pair = intra_cdr_pair_distance_loss(node_pos_pred, ca_target, region_str, struct_mask, k_neighbors=args.pair_dist_k)
    loss_anchor = cdr_anchor_loss(node_pos_pred, ca_target, region_str, struct_mask)
    loss_delta = delta_guard_loss(node_pos_pred, ca_input, struct_mask, threshold=args.delta_guard_threshold)
    loss_bond = backbone_bond_loss(bb_pred, struct_mask)
    loss_node_bb_cons = masked_smooth_l1(node_pos_pred, bb_pred[:, 1, :], mask_ca)
    loss_refine_cons = masked_smooth_l1(bb_pred, bb_coarse.detach(), mask_bb)

    loss_contact = F.binary_cross_entropy_with_logits(out["contact_logits"], epi_target)
    loss_para = F.binary_cross_entropy_with_logits(out["paratope_logits"], design_mask.float())
    loss_oas_prior = compute_oas_kl(aa_logits, oas_prior, framework_mask, cdr_mask)
    loss_dev4, dev4_logs = dev4_loss_from_graph_output(model, out, sample, args)

    total = (
        args.lambda_seq * loss_aa
        + args.lambda_bb * loss_bb
        + args.lambda_ca * loss_ca
        + args.lambda_bb_coarse * loss_bb_coarse
        + args.lambda_ca_coarse * loss_ca_coarse
        + args.lambda_pair_dist * loss_pair
        + args.lambda_anchor * loss_anchor
        + args.lambda_delta_guard * loss_delta
        + args.lambda_bond * loss_bond
        + args.lambda_node_bb_cons * loss_node_bb_cons
        + args.lambda_refine_cons * loss_refine_cons
        + args.lambda_contact * loss_contact
        + args.lambda_paratope * loss_para
        + args.lambda_oas_prior * loss_oas_prior
        + args.lambda_dev4 * loss_dev4
    )

    pred = aa_logits.argmax(dim=-1)
    cdr_acc = (pred[design_mask] == aa_target[design_mask]).float().mean().item() if design_mask.sum() > 0 else 0.0
    ca_l1 = F.l1_loss(node_pos_pred[struct_mask], ca_target[struct_mask]).item() if struct_mask.sum() > 0 else 0.0
    bb_ca_l1 = F.l1_loss(bb_pred[:, 1, :][struct_mask], ca_target[struct_mask]).item() if struct_mask.sum() > 0 else 0.0
    delta_mean = torch.norm(node_pos_pred[struct_mask] - ca_input[struct_mask], dim=-1).mean().item() if struct_mask.sum() > 0 else 0.0

    return total, {
        "loss": float(total.item()),
        "loss_aa": float(loss_aa.item()),
        "loss_bb": float(loss_bb.item()),
        "loss_ca": float(loss_ca.item()),
        "loss_pair": float(loss_pair.item()),
        "loss_anchor": float(loss_anchor.item()),
        "loss_delta": float(loss_delta.item()),
        "loss_node_bb_cons": float(loss_node_bb_cons.item()),
        "cdr_acc": float(cdr_acc),
        "ca_l1": float(ca_l1),
        "bb_ca_l1": float(bb_ca_l1),
        "delta_mean": float(delta_mean),
        "loss_dev4": dev4_logs["loss_dev4"],
        "dev4_mae_raw": dev4_logs["dev4_mae_raw"],
    }



def oas_dev4_loss_from_hseq(model, h_seq, batch, device, args):
    if not hasattr(model, "dev4_head"):
        return h_seq.new_tensor(0.0), {"oas_dev4_loss": 0.0, "oas_dev4_mae_raw": 0.0}
    if "dev4_targets" not in batch:
        return h_seq.new_tensor(0.0), {"oas_dev4_loss": 0.0, "oas_dev4_mae_raw": 0.0}

    target_raw = batch["dev4_targets"].float().to(device)
    valid_target = torch.isfinite(target_raw).all(dim=-1)
    if valid_target.sum().item() == 0:
        return h_seq.new_tensor(0.0), {"oas_dev4_loss": 0.0, "oas_dev4_mae_raw": 0.0}

    padding_mask = batch["padding_mask"].bool().to(device)
    seq_in = batch["seq_tokens_input"].long().to(device)
    valid_res = (~padding_mask) & (seq_in != SEP_TOKEN_ID)
    denom = valid_res.float().sum(dim=1, keepdim=True).clamp(min=1.0)
    pooled = (h_seq * valid_res.float().unsqueeze(-1)).sum(dim=1) / denom

    pooled = pooled[valid_target]
    target_raw = target_raw[valid_target]

    pred_norm = model.dev4_head(pooled)

    norm = getattr(args, "_oas_dev4_norm", None)
    if norm is None:
        norm = getattr(args, "_dev4_norm", None)

    if norm is not None:
        mean = norm["mean"].to(device)
        std = norm["std"].to(device)
        target_norm = (target_raw - mean) / std
        pred_raw = pred_norm * std + mean
    else:
        target_norm = target_raw
        pred_raw = pred_norm

    loss = F.smooth_l1_loss(pred_norm, target_norm, beta=1.0)
    mae_raw = torch.mean(torch.abs(pred_raw.detach() - target_raw.detach())).item()

    return loss, {
        "oas_dev4_loss": float(loss.item()),
        "oas_dev4_mae_raw": float(mae_raw),
    }


def oas_cdr_loss(model: torch.nn.Module, batch: Dict[str, torch.Tensor], device: torch.device, args=None) -> Tuple[torch.Tensor, Dict[str, float]]:
    batch = move_to_device(batch, device)
    seq_in = batch["seq_tokens_input"].long()
    target = batch["seq_tokens_target"].long()
    mask_positions = batch["mask_positions"].bool()
    padding_mask = batch["padding_mask"].bool()
    cdr_mask = batch["cdr_mask"].bool()

    B, L = seq_in.shape
    x = model.aa_emb(seq_in)

    # OAS-specific context embeddings: position, heavy/light chain, CDR tag.
    if hasattr(model, "oas_pos_emb"):
        max_pos = model.oas_pos_emb.num_embeddings
        pos_ids = torch.arange(L, device=device).clamp(max=max_pos - 1).view(1, L).expand(B, L)
        x = x + model.oas_pos_emb(pos_ids)

    if hasattr(model, "oas_chain_emb"):
        chain_ids = torch.full_like(seq_in, 2)
        for b in range(B):
            sep = (seq_in[b] == SEP_TOKEN_ID).nonzero(as_tuple=False).view(-1)
            if sep.numel() > 0:
                sep_i = int(sep[0].item())
                chain_ids[b, :sep_i] = 0
                chain_ids[b, sep_i] = 2
                chain_ids[b, sep_i + 1:] = 1
            else:
                chain_ids[b, :] = 0
        chain_ids = chain_ids.masked_fill(padding_mask, 2)
        x = x + model.oas_chain_emb(chain_ids.clamp(min=0, max=2))

    if hasattr(model, "oas_cdr_tag_emb"):
        x = x + model.oas_cdr_tag_emb(cdr_mask.long().clamp(min=0, max=1))

    enc_out = model.thera_seq_encoder(x, padding_mask)

    h_seq = None
    if isinstance(enc_out, (tuple, list)):
        for item in enc_out:
            if isinstance(item, torch.Tensor) and item.dim() == 3:
                h_seq = item
                break
    elif isinstance(enc_out, torch.Tensor) and enc_out.dim() == 3:
        h_seq = enc_out

    if h_seq is None:
        raise RuntimeError(
            "OAS-CDR MLM needs residue-level hidden states [B,L,D], but "
            f"thera_seq_encoder returned {type(enc_out)}. Patch TinyTheraEncoder.forward() "
            "to return (pooled, h_seq)."
        )

    logits = model.aa_head(h_seq)
    if logits.dim() != 3 or logits.shape[:2] != target.shape:
        raise RuntimeError(f"OAS-CDR logits shape error: logits={tuple(logits.shape)}, target={tuple(target.shape)}")

    valid = mask_positions & (target < 21)
    if valid.sum().item() == 0:
        loss = logits.sum() * 0.0
        acc = 0.0
        top3 = 0.0
    else:
        loss = F.cross_entropy(logits[valid], target[valid])
        pred = logits.argmax(dim=-1)
        acc = (pred[valid] == target[valid]).float().mean().item()
        topk = logits[valid].topk(k=min(3, logits.shape[-1]), dim=-1).indices
        top3 = (topk == target[valid].unsqueeze(-1)).any(dim=-1).float().mean().item()

    if args is not None and getattr(args, "lambda_oas_dev4", 0.0) > 0:
        loss_dev4, dev4_logs = oas_dev4_loss_from_hseq(model, h_seq, batch, device, args)
        loss_total = loss + float(getattr(args, "lambda_oas_dev4", 0.0)) * loss_dev4
    else:
        loss_total = loss
        dev4_logs = {"oas_dev4_loss": 0.0, "oas_dev4_mae_raw": 0.0}

    return loss_total, {
        "loss": float(loss.item()),
        "acc": float(acc),
        "top3_acc": float(top3),
        "n_mask": int(valid.sum().item()),
        "oas_dev4_loss": dev4_logs["oas_dev4_loss"],
        "oas_dev4_mae_raw": dev4_logs["oas_dev4_mae_raw"],
    }



def thera_dev4_loss_from_batch(model: torch.nn.Module, batch: Dict[str, torch.Tensor], device: torch.device, args=None) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Thera-specific developability regression using a separate thera_dev4_head.

    This branch predicts:
      [FvNetCharge, FvCSP, FvChargeAsymmetry, HISum]

    It uses sequence-level pooled representation from model.thera_seq_encoder,
    and is deliberately weakly weighted during Thera calibration.
    """
    if args is None or getattr(args, "lambda_thera_dev4", 0.0) <= 0:
        # Return a valid zero tensor on the right device.
        seq_tokens = batch["seq_tokens"].to(device)
        return seq_tokens.float().sum() * 0.0, {"thera_dev4_loss": 0.0, "thera_dev4_mae_raw": 0.0}

    if not hasattr(model, "thera_dev4_head"):
        seq_tokens = batch["seq_tokens"].to(device)
        return seq_tokens.float().sum() * 0.0, {"thera_dev4_loss": 0.0, "thera_dev4_mae_raw": 0.0}

    if "dev4_targets" not in batch:
        seq_tokens = batch["seq_tokens"].to(device)
        return seq_tokens.float().sum() * 0.0, {"thera_dev4_loss": 0.0, "thera_dev4_mae_raw": 0.0}

    target_raw = batch["dev4_targets"].float().to(device)
    valid_target = torch.isfinite(target_raw).all(dim=-1)
    if valid_target.sum().item() == 0:
        seq_tokens = batch["seq_tokens"].to(device)
        return seq_tokens.float().sum() * 0.0, {"thera_dev4_loss": 0.0, "thera_dev4_mae_raw": 0.0}

    seq_tokens = batch["seq_tokens"].long().to(device)
    padding_mask = batch["padding_mask"].bool().to(device)

    x = model.aa_emb(seq_tokens)
    enc_out = model.thera_seq_encoder(x, padding_mask)

    pooled = None
    h_seq = None

    if isinstance(enc_out, (tuple, list)):
        for item in enc_out:
            if isinstance(item, torch.Tensor) and item.dim() == 2:
                pooled = item
            elif isinstance(item, torch.Tensor) and item.dim() == 3:
                h_seq = item
    elif isinstance(enc_out, torch.Tensor):
        if enc_out.dim() == 2:
            pooled = enc_out
        elif enc_out.dim() == 3:
            h_seq = enc_out

    if pooled is None:
        if h_seq is None:
            raise RuntimeError(
                "Thera-dev4 needs pooled [B,D] or residue hidden states [B,L,D] "
                f"from thera_seq_encoder, got {type(enc_out)}"
            )
        valid_res = (~padding_mask) & (seq_tokens != SEP_TOKEN_ID)
        denom = valid_res.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (h_seq * valid_res.float().unsqueeze(-1)).sum(dim=1) / denom

    pooled = pooled[valid_target]
    target_raw = target_raw[valid_target]
    sample_weight = batch.get(
        "sample_weight",
        torch.ones(valid_target.shape[0], device=device),
    ).float().to(device)[valid_target]

    pred_norm = model.thera_dev4_head(pooled)

    norm = getattr(args, "_thera_dev4_norm", None)
    if norm is None:
        # Fallback to graph-dev4 norm if user does not provide Thera-specific norm.
        norm = getattr(args, "_dev4_norm", None)

    if norm is not None:
        mean = norm["mean"].to(device)
        std = norm["std"].to(device)
        target_norm = (target_raw - mean) / std
        pred_raw = pred_norm * std + mean
    else:
        target_norm = target_raw
        pred_raw = pred_norm

    per_sample_loss = F.smooth_l1_loss(
        pred_norm, target_norm, beta=1.0, reduction="none"
    ).mean(dim=-1)
    weight_denom = sample_weight.sum().clamp(min=1e-8)
    loss = (per_sample_loss * sample_weight).sum() / weight_denom
    per_sample_mae = torch.abs(
        pred_raw.detach() - target_raw.detach()
    ).mean(dim=-1)
    mae_raw = (
        (per_sample_mae * sample_weight).sum() / weight_denom
    ).item()

    return loss, {
        "thera_dev4_loss": float(loss.item()),
        "thera_dev4_mae_raw": float(mae_raw),
    }


def masked_weighted_bce_and_acc(
    logit: torch.Tensor,
    target: torch.Tensor,
    label_mask: torch.Tensor,
    sample_weight: torch.Tensor,
) -> Tuple[torch.Tensor, float]:
    valid = label_mask > 0.5
    if not bool(valid.any()):
        return logit.sum() * 0.0, 0.0
    per_row = F.binary_cross_entropy_with_logits(
        logit[valid], target[valid], reduction="none"
    )
    weight = sample_weight[valid].clamp(min=0.0)
    denom = weight.sum().clamp(min=1e-8)
    loss = (per_row * weight).sum() / denom
    correct = (
        (torch.sigmoid(logit[valid]) > 0.5).float() == target[valid]
    ).float()
    acc = float(((correct * weight).sum() / denom).item())
    return loss, acc


def thera_loss(model: torch.nn.Module, batch: Dict[str, torch.Tensor], device: torch.device, args=None) -> Tuple[torch.Tensor, Dict[str, float]]:
    batch = move_to_device(batch, device)
    out = model(batch, mode="thera")
    sample_weight = batch.get(
        "sample_weight",
        torch.ones_like(batch["target_approved"]),
    ).float()
    loss_app, app_acc = masked_weighted_bce_and_acc(
        out["approved_logit"],
        batch["target_approved"],
        batch.get(
            "target_approved_mask",
            torch.ones_like(batch["target_approved"]),
        ),
        sample_weight,
    )
    loss_act, act_acc = masked_weighted_bce_and_acc(
        out["active_logit"],
        batch["target_active"],
        batch.get(
            "target_active_mask",
            torch.ones_like(batch["target_active"]),
        ),
        sample_weight,
    )
    loss_status = loss_app + loss_act
    loss_dev4, dev4_logs = thera_dev4_loss_from_batch(model, batch, device, args)
    total = loss_status + float(getattr(args, "lambda_thera_dev4", 0.0) if args is not None else 0.0) * loss_dev4
    return total, {
        "loss": float(total.item()),
        "status_loss": float(loss_status.item()),
        "app_acc": float(app_acc),
        "act_acc": float(act_acc),
        "thera_dev4_loss": dev4_logs["thera_dev4_loss"],
        "thera_dev4_mae_raw": dev4_logs["thera_dev4_mae_raw"],
    }


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------

@torch.no_grad()
def evaluate_graph(model: torch.nn.Module, dataset: Optional[Dataset], args: argparse.Namespace, oas_prior: Optional[torch.Tensor] = None) -> Dict[str, float]:
    if dataset is None:
        return {"loss": 0.0, "cdr_acc": 0.0, "ca_l1": 0.0, "bb_ca_l1": 0.0, "delta_mean": 0.0, "loss_dev4": 0.0, "dev4_mae_raw": 0.0}

    model.eval()
    vals = {"loss": [], "cdr_acc": [], "ca_l1": [], "bb_ca_l1": [], "delta_mean": [], "loss_dev4": [], "dev4_mae_raw": []}
    for sample in dataset:
        _, logs = graph_loss(
            model,
            sample,
            args,
            oas_prior=oas_prior,
            structure_noise_std=args.val_structure_noise_std,
        )
        for k in vals:
            vals[k].append(logs.get(k, 0.0))
    return {k: float(sum(v) / max(len(v), 1)) for k, v in vals.items()}


@torch.no_grad()
def evaluate_oas(model: torch.nn.Module, loader: Optional[DataLoader], device: torch.device, max_batches: int = 50, args=None) -> Dict[str, float]:
    if loader is None:
        return {"loss": 0.0, "acc": 0.0, "top3_acc": 0.0, "n_mask": 0.0, "oas_dev4_loss": 0.0, "oas_dev4_mae_raw": 0.0}

    model.eval()
    losses, accs, top3s, ns = [], [], [], []
    dev4_losses, dev4_maes = [], []
    for bi, batch in enumerate(loader):
        if bi >= max_batches:
            break
        _, logs = oas_cdr_loss(model, batch, device, args)
        losses.append(logs["loss"])
        accs.append(logs["acc"])
        top3s.append(logs["top3_acc"])
        ns.append(logs["n_mask"])
        dev4_losses.append(logs.get("oas_dev4_loss", 0.0))
        dev4_maes.append(logs.get("oas_dev4_mae_raw", 0.0))

    return {
        "loss": float(sum(losses) / max(len(losses), 1)),
        "acc": float(sum(accs) / max(len(accs), 1)),
        "top3_acc": float(sum(top3s) / max(len(top3s), 1)),
        "n_mask": float(sum(ns)),
        "oas_dev4_loss": float(sum(dev4_losses) / max(len(dev4_losses), 1)),
        "oas_dev4_mae_raw": float(sum(dev4_maes) / max(len(dev4_maes), 1)),
    }


@torch.no_grad()
def evaluate_thera(model: torch.nn.Module, loader: Optional[DataLoader], device: torch.device, args=None) -> Dict[str, float]:
    if loader is None:
        return {"loss": 0.0, "app_acc": 0.0, "act_acc": 0.0, "thera_dev4_loss": 0.0, "thera_dev4_mae_raw": 0.0}

    model.eval()
    losses, apps, acts = [], [], []
    dev4_losses, dev4_maes = [], []
    for batch in loader:
        _, logs = thera_loss(model, batch, device, args)
        losses.append(logs["loss"])
        apps.append(logs["app_acc"])
        acts.append(logs["act_acc"])
        dev4_losses.append(logs.get("thera_dev4_loss", 0.0))
        dev4_maes.append(logs.get("thera_dev4_mae_raw", 0.0))

    return {
        "loss": float(sum(losses) / max(len(losses), 1)),
        "app_acc": float(sum(apps) / max(len(apps), 1)),
        "act_acc": float(sum(acts) / max(len(acts), 1)),
        "thera_dev4_loss": float(sum(dev4_losses) / max(len(dev4_losses), 1)),
        "thera_dev4_mae_raw": float(sum(dev4_maes) / max(len(dev4_maes), 1)),
    }


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    p.add_argument("--train_mode", choices=["joint", "oas_pretrain"], default="joint")
    p.add_argument(
        "--stage_name",
        default=None,
        help="Human-readable stage label stored in metrics and checkpoints.",
    )
    p.add_argument("--dataset_root", default=None)
    p.add_argument(
        "--graph_dev4_csv",
        default=None,
        help=(
            "Optional split-preserving graph DEV4 sidecar keyed by sample_id. "
            "This avoids rewriting large ESM-containing PT files."
        ),
    )
    p.add_argument("--save_dir", required=True)
    p.add_argument("--thera_csv", default=None)
    p.add_argument("--thera_dev4_csv", default=None)
    p.add_argument("--thera_dev4_norm_json", default=None)
    p.add_argument("--oas_cdr_csv", default=None)
    p.add_argument("--oas_dev4_csv", default=None)
    p.add_argument("--oas_dev4_norm_json", default=None)
    p.add_argument("--oas_prior_json", default=None)
    p.add_argument(
        "--load_weights",
        default=None,
        help="Start a new stage from model weights only; epoch restarts at 1.",
    )
    p.add_argument(
        "--resume_exact",
        default=None,
        help="Resume the same interrupted run including optimizer and epoch.",
    )
    p.add_argument(
        "--resume",
        default=None,
        help="Deprecated alias for --resume_exact.",
    )
    p.add_argument(
        "--allow_partial_checkpoint",
        action="store_true",
        help=(
            "Allow missing/unexpected state-dict keys. Disabled by default so "
            "the staged workflow preserves the model architecture exactly."
        ),
    )

    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num_workers", type=int, default=0)

    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--pair_dim", type=int, default=64)
    p.add_argument("--global_dim", type=int, default=64)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--n_layers", type=int, default=6)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--recycle_steps", type=int, default=3)
    p.add_argument("--diffusion_steps", type=int, default=2)
    p.add_argument("--diffusion_max_step", type=float, default=2.0)
    p.add_argument("--edge_chunk_size", type=int, default=12000)

    p.add_argument("--structure_noise_std", type=float, default=0.03)
    p.add_argument(
        "--val_structure_noise_std",
        type=float,
        default=0.0,
        help="Fixed validation input-noise level; 0 gives comparable epochs.",
    )
    p.add_argument("--pair_dist_k", type=int, default=16)
    p.add_argument("--delta_guard_threshold", type=float, default=8.0)

    p.add_argument("--oas_weight", type=float, default=0.2)
    p.add_argument("--oas_steps_per_epoch", type=int, default=500)
    p.add_argument("--oas_val_batches", type=int, default=50)
    p.add_argument("--oas_batch_size", type=int, default=32)
    p.add_argument("--oas_mask_prob", type=float, default=0.30)
    p.add_argument(
        "--oas_train_full_mask_prob",
        type=float,
        default=0.25,
        help="Fraction of OAS training examples with all CDR positions masked.",
    )
    p.add_argument(
        "--oas_val_mask_mode",
        choices=["all_cdr", "fixed_prob"],
        default="all_cdr",
        help="Deterministic OAS validation masking policy.",
    )
    p.add_argument("--oas_max_rows", type=int, default=0)
    p.add_argument("--oas_max_len", type=int, default=280)

    p.add_argument("--thera_weight", type=float, default=0.05)
    p.add_argument("--thera_batch_size", type=int, default=16)
    p.add_argument(
        "--require_predefined_splits",
        action="store_true",
        help=(
            "Fail closed unless OAS and Thera CSVs contain a frozen split "
            "column. Use for leakage-controlled production training."
        ),
    )
    p.add_argument(
        "--thera_pair_reweight",
        action="store_true",
        help=(
            "Divide Thera sample_weight by exact VH/VL frequency within each "
            "split so repeatedly reused public arms do not dominate."
        ),
    )

    p.add_argument("--lambda_seq", type=float, default=1.0)
    p.add_argument("--lambda_ca", type=float, default=1.5)
    p.add_argument("--lambda_bb", type=float, default=1.0)
    p.add_argument("--lambda_ca_coarse", type=float, default=0.3)
    p.add_argument("--lambda_bb_coarse", type=float, default=0.3)
    p.add_argument("--lambda_pair_dist", type=float, default=0.2)
    p.add_argument("--lambda_anchor", type=float, default=0.5)
    p.add_argument("--lambda_delta_guard", type=float, default=0.05)
    p.add_argument("--lambda_bond", type=float, default=0.1)
    p.add_argument("--lambda_node_bb_cons", type=float, default=0.5)
    p.add_argument("--lambda_refine_cons", type=float, default=0.03)
    p.add_argument("--lambda_contact", type=float, default=0.05)
    p.add_argument("--lambda_paratope", type=float, default=0.05)
    p.add_argument("--lambda_oas_prior", type=float, default=0.05)
    p.add_argument("--dev4_norm_json", default=None)
    p.add_argument("--lambda_dev4", type=float, default=0.0)
    p.add_argument("--lambda_oas_dev4", type=float, default=0.0)
    p.add_argument("--lambda_thera_dev4", type=float, default=0.0)



    # Epoch-wise ablation / checkpoint selection support.
    # --save_every_epoch writes epoch_XXX.pt under --save_epoch_dir (or save_dir/epoch_checkpoints).
    # By default per-epoch checkpoints omit optimizer state to save disk; use
    # --save_epoch_optimizer if exact resume from every epoch is needed.
    p.add_argument("--save_every_epoch", action="store_true")
    p.add_argument("--save_epoch_dir", default=None)
    p.add_argument("--save_epoch_optimizer", action="store_true")
    p.add_argument("--metrics_csv", default=None)
    p.add_argument("--save_best_epoch_score", action="store_true")

    return p.parse_args()




# -----------------------------------------------------------------------------
# Epoch-wise metrics / checkpoint selection helpers
# -----------------------------------------------------------------------------

def flatten_logs(prefix: str, logs: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in (logs or {}).items():
        try:
            if isinstance(v, torch.Tensor):
                v = v.detach().float().mean().item()
            out[f"{prefix}_{k}"] = float(v)
        except Exception:
            continue
    return out


def safe_div(x: float, n: int) -> float:
    return float(x) / float(max(int(n), 1))


def compute_epoch_score_proxy(val_g: Dict[str, float], val_o: Dict[str, float], val_t: Dict[str, float]) -> float:
    """Unnormalized online proxy score for quick checkpointing.

    The publication/ablation selection should be done after training with
    select_best_epoch_from_metrics.py, which min-max normalizes metrics across
    all epochs. This online score is only a convenient extra checkpoint.
    """
    bb_proxy = float(val_g.get("bb_ca_l1", val_g.get("ca_l1", 0.0)))
    cdr_acc = float(val_g.get("cdr_acc", 0.0))
    thera_penalty = float(val_t.get("thera_dev4_mae_raw", val_t.get("thera_dev4_loss", 0.0)))
    oas_acc = float(val_o.get("acc", 0.0))
    dev4_mae = float(val_g.get("dev4_mae_raw", 0.0))
    return (
        -0.25 * bb_proxy
        +0.35 * cdr_acc
        -0.10 * thera_penalty
        +0.10 * oas_acc
        -0.10 * dev4_mae
    )


def init_metrics_csv(path: Optional[str]) -> None:
    if path is None:
        return
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    if not os.path.exists(path):
        pd.DataFrame().to_csv(path, index=False)


def validate_metrics_state(
    path: Optional[str],
    resume_exact: Optional[str],
    start_epoch: int,
) -> None:
    """Prevent accidental metric mixing across fresh and resumed stages."""
    if path is None or not os.path.exists(path) or os.path.getsize(path) <= 1:
        if resume_exact and start_epoch > 0:
            raise ValueError(
                "Cannot resume exactly because metrics.csv is empty; the "
                "earlier validation history is required for best-epoch "
                "selection."
            )
        return

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        df = pd.DataFrame()

    if df.empty:
        if resume_exact and start_epoch > 0:
            raise ValueError(
                "Cannot resume exactly because metrics.csv has no rows."
            )
        return

    if "epoch" not in df.columns:
        raise ValueError(f"Existing metrics file has no epoch column: {path}")

    epochs = pd.to_numeric(df["epoch"], errors="coerce")
    if epochs.isna().any():
        raise ValueError(f"Existing metrics file contains invalid epochs: {path}")
    if epochs.duplicated().any():
        duplicates = sorted(
            set(int(x) for x in epochs[epochs.duplicated(False)])
        )
        raise ValueError(
            f"Existing metrics file contains duplicate epochs "
            f"{duplicates}: {path}"
        )

    if not resume_exact:
        raise FileExistsError(
            f"Fresh stage refuses to append to non-empty metrics file: {path}. "
            "Use a new save_dir, or resume the same stage with --resume_exact "
            "and its last.pt."
        )

    epoch_set = {int(x) for x in epochs.tolist()}
    if start_epoch not in epoch_set:
        raise ValueError(
            f"Resume checkpoint epoch={start_epoch}, but metrics history does "
            f"not contain that epoch: {path}"
        )

    # The metric row is written just before last.pt. If interruption occurred
    # between those writes, remove rows newer than the checkpoint.
    keep = epochs <= int(start_epoch)
    if not bool(keep.all()):
        df.loc[keep].to_csv(path, index=False)
        print(
            f"[INFO] Truncated metrics rows after resume epoch "
            f"{start_epoch}: {path}",
            flush=True,
        )


def validate_graph_dev4_supervision(
    dataset: Optional[Dataset],
    split: str,
) -> None:
    """Require four finite graph-dev4 targets when that loss is enabled."""
    if dataset is None:
        raise ValueError(
            f"Graph-dev4 supervision requested but split={split} is absent"
        )
    missing = 0
    invalid = 0
    for sample in dataset:
        target = sample.get("dev4_targets")
        if target is None:
            missing += 1
            continue
        target = torch.as_tensor(target).float().view(-1)
        if target.numel() != 4 or not bool(torch.isfinite(target).all()):
            invalid += 1
    if missing or invalid:
        raise ValueError(
            "Graph-dev4 loss is enabled without complete supervision: "
            f"split={split}, n={len(dataset)}, missing={missing}, "
            f"invalid={invalid}. Set --lambda_dev4 0 or inject four finite "
            "dev4_targets per graph."
        )


def validate_oas_dev4_supervision(
    dataset: OASCDRMaskedDataset,
    split: str,
) -> None:
    missing = 0
    invalid = 0
    for row in dataset.rows:
        target = row[-1]
        if target is None:
            missing += 1
            continue
        value = torch.as_tensor(target).float().view(-1)
        if value.numel() != 4 or not bool(torch.isfinite(value).all()):
            invalid += 1
    if missing or invalid:
        raise ValueError(
            "OAS-dev4 loss is enabled without complete supervision: "
            f"split={split}, n={len(dataset)}, missing={missing}, "
            f"invalid={invalid}"
        )


def validate_thera_dev4_supervision(
    dataset: TheraCsvDataset,
    split: str,
) -> None:
    missing = 0
    invalid = 0
    for target in dataset.dev4_targets:
        if target is None:
            missing += 1
            continue
        value = torch.as_tensor(target).float().view(-1)
        if value.numel() != 4 or not bool(torch.isfinite(value).all()):
            invalid += 1
    if missing or invalid:
        raise ValueError(
            "Thera-dev4 loss is enabled without complete supervision: "
            f"split={split}, n={len(dataset)}, missing={missing}, "
            f"invalid={invalid}"
        )


def append_metrics_row(path: Optional[str], row: Dict[str, Any]) -> None:
    if path is None:
        return
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    df_new = pd.DataFrame([row])
    if os.path.exists(path) and os.path.getsize(path) > 1:
        try:
            df_old = pd.read_csv(path)
            df = pd.concat([df_old, df_new], ignore_index=True, sort=False)
        except Exception:
            df = df_new
    else:
        df = df_new
    df.to_csv(path, index=False)


def make_epoch_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    epoch: int,
    val_g: Dict[str, float],
    val_o: Dict[str, float],
    val_t: Dict[str, float],
    include_optimizer: bool = True,
) -> Dict[str, Any]:
    ckpt = {
        "epoch": epoch,
        "stage_name": args.stage_name,
        "config": vars(args),
        "model_state_dict": model.state_dict(),
        "val_graph": val_g,
        "val_oas": val_o,
        "val_thera": val_t,
    }
    if include_optimizer:
        ckpt["optimizer_state_dict"] = optimizer.state_dict()
    return ckpt


def main() -> None:
    args = parse_args()
    if args.stage_name is None:
        args.stage_name = args.train_mode
    resume_exact = args.resume_exact or args.resume
    if args.load_weights and resume_exact:
        raise ValueError(
            "--load_weights and --resume_exact/--resume are mutually exclusive"
        )
    if args.lambda_oas_dev4 > 0 and not args.oas_dev4_csv:
        raise ValueError("--lambda_oas_dev4 > 0 requires --oas_dev4_csv")
    if args.lambda_oas_dev4 > 0 and not args.oas_dev4_norm_json:
        raise ValueError("--lambda_oas_dev4 > 0 requires --oas_dev4_norm_json")
    if args.lambda_dev4 > 0 and not args.dev4_norm_json:
        raise ValueError("--lambda_dev4 > 0 requires --dev4_norm_json")
    if args.lambda_thera_dev4 > 0 and not args.thera_dev4_csv:
        raise ValueError("--lambda_thera_dev4 > 0 requires --thera_dev4_csv")
    if args.lambda_thera_dev4 > 0 and not args.thera_dev4_norm_json:
        raise ValueError("--lambda_thera_dev4 > 0 requires --thera_dev4_norm_json")
    ensure_dir(args.save_dir)
    if args.metrics_csv is None:
        args.metrics_csv = os.path.join(args.save_dir, "metrics.csv")
    init_metrics_csv(args.metrics_csv)
    if args.save_epoch_dir is None:
        args.save_epoch_dir = os.path.join(args.save_dir, "epoch_checkpoints")
    if args.save_every_epoch:
        ensure_dir(args.save_epoch_dir)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    args._device = device
    args._dev4_norm = load_dev4_norm(args.dev4_norm_json, device)
    if args._dev4_norm is not None:
        print('[INFO] Loaded dev4 normalization:', args._dev4_norm['names'])
    args._oas_dev4_norm = load_dev4_norm(args.oas_dev4_norm_json, device)
    if args._oas_dev4_norm is not None:
        print('[INFO] Loaded OAS dev4 normalization:', args._oas_dev4_norm['names'])
    args._thera_dev4_norm = load_dev4_norm(args.thera_dev4_norm_json, device)
    if args._thera_dev4_norm is not None:
        print('[INFO] Loaded Thera dev4 normalization:', args._thera_dev4_norm['names'])
    if args.lambda_dev4 > 0 and args.lambda_oas_dev4 > 0:
        if args._dev4_norm is None or args._oas_dev4_norm is None:
            raise ValueError(
                "Graph/OAS shared DEV4 head requires both normalizations"
            )
        same_mean = torch.allclose(
            args._dev4_norm["mean"],
            args._oas_dev4_norm["mean"],
            atol=1e-8,
            rtol=1e-8,
        )
        same_std = torch.allclose(
            args._dev4_norm["std"],
            args._oas_dev4_norm["std"],
            atol=1e-8,
            rtol=1e-8,
        )
        if not (same_mean and same_std):
            raise ValueError(
                "Graph and OAS use the same dev4_head, so they must use one "
                "identical raw-to-normalized target scale. Pass the graph "
                "train-only norm to both --dev4_norm_json and "
                "--oas_dev4_norm_json."
            )

    model = make_model(args, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    load_weights_only(
        model,
        args.load_weights,
        device=device,
        args=args,
        strict=not args.allow_partial_checkpoint,
    )
    start_epoch = load_resume(
        model,
        optimizer,
        resume_exact,
        device=device,
        args=args,
        strict=not args.allow_partial_checkpoint,
    )
    if args.load_weights:
        start_epoch = 0
    validate_metrics_state(args.metrics_csv, resume_exact, start_epoch)

    oas_prior = build_oas_prior(args.oas_prior_json, device)

    train_graph = val_graph = None
    if args.train_mode == "joint":
        if not args.dataset_root:
            raise ValueError("--dataset_root is required for joint training")
        train_graph = PtFolderDataset(
            os.path.join(args.dataset_root, "train"),
            split="train",
            graph_dev4_csv=args.graph_dev4_csv,
        )
        val_graph = PtFolderDataset(
            os.path.join(args.dataset_root, "val"),
            split="val",
            graph_dev4_csv=args.graph_dev4_csv,
        )
        print(f"[INFO] Graph dataset: train={len(train_graph)} val={len(val_graph)}")
        if args.lambda_dev4 > 0:
            validate_graph_dev4_supervision(train_graph, "train")
            validate_graph_dev4_supervision(val_graph, "val")

    train_oas_loader = val_oas_loader = None
    if args.oas_cdr_csv:
        train_oas = OASCDRMaskedDataset(
            args.oas_cdr_csv,
            split="train",
            max_rows=args.oas_max_rows,
            max_len=args.oas_max_len,
            mask_prob=args.oas_mask_prob,
            mask_token_id=MASK_TOKEN_ID,
            seed=args.seed,
            dev4_csv=args.oas_dev4_csv,
            require_predefined_split=args.require_predefined_splits,
            full_mask_probability=args.oas_train_full_mask_prob,
            deterministic_mask=False,
            mask_all_cdr=False,
        )
        val_oas = OASCDRMaskedDataset(
            args.oas_cdr_csv,
            split="val",
            max_rows=args.oas_max_rows,
            max_len=args.oas_max_len,
            mask_prob=args.oas_mask_prob,
            mask_token_id=MASK_TOKEN_ID,
            seed=args.seed,
            dev4_csv=args.oas_dev4_csv,
            require_predefined_split=args.require_predefined_splits,
            full_mask_probability=0.0,
            deterministic_mask=True,
            mask_all_cdr=args.oas_val_mask_mode == "all_cdr",
        )

        train_oas_loader = DataLoader(
            train_oas,
            batch_size=args.oas_batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=oas_cdr_collate,
            drop_last=False,
        )
        val_oas_loader = DataLoader(
            val_oas,
            batch_size=args.oas_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=oas_cdr_collate,
            drop_last=False,
        )
        print(f"[INFO] OAS-CDR dataset: train={len(train_oas)} val={len(val_oas)}")
        if args.lambda_oas_dev4 > 0:
            validate_oas_dev4_supervision(train_oas, "train")
            validate_oas_dev4_supervision(val_oas, "val")

    train_thera_loader = val_thera_loader = None
    if args.train_mode == "joint" and args.thera_csv:
        train_thera = TheraCsvDataset(
            args.thera_csv,
            split="train",
            seed=args.seed,
            dev4_csv=args.thera_dev4_csv,
            require_predefined_split=args.require_predefined_splits,
            pair_reweight=args.thera_pair_reweight,
        )
        val_thera = TheraCsvDataset(
            args.thera_csv,
            split="val",
            seed=args.seed,
            dev4_csv=args.thera_dev4_csv,
            require_predefined_split=args.require_predefined_splits,
            pair_reweight=args.thera_pair_reweight,
        )
        train_thera_loader = DataLoader(train_thera, batch_size=args.thera_batch_size, shuffle=True, collate_fn=thera_collate)
        val_thera_loader = DataLoader(val_thera, batch_size=args.thera_batch_size, shuffle=False, collate_fn=thera_collate)
        print(f"[INFO] Thera dataset: train={len(train_thera)} val={len(val_thera)}")
        if args.lambda_thera_dev4 > 0:
            validate_thera_dev4_supervision(train_thera, "train")
            validate_thera_dev4_supervision(val_thera, "val")

    ckpt_paths = {
        "last": os.path.join(args.save_dir, "last.pt"),
        "best": os.path.join(args.save_dir, "best.pt"),
        "best_val_ca_l1": os.path.join(args.save_dir, "best_val_ca_l1.pt"),
        "best_structure_score": os.path.join(args.save_dir, "best_structure_score.pt"),
        "best_val_cdr_acc": os.path.join(args.save_dir, "best_val_cdr_acc.pt"),
        "best_oas_cdr_acc": os.path.join(args.save_dir, "best_oas_cdr_acc.pt"),
        "best_thera_dev4": os.path.join(args.save_dir, "best_thera_dev4.pt"),
        "best_epoch_score": os.path.join(args.save_dir, "best_epoch_score.pt"),
    }
    best = {
        "composite": float("inf"),
        "ca_l1": float("inf"),
        "structure": float("inf"),
        "cdr_acc": -1.0,
        "oas_acc": -1.0,
        "thera_dev4": float("inf"),
        "epoch_score": -float("inf"),
    }

    for epoch in range(start_epoch + 1, start_epoch + args.epochs + 1):
        t0 = time.time()
        model.train()

        g_logs = {"loss": 0.0, "cdr_acc": 0.0, "ca_l1": 0.0, "bb_ca_l1": 0.0, "delta_mean": 0.0, "loss_dev4": 0.0, "dev4_mae_raw": 0.0}
        n_g = 0

        if args.train_mode == "joint":
            graph_order = list(range(len(train_graph)))
            random.Random(args.seed + int(epoch)).shuffle(graph_order)
            for graph_index in graph_order:
                sample = train_graph[graph_index]
                optimizer.zero_grad()
                loss, logs = graph_loss(model, sample, args, oas_prior=oas_prior)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                for k in g_logs:
                    g_logs[k] += logs.get(k, 0.0)
                n_g += 1

        o_logs = {"loss": 0.0, "acc": 0.0, "top3_acc": 0.0, "n_mask": 0.0, "oas_dev4_loss": 0.0, "oas_dev4_mae_raw": 0.0}
        n_o = 0

        if train_oas_loader is not None and args.oas_weight > 0:
            for bi, batch in enumerate(train_oas_loader):
                if bi >= args.oas_steps_per_epoch:
                    break

                optimizer.zero_grad()
                loss, logs = oas_cdr_loss(model, batch, device, args)
                (args.oas_weight * loss).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                o_logs["loss"] += logs["loss"]
                o_logs["acc"] += logs["acc"]
                o_logs["top3_acc"] += logs["top3_acc"]
                o_logs["n_mask"] += logs["n_mask"]
                o_logs["oas_dev4_loss"] += logs.get("oas_dev4_loss", 0.0)
                o_logs["oas_dev4_mae_raw"] += logs.get("oas_dev4_mae_raw", 0.0)
                n_o += 1

        t_logs = {"loss": 0.0, "app_acc": 0.0, "act_acc": 0.0, "thera_dev4_loss": 0.0, "thera_dev4_mae_raw": 0.0}
        n_t = 0

        if train_thera_loader is not None and args.thera_weight > 0:
            for batch in train_thera_loader:
                optimizer.zero_grad()
                loss, logs = thera_loss(model, batch, device, args)
                (args.thera_weight * loss).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                for k in t_logs:
                    t_logs[k] += logs.get(k, 0.0)
                n_t += 1

        val_g = evaluate_graph(model, val_graph, args, oas_prior=oas_prior)
        val_o = evaluate_oas(model, val_oas_loader, device, max_batches=args.oas_val_batches, args=args)
        val_t = evaluate_thera(model, val_thera_loader, device, args)

        print(
            f"[Epoch {epoch:03d}] "
            f"train_graph_loss={g_logs['loss']/max(n_g,1):.4f} "
            f"train_cdr_acc={g_logs['cdr_acc']/max(n_g,1):.4f} "
            f"train_ca_l1={g_logs['ca_l1']/max(n_g,1):.4f} "
            f"train_bb_ca_l1={g_logs['bb_ca_l1']/max(n_g,1):.4f} "
            f"train_delta={g_logs['delta_mean']/max(n_g,1):.4f} "
            f"train_dev4_loss={g_logs['loss_dev4']/max(n_g,1):.4f} "
            f"train_dev4_mae={g_logs['dev4_mae_raw']/max(n_g,1):.4f} | "
            f"train_oas_loss={o_logs['loss']/max(n_o,1):.4f} "
            f"train_oas_cdr_acc={o_logs['acc']/max(n_o,1):.4f} "
            f"train_oas_top3={o_logs['top3_acc']/max(n_o,1):.4f} "
            f"train_oas_dev4_loss={o_logs['oas_dev4_loss']/max(n_o,1):.4f} "
            f"train_oas_dev4_mae={o_logs['oas_dev4_mae_raw']/max(n_o,1):.4f} | "
            f"train_thera_loss={t_logs['loss']/max(n_t,1):.4f} "
            f"train_app_acc={t_logs['app_acc']/max(n_t,1):.4f} "
            f"train_act_acc={t_logs['act_acc']/max(n_t,1):.4f} "
            f"train_thera_dev4_loss={t_logs['thera_dev4_loss']/max(n_t,1):.4f} "
            f"train_thera_dev4_mae={t_logs['thera_dev4_mae_raw']/max(n_t,1):.4f} | "
            f"val_graph_loss={val_g['loss']:.4f} "
            f"val_cdr_acc={val_g['cdr_acc']:.4f} "
            f"val_ca_l1={val_g['ca_l1']:.4f} "
            f"val_bb_ca_l1={val_g['bb_ca_l1']:.4f} "
            f"val_delta={val_g['delta_mean']:.4f} "
            f"val_dev4_loss={val_g['loss_dev4']:.4f} "
            f"val_dev4_mae={val_g['dev4_mae_raw']:.4f} | "
            f"val_oas_loss={val_o['loss']:.4f} "
            f"val_oas_cdr_acc={val_o['acc']:.4f} "
            f"val_oas_top3={val_o['top3_acc']:.4f} "
            f"val_oas_dev4_loss={val_o.get('oas_dev4_loss', 0.0):.4f} "
            f"val_oas_dev4_mae={val_o.get('oas_dev4_mae_raw', 0.0):.4f} | "
            f"val_thera_loss={val_t['loss']:.4f} "
            f"val_app_acc={val_t['app_acc']:.4f} "
            f"val_act_acc={val_t['act_acc']:.4f} "
            f"val_thera_dev4_loss={val_t.get('thera_dev4_loss', 0.0):.4f} "
            f"val_thera_dev4_mae={val_t.get('thera_dev4_mae_raw', 0.0):.4f} | "
            f"time={time.time() - t0:.1f}s",
            flush=True,
        )

        train_g_avg = {k: safe_div(v, n_g) for k, v in g_logs.items()}
        train_o_avg = {k: safe_div(v, n_o) for k, v in o_logs.items()}
        train_t_avg = {k: safe_div(v, n_t) for k, v in t_logs.items()}

        composite = val_g["loss"] - 0.05 * val_g["cdr_acc"] - 0.03 * val_o["acc"] - 0.02 * val_t["app_acc"]
        structure_score = val_g["ca_l1"] + 0.25 * val_g["bb_ca_l1"] + 0.05 * val_g["delta_mean"]
        epoch_score_proxy = compute_epoch_score_proxy(val_g, val_o, val_t)

        metrics_row = {
            "epoch": int(epoch),
            "stage": args.stage_name,
            "elapsed_sec": float(time.time() - t0),
            "mode": args.train_mode,
            "composite_old": float(composite),
            "structure_score": float(structure_score),
            "epoch_score_proxy": float(epoch_score_proxy),
            "lr": float(optimizer.param_groups[0].get("lr", args.lr)),
            "n_train_graph_steps": int(n_g),
            "n_train_oas_steps": int(n_o),
            "n_train_thera_steps": int(n_t),
        }
        metrics_row.update(flatten_logs("train_graph", train_g_avg))
        metrics_row.update(flatten_logs("train_oas", train_o_avg))
        metrics_row.update(flatten_logs("train_thera", train_t_avg))
        metrics_row.update(flatten_logs("val_graph", val_g))
        metrics_row.update(flatten_logs("val_oas", val_o))
        metrics_row.update(flatten_logs("val_thera", val_t))
        # Common aliases for downstream epoch-selection scripts.
        metrics_row["val_cdr_acc"] = float(val_g.get("cdr_acc", 0.0))
        metrics_row["val_ca_l1"] = float(val_g.get("ca_l1", 0.0))
        metrics_row["val_bb_ca_l1"] = float(val_g.get("bb_ca_l1", 0.0))
        metrics_row["val_delta"] = float(val_g.get("delta_mean", 0.0))
        metrics_row["val_dev4_mae"] = float(val_g.get("dev4_mae_raw", 0.0))
        metrics_row["val_oas_cdr_acc"] = float(val_o.get("acc", 0.0))
        metrics_row["val_oas_top3"] = float(val_o.get("top3_acc", 0.0))
        metrics_row["val_oas_loss"] = float(val_o.get("loss", 0.0))
        metrics_row["val_oas_dev4_mae"] = float(val_o.get("oas_dev4_mae_raw", 0.0))
        metrics_row["val_thera_dev4_mae"] = float(val_t.get("thera_dev4_mae_raw", 0.0))
        metrics_row["train_cdr_acc"] = float(train_g_avg.get("cdr_acc", 0.0))
        append_metrics_row(args.metrics_csv, metrics_row)

        ckpt = make_epoch_checkpoint(
            model=model,
            optimizer=optimizer,
            args=args,
            epoch=epoch,
            val_g=val_g,
            val_o=val_o,
            val_t=val_t,
            include_optimizer=True,
        )
        torch.save(ckpt, ckpt_paths["last"])

        if args.save_every_epoch:
            ep_path = os.path.join(args.save_epoch_dir, f"epoch_{epoch:03d}.pt")
            ep_ckpt = make_epoch_checkpoint(
                model=model,
                optimizer=optimizer,
                args=args,
                epoch=epoch,
                val_g=val_g,
                val_o=val_o,
                val_t=val_t,
                include_optimizer=bool(args.save_epoch_optimizer),
            )
            torch.save(ep_ckpt, ep_path)
            print(f"[INFO] Saved epoch checkpoint: {ep_path}", flush=True)

        checks = [
            ("best", "composite", composite, lambda x, y: x < y, ckpt_paths["best"]),
            ("best_val_ca_l1", "ca_l1", val_g["ca_l1"], lambda x, y: x < y, ckpt_paths["best_val_ca_l1"]),
            ("best_structure_score", "structure", structure_score, lambda x, y: x < y, ckpt_paths["best_structure_score"]),
            ("best_val_cdr_acc", "cdr_acc", val_g["cdr_acc"], lambda x, y: x > y, ckpt_paths["best_val_cdr_acc"]),
            ("best_oas_cdr_acc", "oas_acc", val_o["acc"], lambda x, y: x > y, ckpt_paths["best_oas_cdr_acc"]),
            ("best_epoch_score", "epoch_score", epoch_score_proxy, lambda x, y: x > y, ckpt_paths["best_epoch_score"]),
        ]
        if args.lambda_thera_dev4 > 0:
            checks.append(
                (
                    "best_thera_dev4",
                    "thera_dev4",
                    val_t.get("thera_dev4_mae_raw", float("inf")),
                    lambda x, y: x < y,
                    ckpt_paths["best_thera_dev4"],
                )
            )

        for label, key, value, better, path in checks:
            if better(value, best[key]):
                best[key] = value
                torch.save(ckpt, path)
                print(f"[INFO] New {label} saved at epoch {epoch}: {value:.4f}", flush=True)

    print("[INFO] Training complete.")
    print(json.dumps(best, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
