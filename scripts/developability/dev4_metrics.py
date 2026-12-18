#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Canonical sequence-derived DEV4 definitions used by XAbGen-D v3.5.

The target order is fixed:
  FvNetCharge, FvCSP, FvChargeAsymmetry, HISum

These are deterministic proxy descriptors, not experimental developability
measurements.  Keep this module identical for graph, OAS, Thera, and reranking
so that the same sequence always receives the same raw target.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_SET = set(AA_ORDER)
DEV4_NAMES = [
    "FvNetCharge",
    "FvCSP",
    "FvChargeAsymmetry",
    "HISum",
]
CDR_KEYS = [
    "cdr_h1",
    "cdr_h2",
    "cdr_h3",
    "cdr_l1",
    "cdr_l2",
    "cdr_l3",
]
DEV4_DEFINITION_VERSION = "xabgen_sequence_dev4_v2"

PKA = {
    "n_term": 8.0,
    "c_term": 3.1,
    "D": 3.9,
    "E": 4.2,
    "C": 8.3,
    "Y": 10.1,
    "H": 6.0,
    "K": 10.5,
    "R": 12.5,
}

KD_SCALE = {
    "I": 4.5,
    "V": 4.2,
    "L": 3.8,
    "F": 2.8,
    "C": 2.5,
    "M": 1.9,
    "A": 1.8,
    "G": -0.4,
    "T": -0.7,
    "S": -0.8,
    "W": -0.9,
    "Y": -1.3,
    "P": -1.6,
    "H": -3.2,
    "E": -3.5,
    "Q": -3.5,
    "D": -3.5,
    "N": -3.5,
    "K": -3.9,
    "R": -4.5,
}

REGION_TO_CDR = {
    "HCDR1": "cdr_h1",
    "HCDR2": "cdr_h2",
    "HCDR3": "cdr_h3",
    "LCDR1": "cdr_l1",
    "LCDR2": "cdr_l2",
    "LCDR3": "cdr_l3",
}


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    return str(value).strip().lower() in {"", "nan", "none", "null"}


def clean_seq(value: Any, allow_x: bool = True) -> str:
    if is_missing(value):
        return ""
    allowed = AA_SET | ({"X"} if allow_x else set())
    text = re.sub(r"[^A-Za-z]", "", str(value).upper())
    return "".join(residue for residue in text if residue in allowed)


def canonical_split(value: Any) -> str:
    text = str(value).strip().lower()
    aliases = {
        "training": "train",
        "validation": "val",
        "valid": "val",
        "dev": "val",
        "testing": "test",
    }
    return aliases.get(text, text)


def graph_pt_filename_mode(filename_stem: str, sample_id: str) -> str | None:
    """Validate a graph PT filename against its payload ``sample_id``.

    Stage-02 keeps a readable sanitized filename whenever it is unique. A
    case-folding or sanitization collision receives the deterministic suffix
    ``__sid_<sha256(sample_id)[:16]>``. The PT payload remains the canonical
    sample identity in both cases.

    Returns ``"readable"`` or ``"sid_hash"`` for an accepted mapping and
    ``None`` for a filename that cannot have been allocated from ``sample_id``.
    """
    sample_id = str(sample_id).strip()
    filename_stem = str(filename_stem).strip()
    if not sample_id or not filename_stem:
        return None

    safe_stem = re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        sample_id,
    ).strip("._")
    if not safe_stem:
        return None
    safe_stem = safe_stem[:220]

    if filename_stem == safe_stem:
        return "readable"

    digest = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:16]
    hashed_stem = f"{safe_stem[:195]}__sid_{digest}"
    if filename_stem == hashed_stem:
        return "sid_hash"
    return None


def normalize_region(value: Any) -> str:
    text = re.sub(r"[^A-Za-z0-9]", "", str(value).upper())
    aliases = {
        "CDRH1": "HCDR1",
        "CDR1H": "HCDR1",
        "CDRH2": "HCDR2",
        "CDR2H": "HCDR2",
        "CDRH3": "HCDR3",
        "CDR3H": "HCDR3",
        "CDRL1": "LCDR1",
        "CDR1L": "LCDR1",
        "CDRL2": "LCDR2",
        "CDR2L": "LCDR2",
        "CDRL3": "LCDR3",
        "CDR3L": "LCDR3",
    }
    return aliases.get(text, text)


def parse_region_labels(value: Any) -> list[str]:
    if is_missing(value):
        return []
    obj = value
    if not isinstance(obj, (list, tuple)):
        text = str(value).strip()
        try:
            obj = json.loads(text)
        except Exception:
            try:
                obj = ast.literal_eval(text)
            except Exception:
                obj = [part.strip() for part in text.split(",")]
    if not isinstance(obj, (list, tuple)):
        return []
    return [normalize_region(item) for item in obj]


def net_charge(seq: str, ph: float = 7.4, include_termini: bool = True) -> float:
    seq = clean_seq(seq)
    if not seq:
        return 0.0
    charge = 0.0
    if include_termini:
        charge += 1.0 / (1.0 + 10.0 ** (ph - PKA["n_term"]))
        charge -= 1.0 / (1.0 + 10.0 ** (PKA["c_term"] - ph))
    for residue in seq:
        if residue in {"K", "R", "H"}:
            charge += 1.0 / (1.0 + 10.0 ** (ph - PKA[residue]))
        elif residue in {"D", "E", "C", "Y"}:
            charge -= 1.0 / (1.0 + 10.0 ** (PKA[residue] - ph))
    return float(charge)


def compute_dev4(
    heavy_seq: str,
    light_seq: str,
    cdrs: Mapping[str, str],
    ph: float = 7.4,
) -> dict[str, float]:
    heavy = clean_seq(heavy_seq)
    light = clean_seq(light_seq)
    if not heavy:
        raise ValueError("heavy sequence is empty")
    cleaned_cdrs = {key: clean_seq(cdrs.get(key, "")) for key in CDR_KEYS}
    if sum(len(value) for value in cleaned_cdrs.values()) == 0:
        raise ValueError("all six CDR sequences are empty")

    qh = net_charge(heavy, ph=ph)
    ql = net_charge(light, ph=ph)
    asymmetry = abs(qh - ql)
    denominator = abs(qh) + abs(ql) + 1e-6
    csp = 1.0 - asymmetry / denominator
    cdr_all = "".join(cleaned_cdrs[key] for key in CDR_KEYS)
    hisum = sum(max(KD_SCALE.get(residue, 0.0), 0.0) for residue in cdr_all)
    values = {
        "FvNetCharge": float(qh + ql),
        "FvCSP": float(csp),
        "FvChargeAsymmetry": float(asymmetry),
        "HISum": float(hisum),
    }
    if not np.isfinite([values[name] for name in DEV4_NAMES]).all():
        raise ValueError(f"non-finite DEV4 values: {values}")
    return values


def cdrs_from_sequence_and_labels(
    sequence: str,
    labels: Sequence[Any],
    chain_prefix: str,
) -> dict[str, str]:
    seq = clean_seq(sequence)
    normalized = [normalize_region(value) for value in labels]
    if len(seq) != len(normalized):
        return {
            f"cdr_{chain_prefix.lower()}1": "",
            f"cdr_{chain_prefix.lower()}2": "",
            f"cdr_{chain_prefix.lower()}3": "",
        }
    buckets = {
        f"cdr_{chain_prefix.lower()}1": [],
        f"cdr_{chain_prefix.lower()}2": [],
        f"cdr_{chain_prefix.lower()}3": [],
    }
    for residue, region in zip(seq, normalized):
        key = REGION_TO_CDR.get(region)
        if key in buckets:
            buckets[key].append(residue)
    return {key: "".join(value) for key, value in buckets.items()}


def cdrs_from_direct_or_labels(
    row: Mapping[str, Any],
    heavy_seq: str,
    light_seq: str,
    heavy_label_col: str | None,
    light_label_col: str | None,
) -> tuple[dict[str, str], str]:
    cdrs = {key: clean_seq(row.get(key, "")) for key in CDR_KEYS}
    if all(cdrs[key] for key in CDR_KEYS):
        return cdrs, "direct"

    if heavy_label_col:
        from_labels = cdrs_from_sequence_and_labels(
            heavy_seq,
            parse_region_labels(row.get(heavy_label_col)),
            "H",
        )
        for key, value in from_labels.items():
            if not cdrs[key]:
                cdrs[key] = value
    if light_label_col:
        from_labels = cdrs_from_sequence_and_labels(
            light_seq,
            parse_region_labels(row.get(light_label_col)),
            "L",
        )
        for key, value in from_labels.items():
            if not cdrs[key]:
                cdrs[key] = value
    source = "region_labels" if any(cdrs.values()) else "missing"
    return cdrs, source


def tensor_list(value: Any) -> list[Any]:
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    return list(value)


def extract_sequences_from_pt(sample: Mapping[str, Any]) -> dict[str, Any]:
    aa_raw = sample.get("node_aa_str")
    if aa_raw is None:
        labels = sample.get("node_label_aa")
        if labels is None:
            raise KeyError("sample lacks node_aa_str and node_label_aa")
        label_values = tensor_list(labels)
        if any(int(value) < 0 or int(value) > 20 for value in label_values):
            raise ValueError("node_label_aa is incompatible with A=0..Y=19,X=20")
        aa = [
            AA_ORDER[int(value)] if int(value) < len(AA_ORDER) else "X"
            for value in label_values
        ]
        aa_source = "node_label_aa_aa0"
    else:
        aa = [clean_seq(value)[:1] or "X" for value in list(aa_raw)]
        aa_source = "node_aa_str"

    region_raw = sample.get("node_region_str")
    if region_raw is None:
        raise KeyError("sample lacks node_region_str")
    regions = [normalize_region(value) for value in list(region_raw)]
    if len(aa) != len(regions):
        raise ValueError(
            f"node AA/region length mismatch: {len(aa)} != {len(regions)}"
        )

    role_raw = sample.get("chain_role_ids")
    roles = tensor_list(role_raw) if role_raw is not None else None
    if roles is not None and len(roles) != len(aa):
        raise ValueError(
            f"node AA/chain-role length mismatch: {len(aa)} != {len(roles)}"
        )

    heavy: list[str] = []
    light: list[str] = []
    cdr_buckets = {key: [] for key in CDR_KEYS}
    role_region_mismatch = 0
    for index, (residue, region) in enumerate(zip(aa, regions)):
        if roles is not None:
            role = int(roles[index])
            if role == 0:
                heavy.append(residue)
                if region.startswith("L"):
                    role_region_mismatch += 1
            elif role == 1:
                light.append(residue)
                if region.startswith("H"):
                    role_region_mismatch += 1
        else:
            if region.startswith("H"):
                heavy.append(residue)
            elif region.startswith("L"):
                light.append(residue)

        cdr_key = REGION_TO_CDR.get(region)
        if cdr_key is not None:
            cdr_buckets[cdr_key].append(residue)

    if role_region_mismatch:
        raise ValueError(
            f"chain_role_ids and node_region_str disagree at "
            f"{role_region_mismatch} antibody residues"
        )

    cdrs = {key: "".join(value) for key, value in cdr_buckets.items()}
    return {
        "heavy_seq": "".join(heavy),
        "light_seq": "".join(light),
        **cdrs,
        "aa_source": aa_source,
        "n_nodes": len(aa),
        "cdr_total_len": sum(len(value) for value in cdrs.values()),
        "is_heavy_only": len(light) == 0,
    }


def sequence_pair_hash(heavy_seq: str, light_seq: str) -> str:
    payload = f"{clean_seq(heavy_seq)}|{clean_seq(light_seq)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def dev4_fingerprint(
    heavy_seq: str,
    light_seq: str,
    cdrs: Mapping[str, str],
    values: Mapping[str, float],
) -> str:
    payload = {
        "definition": DEV4_DEFINITION_VERSION,
        "heavy_seq": clean_seq(heavy_seq),
        "light_seq": clean_seq(light_seq),
        "cdrs": {key: clean_seq(cdrs.get(key, "")) for key in CDR_KEYS},
        "dev4": {name: float(values[name]) for name in DEV4_NAMES},
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def train_only_normalization(
    rows: Iterable[Mapping[str, Any]],
    split_key: str = "split",
) -> dict[str, Any]:
    train_rows = [
        row for row in rows if canonical_split(row.get(split_key, "")) == "train"
    ]
    if not train_rows:
        raise ValueError("cannot fit DEV4 normalization: train split is empty")
    normalization: dict[str, dict[str, float]] = {}
    for name in DEV4_NAMES:
        values = np.asarray([float(row[name]) for row in train_rows], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"train split contains non-finite {name}")
        mean = float(values.mean())
        std = float(values.std(ddof=1)) if len(values) > 1 else 1.0
        if not math.isfinite(std) or std <= 1e-8:
            std = 1.0
        normalization[name] = {"mean": mean, "std": std}
    return {
        "schema_version": "xabgen_dev4_normalization_v2",
        "definition_version": DEV4_DEFINITION_VERSION,
        "dev4_names": DEV4_NAMES,
        "fit_split": "train",
        "n_fit": len(train_rows),
        "ddof": 1,
        "normalization": normalization,
    }
