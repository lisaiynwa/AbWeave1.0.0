#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build leakage-safe graph DEV4 labels from frozen train/val/test PT files.

Labels are computed independently for every sample.  Only the train split is
used to fit normalization statistics.  The output CSV is intended to be joined
by exact ``sample_id`` and split at dataset-load time, avoiding a second copy of
large ESM-containing PT files.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from dev4_metrics import (
    CDR_KEYS,
    DEV4_DEFINITION_VERSION,
    DEV4_NAMES,
    canonical_split,
    compute_dev4,
    dev4_fingerprint,
    extract_sequences_from_pt,
    sequence_pair_hash,
    train_only_normalization,
)


def torch_load(path: Path) -> dict[str, Any]:
    try:
        value = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    if not isinstance(value, dict):
        raise TypeError(f"PT sample is not dict-like: {path}")
    return value


def parse_counts(text: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for item in text.split(","):
        key, value = item.split("=", 1)
        result[canonical_split(key)] = int(value)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph_root", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument(
        "--expected_counts",
        default="train=3467,val=399,test=1001",
    )
    parser.add_argument("--ph", type=float, default=7.4)
    parser.add_argument(
        "--allow_heavy_only",
        action="store_true",
        help=(
            "Allow VHH/heavy-only samples. Their charge-asymmetry/CSP values "
            "retain the historical operational definition with an empty VL."
        ),
    )
    args = parser.parse_args()

    expected = parse_counts(args.expected_counts)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    seen_ids: dict[str, str] = {}
    split_counts: Counter[str] = Counter()

    for split in ("train", "val", "test"):
        split_dir = args.graph_root / split
        files = sorted(split_dir.glob("*.pt"))
        split_counts[split] = len(files)
        for path in files:
            try:
                sample = torch_load(path)
                sample_id = str(sample.get("sample_id", path.stem)).strip()
                if not sample_id or sample_id.lower() in {"nan", "none"}:
                    raise ValueError("missing sample_id")
                if sample_id in seen_ids:
                    raise ValueError(
                        f"duplicate sample_id also present in {seen_ids[sample_id]}"
                    )
                seen_ids[sample_id] = split

                sample_split = canonical_split(sample.get("split", split))
                if sample_split != split:
                    raise ValueError(
                        f"sample split={sample_split!r} does not match directory "
                        f"split={split!r}"
                    )

                seqs = extract_sequences_from_pt(sample)
                if seqs["is_heavy_only"] and not args.allow_heavy_only:
                    raise ValueError(
                        "heavy-only sample encountered; rerun with "
                        "--allow_heavy_only only if this historical proxy "
                        "definition is intended"
                    )
                if not seqs["cdr_h3"]:
                    raise ValueError("HCDR3 extraction is empty")
                cdrs = {key: seqs[key] for key in CDR_KEYS}
                values = compute_dev4(
                    seqs["heavy_seq"],
                    seqs["light_seq"],
                    cdrs,
                    ph=args.ph,
                )

                meta = sample.get("meta")
                meta = meta if isinstance(meta, dict) else {}
                row = {
                    "sample_id": sample_id,
                    "split": split,
                    "pdb_id": str(meta.get("pdb_id", "")),
                    "source_database": str(
                        meta.get(
                            "source_database",
                            meta.get("source_database_raw", "unknown"),
                        )
                    ),
                    "heavy_seq": seqs["heavy_seq"],
                    "light_seq": seqs["light_seq"],
                    **cdrs,
                    "cdr_total_len": seqs["cdr_total_len"],
                    "is_heavy_only": int(seqs["is_heavy_only"]),
                    "aa_source": seqs["aa_source"],
                    "exact_fv_hash": sequence_pair_hash(
                        seqs["heavy_seq"],
                        seqs["light_seq"],
                    ),
                    **values,
                }
                row["dev4_fingerprint"] = dev4_fingerprint(
                    seqs["heavy_seq"],
                    seqs["light_seq"],
                    cdrs,
                    values,
                )
                rows.append(row)
            except Exception as exc:
                failures.append(
                    {
                        "split": split,
                        "pt_path": str(path),
                        "sample_id": path.stem,
                        "error": repr(exc),
                    }
                )

    problems: list[str] = []
    if dict(split_counts) != expected:
        problems.append(
            f"split counts differ: observed={dict(split_counts)} expected={expected}"
        )
    if failures:
        problems.append(f"{len(failures)} graph DEV4 rows failed")
    if len(rows) != sum(expected.values()):
        problems.append(
            f"valid row count differs: {len(rows)} != {sum(expected.values())}"
        )

    frame = pd.DataFrame(rows)
    failure_frame = pd.DataFrame(
        failures,
        columns=["split", "pt_path", "sample_id", "error"],
    )
    table_path = args.out_dir / "graph_dev4.csv"
    failure_path = args.out_dir / "graph_dev4_failures.csv"
    frame.to_csv(table_path, index=False)
    failure_frame.to_csv(failure_path, index=False)

    if not problems:
        norm = train_only_normalization(rows)
    else:
        norm = {
            "schema_version": "xabgen_dev4_normalization_v2",
            "definition_version": DEV4_DEFINITION_VERSION,
            "dev4_names": DEV4_NAMES,
            "fit_split": "train",
            "n_fit": 0,
            "normalization": {},
        }
    norm.update(
        {
            "source": "graph",
            "source_graph_root": str(args.graph_root.resolve()),
            "source_label_csv": str(table_path.resolve()),
        }
    )
    norm_path = args.out_dir / "graph_dev4_train_norm.json"
    norm_path.write_text(
        json.dumps(norm, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    overlap = {}
    if not frame.empty:
        sets = {
            split: set(frame.loc[frame["split"].eq(split), "exact_fv_hash"])
            for split in ("train", "val", "test")
        }
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap[f"{left}_{right}"] = len(sets[left] & sets[right])
            if overlap[f"{left}_{right}"]:
                problems.append(
                    f"exact Fv overlap across {left}/{right}: "
                    f"{overlap[f'{left}_{right}']}"
                )

    summary = {
        "schema_version": "xabgen_graph_dev4_table_v2",
        "definition_version": DEV4_DEFINITION_VERSION,
        "graph_root": str(args.graph_root.resolve()),
        "dev4_names": DEV4_NAMES,
        "split_counts": dict(split_counts),
        "expected_counts": expected,
        "n_rows": len(rows),
        "n_failures": len(failures),
        "heavy_only_counts": (
            frame.groupby("split")["is_heavy_only"].sum().astype(int).to_dict()
            if not frame.empty
            else {}
        ),
        "exact_fv_cross_split_overlap": overlap,
        "normalization_fit_split": "train",
        "problems": problems,
        "audit_passed": not problems,
    }
    summary_path = args.out_dir / "graph_dev4_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if problems:
        raise SystemExit(2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
