#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute DEV4 targets for the frozen 80k/10k/10k paired OAS split."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from dev4_metrics import (
    CDR_KEYS,
    DEV4_DEFINITION_VERSION,
    DEV4_NAMES,
    canonical_split,
    cdrs_from_direct_or_labels,
    clean_seq,
    compute_dev4,
    dev4_fingerprint,
    sequence_pair_hash,
    train_only_normalization,
)


def normalized_column(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def pick_col(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    columns = list(columns)
    mapping = {normalized_column(column): column for column in columns}
    for candidate in candidates:
        found = mapping.get(normalized_column(candidate))
        if found is not None:
            return found
    return None


def parse_counts(text: str) -> dict[str, int]:
    result = {}
    for item in text.split(","):
        key, value = item.split("=", 1)
        result[canonical_split(key)] = int(value)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oas_csv", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument(
        "--expected_counts",
        default="train=80000,val=10000,test=10000",
    )
    parser.add_argument("--ph", type=float, default=7.4)
    args = parser.parse_args()

    expected = parse_counts(args.expected_counts)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.oas_csv, low_memory=False)

    sample_col = pick_col(frame.columns, ["sample_id", "entry", "id"])
    split_col = pick_col(frame.columns, ["split"])
    heavy_col = pick_col(
        frame.columns,
        ["heavy_seq", "heavy_seq_aa", "vh_seq", "h_seq"],
    )
    light_col = pick_col(
        frame.columns,
        ["light_seq", "light_seq_aa", "vl_seq", "l_seq"],
    )
    heavy_label_col = pick_col(
        frame.columns,
        ["heavy_region_labels", "h_region_labels"],
    )
    light_label_col = pick_col(
        frame.columns,
        ["light_region_labels", "l_region_labels"],
    )
    component_col = pick_col(
        frame.columns,
        ["strict_component_id", "component_id", "pair_cluster_id"],
    )
    if None in {sample_col, split_col, heavy_col, light_col}:
        raise ValueError(
            "OAS CSV must contain sample_id, split, heavy_seq, and light_seq; "
            f"resolved sample={sample_col}, split={split_col}, heavy={heavy_col}, "
            f"light={light_col}"
        )

    direct_cols = {
        "cdr_h1": pick_col(frame.columns, ["cdr_h1", "hcdr1", "h_cdr1"]),
        "cdr_h2": pick_col(frame.columns, ["cdr_h2", "hcdr2", "h_cdr2"]),
        "cdr_h3": pick_col(frame.columns, ["cdr_h3", "hcdr3", "h_cdr3"]),
        "cdr_l1": pick_col(frame.columns, ["cdr_l1", "lcdr1", "l_cdr1"]),
        "cdr_l2": pick_col(frame.columns, ["cdr_l2", "lcdr2", "l_cdr2"]),
        "cdr_l3": pick_col(frame.columns, ["cdr_l3", "lcdr3", "l_cdr3"]),
    }

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    sample_ids: set[str] = set()
    for index, source_row in frame.iterrows():
        try:
            sample_id = str(source_row[sample_col]).strip()
            if not sample_id or sample_id.lower() in {"nan", "none"}:
                raise ValueError("missing sample_id")
            if sample_id in sample_ids:
                raise ValueError(f"duplicate sample_id={sample_id}")
            sample_ids.add(sample_id)

            split = canonical_split(source_row[split_col])
            if split not in {"train", "val", "test"}:
                raise ValueError(f"unsupported split={split!r}")
            heavy = clean_seq(source_row[heavy_col])
            light = clean_seq(source_row[light_col])
            if not heavy or not light:
                raise ValueError("empty VH or VL")

            canonical_row = {
                key: (
                    source_row[column]
                    if column is not None
                    else ""
                )
                for key, column in direct_cols.items()
            }
            if heavy_label_col is not None:
                canonical_row[heavy_label_col] = source_row[heavy_label_col]
            if light_label_col is not None:
                canonical_row[light_label_col] = source_row[light_label_col]
            cdrs, cdr_source = cdrs_from_direct_or_labels(
                canonical_row,
                heavy,
                light,
                heavy_label_col,
                light_label_col,
            )
            missing_cdr = [key for key in CDR_KEYS if not cdrs[key]]
            if missing_cdr:
                raise ValueError(f"missing CDR sequences: {missing_cdr}")
            values = compute_dev4(heavy, light, cdrs, ph=args.ph)
            row = {
                "sample_id": sample_id,
                "split": split,
                "heavy_seq": heavy,
                "light_seq": light,
                **cdrs,
                "cdr_total_len": sum(len(cdrs[key]) for key in CDR_KEYS),
                "cdr_extraction_source": cdr_source,
                "exact_fv_hash": sequence_pair_hash(heavy, light),
                **values,
            }
            if component_col is not None:
                row["component_id"] = str(source_row[component_col])
            row["dev4_fingerprint"] = dev4_fingerprint(
                heavy,
                light,
                cdrs,
                values,
            )
            rows.append(row)
        except Exception as exc:
            failures.append(
                {
                    "row_index": int(index),
                    "sample_id": str(source_row.get(sample_col, "")),
                    "error": repr(exc),
                }
            )

    output = pd.DataFrame(rows)
    failure_frame = pd.DataFrame(
        failures,
        columns=["row_index", "sample_id", "error"],
    )
    table_path = args.out_dir / "oas_dev4.csv"
    failure_path = args.out_dir / "oas_dev4_failures.csv"
    output.to_csv(table_path, index=False)
    failure_frame.to_csv(failure_path, index=False)

    observed = {
        split: int((output["split"] == split).sum())
        for split in ("train", "val", "test")
    }
    problems: list[str] = []
    if observed != expected:
        problems.append(
            f"split counts differ: observed={observed} expected={expected}"
        )
    if failures:
        problems.append(f"{len(failures)} OAS DEV4 rows failed")

    overlaps: dict[str, int] = {}
    for key in ["exact_fv_hash"] + (
        ["component_id"] if "component_id" in output.columns else []
    ):
        sets = {
            split: set(output.loc[output["split"].eq(split), key])
            for split in ("train", "val", "test")
        }
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            name = f"{key}_{left}_{right}"
            overlaps[name] = len(sets[left] & sets[right])
            if overlaps[name]:
                problems.append(f"cross-split overlap {name}={overlaps[name]}")

    norm = train_only_normalization(rows) if not problems else {
        "schema_version": "xabgen_dev4_normalization_v2",
        "definition_version": DEV4_DEFINITION_VERSION,
        "dev4_names": DEV4_NAMES,
        "fit_split": "train",
        "n_fit": 0,
        "normalization": {},
    }
    norm.update(
        {
            "source": "oas",
            "source_oas_csv": str(args.oas_csv.resolve()),
            "source_label_csv": str(table_path.resolve()),
        }
    )
    norm_path = args.out_dir / "oas_dev4_train_norm.json"
    norm_path.write_text(
        json.dumps(norm, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    summary = {
        "schema_version": "xabgen_oas_dev4_table_v2",
        "definition_version": DEV4_DEFINITION_VERSION,
        "oas_csv": str(args.oas_csv.resolve()),
        "columns_used": {
            "sample_id": sample_col,
            "split": split_col,
            "heavy_seq": heavy_col,
            "light_seq": light_col,
            "heavy_region_labels": heavy_label_col,
            "light_region_labels": light_label_col,
            "component": component_col,
            **direct_cols,
        },
        "dev4_names": DEV4_NAMES,
        "n_rows": len(output),
        "n_failures": len(failures),
        "split_counts": observed,
        "expected_counts": expected,
        "cdr_extraction_counts": (
            dict(Counter(output["cdr_extraction_source"]))
            if not output.empty
            else {}
        ),
        "cross_split_overlaps": overlaps,
        "normalization_fit_split": "train",
        "problems": problems,
        "audit_passed": not problems,
    }
    summary_path = args.out_dir / "oas_dev4_summary.json"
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
