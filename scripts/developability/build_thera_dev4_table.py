#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build split-preserving Thera-SAbDab DEV4 targets with IMGT CDR extraction."""

from __future__ import annotations

import argparse
import json
import re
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


IMGT_CDR_RANGES = {
    "1": (27, 38),
    "2": (56, 65),
    "3": (105, 117),
}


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


def load_anarci():
    try:
        from anarci import anarci
    except Exception as exc:
        raise RuntimeError(
            "ANARCI is required when the Thera CSV lacks complete direct CDR "
            "or region-label columns."
        ) from exc
    return anarci


def unwrap_numbering(value: Any):
    if value is None:
        return None
    if isinstance(value, list) and value:
        first = value[0]
        if isinstance(first, tuple) and len(first) >= 1:
            if isinstance(first[0], list):
                return first[0]
            if len(first) == 2:
                return value
        if isinstance(first, list):
            return unwrap_numbering(first)
    if isinstance(value, tuple) and value:
        return unwrap_numbering(value[0])
    return None


def number_sequence(seq: str, identifier: str, scheme: str):
    anarci = load_anarci()
    try:
        result = anarci([(identifier, seq)], scheme=scheme, output=False)
    except TypeError:
        result = anarci([(identifier, seq)], scheme=scheme)
    numbering = result[0]
    if not numbering or numbering[0] is None:
        raise ValueError(f"ANARCI returned no numbering for {identifier}")
    unwrapped = unwrap_numbering(numbering[0])
    if unwrapped is None:
        raise ValueError(f"cannot unwrap ANARCI output for {identifier}")
    return unwrapped


def extract_numbered_cdrs(numbered: Any, prefix: str) -> dict[str, str]:
    buckets = {
        f"cdr_{prefix}1": [],
        f"cdr_{prefix}2": [],
        f"cdr_{prefix}3": [],
    }
    for item in numbered:
        try:
            position_tuple, residue = item
            position = int(position_tuple[0])
        except Exception:
            continue
        residue = clean_seq(residue)[:1]
        if not residue:
            continue
        for cdr_index, (start, end) in IMGT_CDR_RANGES.items():
            if start <= position <= end:
                buckets[f"cdr_{prefix}{cdr_index}"].append(residue)
                break
    return {key: "".join(value) for key, value in buckets.items()}


def parse_counts(text: str) -> dict[str, int]:
    result = {}
    for item in text.split(","):
        key, value = item.split("=", 1)
        result[canonical_split(key)] = int(value)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--thera_csv", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument(
        "--expected_counts",
        default="train=966,val=121,test=122",
    )
    parser.add_argument("--scheme", default="imgt")
    parser.add_argument("--ph", type=float, default=7.4)
    args = parser.parse_args()

    expected = parse_counts(args.expected_counts)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.thera_csv, low_memory=False)

    sample_col = pick_col(
        frame.columns,
        [
            "sample_id",
            "therapeutic",
            "antibody_name",
            "name",
            "entry",
            "id",
        ],
    )
    split_col = pick_col(frame.columns, ["split"])
    heavy_col = pick_col(
        frame.columns,
        ["heavy_seq", "heavy_sequence", "vh_seq", "vh_sequence", "h_seq"],
    )
    light_col = pick_col(
        frame.columns,
        ["light_seq", "light_sequence", "vl_seq", "vl_sequence", "l_seq"],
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
        ["pair_cluster_id", "component_id", "strict_component_id"],
    )
    if None in {split_col, heavy_col, light_col}:
        raise ValueError(
            "Thera CSV must contain split, heavy_seq, and light_seq; "
            f"resolved split={split_col}, heavy={heavy_col}, light={light_col}"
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
    for index, source_row in frame.iterrows():
        row_id = f"thera_dev4_{index:06d}"
        sample_id = (
            str(source_row.get(sample_col, row_id)).strip()
            if sample_col is not None
            else row_id
        )
        if not sample_id or sample_id.lower() in {"nan", "none"}:
            sample_id = row_id
        try:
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
            cdrs, source = cdrs_from_direct_or_labels(
                canonical_row,
                heavy,
                light,
                heavy_label_col,
                light_label_col,
            )
            missing = [key for key in CDR_KEYS if not cdrs[key]]
            if missing:
                h_numbered = number_sequence(
                    heavy,
                    f"{row_id}_H",
                    args.scheme,
                )
                l_numbered = number_sequence(
                    light,
                    f"{row_id}_L",
                    args.scheme,
                )
                numbered = {
                    **extract_numbered_cdrs(h_numbered, "h"),
                    **extract_numbered_cdrs(l_numbered, "l"),
                }
                for key in CDR_KEYS:
                    if not cdrs[key]:
                        cdrs[key] = numbered[key]
                source = "anarci_imgt"
            missing = [key for key in CDR_KEYS if not cdrs[key]]
            if missing:
                raise ValueError(f"missing CDR sequences after ANARCI: {missing}")

            values = compute_dev4(heavy, light, cdrs, ph=args.ph)
            row = {
                "dev4_row_id": row_id,
                "source_row_index": int(index),
                "sample_id": sample_id,
                "split": split,
                "heavy_seq": heavy,
                "light_seq": light,
                **cdrs,
                "cdr_total_len": sum(len(cdrs[key]) for key in CDR_KEYS),
                "cdr_extraction_source": source,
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
                    "source_row_index": int(index),
                    "dev4_row_id": row_id,
                    "sample_id": sample_id,
                    "error": repr(exc),
                }
            )

    output = pd.DataFrame(rows)
    failure_frame = pd.DataFrame(
        failures,
        columns=["source_row_index", "dev4_row_id", "sample_id", "error"],
    )
    table_path = args.out_dir / "thera_dev4.csv"
    failure_path = args.out_dir / "thera_dev4_failures.csv"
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
        problems.append(f"{len(failures)} Thera DEV4 rows failed")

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
            "source": "thera",
            "source_thera_csv": str(args.thera_csv.resolve()),
            "source_label_csv": str(table_path.resolve()),
        }
    )
    norm_path = args.out_dir / "thera_dev4_train_norm.json"
    norm_path.write_text(
        json.dumps(norm, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    train = output.loc[output["split"].eq("train")].copy()
    reference = {
        "schema_version": "xabgen_thera_dev4_reference_v2",
        "definition_version": DEV4_DEFINITION_VERSION,
        "source_csv": str(table_path.resolve()),
        "fit_split": "train",
        "n_rows": int(len(train)),
        "dev4_names": DEV4_NAMES,
        "stats": {},
        "quantiles": {},
    }
    for name in DEV4_NAMES:
        values = train[name].astype(float)
        std = float(values.std(ddof=1))
        if std <= 1e-8:
            std = 1.0
        reference["stats"][name] = {
            "mean": float(values.mean()),
            "std": std,
            "median": float(values.median()),
            "min": float(values.min()),
            "max": float(values.max()),
        }
        reference["quantiles"][name] = {
            f"q{int(q * 100):02d}": float(values.quantile(q))
            for q in (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
        }
    reference_path = args.out_dir / "thera_dev4_train_reference.json"
    reference_path.write_text(
        json.dumps(reference, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    summary = {
        "schema_version": "xabgen_thera_dev4_table_v2",
        "definition_version": DEV4_DEFINITION_VERSION,
        "thera_csv": str(args.thera_csv.resolve()),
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
            output["cdr_extraction_source"].value_counts().to_dict()
            if not output.empty
            else {}
        ),
        "duplicate_sample_id_rows": int(
            output["sample_id"].duplicated(keep=False).sum()
        ) if not output.empty else 0,
        "cross_split_overlaps": overlaps,
        "normalization_fit_split": "train",
        "reference_fit_split": "train",
        "problems": problems,
        "audit_passed": not problems,
    }
    summary_path = args.out_dir / "thera_dev4_summary.json"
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
