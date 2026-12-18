#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fail-closed audit for Graph/OAS/Thera DEV4 supervision."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch

from dev4_metrics import (
    CDR_KEYS,
    DEV4_DEFINITION_VERSION,
    DEV4_NAMES,
    canonical_split,
    clean_seq,
    compute_dev4,
    dev4_fingerprint,
    extract_sequences_from_pt,
    graph_pt_filename_mode,
    sequence_pair_hash,
)


EXPECTED = {
    "graph": {"train": 3467, "val": 399, "test": 1001},
    "oas": {"train": 80000, "val": 10000, "test": 10000},
    "thera": {"train": 966, "val": 121, "test": 122},
}


def parse_counts(text: str) -> dict[str, int]:
    result = {}
    for item in text.split(","):
        key, value = item.split("=", 1)
        result[canonical_split(key)] = int(value)
    return result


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


def normalized_column(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def pick_col(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    mapping = {normalized_column(column): column for column in columns}
    for candidate in candidates:
        found = mapping.get(normalized_column(candidate))
        if found is not None:
            return found
    return None


def split_counts(frame: pd.DataFrame) -> dict[str, int]:
    values = frame["split"].map(canonical_split)
    return {
        split: int(values.eq(split).sum())
        for split in ("train", "val", "test")
    }


def audit_dev4_table(
    path: Path,
    source_name: str,
    problems: list[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = pd.read_csv(path, low_memory=False)
    required = {
        "split",
        "heavy_seq",
        "light_seq",
        *CDR_KEYS,
        *DEV4_NAMES,
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        problems.append(f"{source_name} DEV4 table missing columns: {missing}")
        return frame, {}
    frame["split"] = frame["split"].map(canonical_split)
    observed = split_counts(frame)
    if observed != EXPECTED[source_name]:
        problems.append(
            f"{source_name} DEV4 split counts differ: "
            f"{observed} != {EXPECTED[source_name]}"
        )
    numeric = frame[DEV4_NAMES].apply(pd.to_numeric, errors="coerce")
    nonfinite = int((~np.isfinite(numeric.to_numpy(dtype=float))).any(axis=1).sum())
    if nonfinite:
        problems.append(
            f"{source_name} DEV4 table has {nonfinite} non-finite rows"
        )

    max_errors = {name: 0.0 for name in DEV4_NAMES}
    fingerprint_errors = 0
    for _, row in frame.iterrows():
        cdrs = {key: clean_seq(row[key]) for key in CDR_KEYS}
        try:
            recomputed = compute_dev4(
                row["heavy_seq"],
                row["light_seq"],
                cdrs,
            )
        except Exception as exc:
            problems.append(
                f"{source_name} DEV4 recomputation failed: {exc!r}"
            )
            break
        for name in DEV4_NAMES:
            error = abs(float(row[name]) - recomputed[name])
            max_errors[name] = max(max_errors[name], error)
        if "dev4_fingerprint" in frame.columns:
            observed_fingerprint = str(row["dev4_fingerprint"])
            expected_fingerprint = dev4_fingerprint(
                row["heavy_seq"],
                row["light_seq"],
                cdrs,
                recomputed,
            )
            if observed_fingerprint != expected_fingerprint:
                fingerprint_errors += 1
    for name, error in max_errors.items():
        if error > 1e-5:
            problems.append(
                f"{source_name} DEV4 recomputation max error for "
                f"{name} is {error}"
            )
    if fingerprint_errors:
        problems.append(
            f"{source_name} DEV4 has {fingerprint_errors} fingerprint mismatches"
        )

    overlaps: dict[str, int] = {}
    pair_hash = (
        frame["exact_fv_hash"].astype(str)
        if "exact_fv_hash" in frame.columns
        else frame.apply(
            lambda row: sequence_pair_hash(
                row["heavy_seq"],
                row["light_seq"],
            ),
            axis=1,
        )
    )
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        left_set = set(pair_hash[frame["split"].eq(left)])
        right_set = set(pair_hash[frame["split"].eq(right)])
        count = len(left_set & right_set)
        overlaps[f"exact_fv_{left}_{right}"] = count
        if count:
            problems.append(
                f"{source_name} exact Fv overlap across {left}/{right}: {count}"
            )
    if "component_id" in frame.columns:
        components = frame["component_id"].astype(str)
        for left, right in (
            ("train", "val"),
            ("train", "test"),
            ("val", "test"),
        ):
            left_set = set(components[frame["split"].eq(left)])
            right_set = set(components[frame["split"].eq(right)])
            count = len(left_set & right_set)
            overlaps[f"component_{left}_{right}"] = count
            if count:
                problems.append(
                    f"{source_name} component overlap across "
                    f"{left}/{right}: {count}"
                )
    return frame, {
        "path": str(path.resolve()),
        "n_rows": len(frame),
        "split_counts": observed,
        "nonfinite_rows": nonfinite,
        "max_recompute_error": max_errors,
        "fingerprint_errors": fingerprint_errors,
        "cross_split_overlaps": overlaps,
    }


def audit_norm(
    table: pd.DataFrame,
    norm_path: Path,
    source_name: str,
    problems: list[str],
) -> dict[str, Any]:
    obj = json.loads(norm_path.read_text(encoding="utf-8"))
    if obj.get("fit_split") != "train":
        problems.append(
            f"{source_name} normalization fit_split is not train"
        )
    if obj.get("dev4_names") != DEV4_NAMES:
        problems.append(
            f"{source_name} normalization DEV4 order differs: "
            f"{obj.get('dev4_names')}"
        )
    train = table.loc[table["split"].map(canonical_split).eq("train")]
    if int(obj.get("n_fit", -1)) != len(train):
        problems.append(
            f"{source_name} normalization n_fit differs: "
            f"{obj.get('n_fit')} != {len(train)}"
        )
    errors = {}
    normalization = obj.get("normalization", {})
    for name in DEV4_NAMES:
        values = pd.to_numeric(train[name], errors="coerce").to_numpy(dtype=float)
        mean = float(values.mean())
        std = float(values.std(ddof=1)) if len(values) > 1 else 1.0
        if not math.isfinite(std) or std <= 1e-8:
            std = 1.0
        stored = normalization.get(name, {})
        mean_error = abs(float(stored.get("mean", float("nan"))) - mean)
        std_error = abs(float(stored.get("std", float("nan"))) - std)
        errors[name] = {
            "mean_abs_error": mean_error,
            "std_abs_error": std_error,
        }
        if not math.isfinite(mean_error) or mean_error > 1e-8:
            problems.append(
                f"{source_name} train-only norm mean mismatch for {name}"
            )
        if not math.isfinite(std_error) or std_error > 1e-8:
            problems.append(
                f"{source_name} train-only norm std mismatch for {name}"
            )
    return {
        "path": str(norm_path.resolve()),
        "fit_split": obj.get("fit_split"),
        "n_fit": obj.get("n_fit"),
        "errors": errors,
    }


def audit_graph_source(
    graph_root: Path,
    graph_table: pd.DataFrame,
    problems: list[str],
) -> dict[str, Any]:
    lookup = {
        str(row["sample_id"]): row
        for _, row in graph_table.iterrows()
    }
    if len(lookup) != len(graph_table):
        problems.append("graph DEV4 table contains duplicate sample_id values")
    observed_counts: Counter[str] = Counter()
    filename_mapping_counts: Counter[str] = Counter()
    max_errors = {name: 0.0 for name in DEV4_NAMES}
    seen: set[str] = set()
    for split in ("train", "val", "test"):
        for path in sorted((graph_root / split).glob("*.pt")):
            observed_counts[split] += 1
            sample = torch_load(path)
            sample_id = str(sample.get("sample_id", path.stem)).strip()
            filename_mode = graph_pt_filename_mode(path.stem, sample_id)
            if filename_mode is None:
                problems.append(
                    "graph filename is not a valid readable or collision-safe "
                    f"mapping for sample_id: {path.stem}/{sample_id}"
                )
            else:
                filename_mapping_counts[filename_mode] += 1
            if sample_id in seen:
                problems.append(f"duplicate graph sample_id={sample_id}")
            seen.add(sample_id)
            row = lookup.get(sample_id)
            if row is None:
                problems.append(
                    f"graph DEV4 table lacks sample_id={sample_id}"
                )
                continue
            if canonical_split(row["split"]) != split:
                problems.append(
                    f"graph DEV4 split mismatch for {sample_id}"
                )
            seqs = extract_sequences_from_pt(sample)
            cdrs = {key: seqs[key] for key in CDR_KEYS}
            values = compute_dev4(
                seqs["heavy_seq"],
                seqs["light_seq"],
                cdrs,
            )
            for name in DEV4_NAMES:
                error = abs(float(row[name]) - values[name])
                max_errors[name] = max(max_errors[name], error)
    if seen != set(lookup):
        extras = sorted(set(lookup) - seen)
        problems.append(
            f"graph DEV4 table has {len(extras)} labels without PT files"
        )
    observed = dict(observed_counts)
    if observed != EXPECTED["graph"]:
        problems.append(
            f"graph PT counts differ: {observed} != {EXPECTED['graph']}"
        )
    for name, error in max_errors.items():
        if error > 1e-5:
            problems.append(
                f"graph PT/sidecar max error for {name} is {error}"
            )
    return {
        "root": str(graph_root.resolve()),
        "split_counts": observed,
        "n_unique_sample_ids": len(seen),
        "filename_mapping_counts": dict(filename_mapping_counts),
        "max_sidecar_error": max_errors,
    }


def audit_oas_source(
    oas_csv: Path,
    table: pd.DataFrame,
    problems: list[str],
) -> dict[str, Any]:
    source = pd.read_csv(oas_csv, low_memory=False)
    sample_col = pick_col(source.columns, ["sample_id", "entry", "id"])
    split_col = pick_col(source.columns, ["split"])
    heavy_col = pick_col(
        source.columns,
        ["heavy_seq", "heavy_seq_aa", "vh_seq", "h_seq"],
    )
    light_col = pick_col(
        source.columns,
        ["light_seq", "light_seq_aa", "vl_seq", "l_seq"],
    )
    if None in {sample_col, split_col, heavy_col, light_col}:
        problems.append("cannot resolve required OAS source columns")
        return {}
    source_ids = source[sample_col].astype(str)
    table_ids = table["sample_id"].astype(str)
    if source_ids.duplicated().any():
        problems.append("OAS source sample_id is not unique")
    if table_ids.duplicated().any():
        problems.append("OAS DEV4 sample_id is not unique")
    source_lookup = {
        str(row[sample_col]): (
            canonical_split(row[split_col]),
            clean_seq(row[heavy_col]),
            clean_seq(row[light_col]),
        )
        for _, row in source.iterrows()
    }
    mismatches = 0
    for _, row in table.iterrows():
        source_value = source_lookup.get(str(row["sample_id"]))
        expected = (
            canonical_split(row["split"]),
            clean_seq(row["heavy_seq"]),
            clean_seq(row["light_seq"]),
        )
        if source_value != expected:
            mismatches += 1
    if len(source_lookup) != len(table) or mismatches:
        problems.append(
            f"OAS source/DEV4 join differs: source={len(source_lookup)}, "
            f"dev4={len(table)}, mismatches={mismatches}"
        )
    return {
        "path": str(oas_csv.resolve()),
        "n_rows": len(source),
        "join_mismatches": mismatches,
    }


def audit_thera_source(
    thera_csv: Path,
    table: pd.DataFrame,
    problems: list[str],
) -> dict[str, Any]:
    source = pd.read_csv(thera_csv, low_memory=False)
    split_col = pick_col(source.columns, ["split"])
    heavy_col = pick_col(
        source.columns,
        ["heavy_seq", "heavy_sequence", "vh_seq", "vh_sequence", "h_seq"],
    )
    light_col = pick_col(
        source.columns,
        ["light_seq", "light_sequence", "vl_seq", "vl_sequence", "l_seq"],
    )
    if None in {split_col, heavy_col, light_col}:
        problems.append("cannot resolve required Thera source columns")
        return {}
    if "source_row_index" not in table.columns:
        problems.append("Thera DEV4 table lacks source_row_index")
        return {}
    mismatches = 0
    seen_indices = set()
    for _, row in table.iterrows():
        index = int(row["source_row_index"])
        seen_indices.add(index)
        if index < 0 or index >= len(source):
            mismatches += 1
            continue
        source_row = source.iloc[index]
        source_value = (
            canonical_split(source_row[split_col]),
            clean_seq(source_row[heavy_col]),
            clean_seq(source_row[light_col]),
        )
        expected = (
            canonical_split(row["split"]),
            clean_seq(row["heavy_seq"]),
            clean_seq(row["light_seq"]),
        )
        if source_value != expected:
            mismatches += 1
    if len(seen_indices) != len(source) or mismatches:
        problems.append(
            f"Thera source/DEV4 join differs: source={len(source)}, "
            f"covered={len(seen_indices)}, mismatches={mismatches}"
        )
    return {
        "path": str(thera_csv.resolve()),
        "n_rows": len(source),
        "covered_source_rows": len(seen_indices),
        "join_mismatches": mismatches,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph_root", required=True, type=Path)
    parser.add_argument("--graph_dev4_csv", required=True, type=Path)
    parser.add_argument("--graph_norm_json", required=True, type=Path)
    parser.add_argument("--oas_csv", required=True, type=Path)
    parser.add_argument("--oas_dev4_csv", required=True, type=Path)
    parser.add_argument("--oas_norm_json", required=True, type=Path)
    parser.add_argument("--thera_csv", required=True, type=Path)
    parser.add_argument("--thera_dev4_csv", required=True, type=Path)
    parser.add_argument("--thera_norm_json", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument(
        "--expected_graph_counts",
        default="train=3467,val=399,test=1001",
    )
    parser.add_argument(
        "--expected_oas_counts",
        default="train=80000,val=10000,test=10000",
    )
    parser.add_argument(
        "--expected_thera_counts",
        default="train=966,val=121,test=122",
    )
    args = parser.parse_args()

    EXPECTED["graph"] = parse_counts(args.expected_graph_counts)
    EXPECTED["oas"] = parse_counts(args.expected_oas_counts)
    EXPECTED["thera"] = parse_counts(args.expected_thera_counts)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    graph_table, graph_table_audit = audit_dev4_table(
        args.graph_dev4_csv,
        "graph",
        problems,
    )
    oas_table, oas_table_audit = audit_dev4_table(
        args.oas_dev4_csv,
        "oas",
        problems,
    )
    thera_table, thera_table_audit = audit_dev4_table(
        args.thera_dev4_csv,
        "thera",
        problems,
    )

    graph_source_audit = audit_graph_source(
        args.graph_root,
        graph_table,
        problems,
    )
    oas_source_audit = audit_oas_source(
        args.oas_csv,
        oas_table,
        problems,
    )
    thera_source_audit = audit_thera_source(
        args.thera_csv,
        thera_table,
        problems,
    )
    graph_norm_audit = audit_norm(
        graph_table,
        args.graph_norm_json,
        "graph",
        problems,
    )
    oas_norm_audit = audit_norm(
        oas_table,
        args.oas_norm_json,
        "oas",
        problems,
    )
    thera_norm_audit = audit_norm(
        thera_table,
        args.thera_norm_json,
        "thera",
        problems,
    )

    # External training sources must not reproduce graph validation/test Fv.
    graph_eval_hashes = set(
        graph_table.loc[
            graph_table["split"].isin(["val", "test"]),
            "exact_fv_hash",
        ].astype(str)
    )
    cross_source = {}
    for name, table in (("oas", oas_table), ("thera", thera_table)):
        train_hashes = set(
            table.loc[
                table["split"].eq("train"),
                "exact_fv_hash",
            ].astype(str)
        )
        overlap = len(train_hashes & graph_eval_hashes)
        cross_source[f"{name}_train_vs_graph_eval_exact_fv"] = overlap
        if overlap:
            problems.append(
                f"{name} train exact Fv overlap with graph val/test: {overlap}"
            )

    report = {
        "schema_version": "xabgen_dev4_input_audit_v2",
        "definition_version": DEV4_DEFINITION_VERSION,
        "dev4_names": DEV4_NAMES,
        "graph": {
            "table": graph_table_audit,
            "source": graph_source_audit,
            "normalization": graph_norm_audit,
        },
        "oas": {
            "table": oas_table_audit,
            "source": oas_source_audit,
            "normalization": oas_norm_audit,
        },
        "thera": {
            "table": thera_table_audit,
            "source": thera_source_audit,
            "normalization": thera_norm_audit,
        },
        "cross_source_overlaps": cross_source,
        "normalization_policy": {
            "graph": "graph train only",
            "oas_table_summary": "OAS train only",
            "shared_graph_oas_training_head": (
                "use graph train-only normalization for both branches"
            ),
            "thera": "Thera train only",
            "test_rows_used_for_normalization": False,
        },
        "problems": problems,
        "audit_passed": not problems,
    }
    output_path = args.out_dir / "dev4_input_audit.json"
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if problems:
        raise SystemExit(2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
