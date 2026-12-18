#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fail-closed audit for the final XAbGen structural graph dataset."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

import torch


MASK_TOKEN_ID = 21
VALID_SPLITS = ("train", "val", "test")
REQUIRED_TENSORS = {
    "seq_tokens": (1,),
    "seq_tokens_masked": (1,),
    "node_label_aa": (1,),
    "region_ids": (1,),
    "chain_role_ids": (1,),
    "node_mask_design": (1,),
    "node_mask_fixed": (1,),
    "cdr_mask": (1,),
    "framework_mask": (1,),
    "node_pos": (2,),
    "node_scalar": (2,),
    "bb_coords": (3,),
    "bb_atom_mask": (2,),
    "edge_index": (2,),
    "edge_type_ids": (1,),
    "edge_scalar": (2,),
    "edge_touches_design": (1,),
    "edge_touches_cdr": (1,),
    "edge_uses_native_geometry": (1,),
}


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def collect_files(root: Path) -> List[Tuple[str, Path]]:
    result = []
    for split in VALID_SPLITS:
        result.extend((split, path) for path in sorted((root / split).glob("*.pt")))
    return result


def tensor_finite(tensor: torch.Tensor) -> bool:
    return True if not tensor.is_floating_point() else bool(torch.isfinite(tensor).all())


def add_error(errors: List[str], condition: bool, message: str) -> None:
    if not condition:
        errors.append(message)


def audit_sample(
    sample: Mapping[str, Any],
    directory_split: str,
    require_esm2: bool,
    require_epitope: bool,
    allowed_sources: Set[str],
) -> Tuple[List[str], Dict[str, Any]]:
    errors: List[str] = []
    sample_id = str(sample.get("sample_id", ""))
    split = str(sample.get("split", ""))
    add_error(errors, bool(sample_id), "missing sample_id")
    add_error(errors, split == directory_split, f"split mismatch: {split} != {directory_split}")
    add_error(errors, sample.get("schema_version") == "xabgen_pt_v3", "wrong/missing PT schema_version")

    for field, allowed_ndim in REQUIRED_TENSORS.items():
        value = sample.get(field)
        if not isinstance(value, torch.Tensor):
            errors.append(f"missing/non-tensor field: {field}")
            continue
        add_error(errors, value.ndim in allowed_ndim, f"{field} ndim={value.ndim}")
        add_error(errors, tensor_finite(value), f"{field} contains non-finite values")

    if errors:
        return errors, {"sample_id": sample_id, "split": split}

    n = int(sample["seq_tokens"].numel())
    e = int(sample["edge_index"].shape[1])
    one_dim_node_fields = [
        "seq_tokens_masked", "node_label_aa", "region_ids", "chain_role_ids",
        "node_mask_design", "node_mask_fixed", "cdr_mask", "framework_mask",
    ]
    for field in one_dim_node_fields:
        add_error(errors, sample[field].numel() == n, f"{field} node length mismatch")
    add_error(errors, tuple(sample["node_pos"].shape) == (n, 3), "node_pos shape mismatch")
    add_error(errors, tuple(sample["bb_coords"].shape) == (n, 4, 3), "bb_coords shape mismatch")
    add_error(errors, tuple(sample["bb_atom_mask"].shape) == (n, 4), "bb_atom_mask shape mismatch")
    add_error(errors, sample["node_scalar"].shape[0] == n, "node_scalar node length mismatch")
    add_error(errors, tuple(sample["edge_index"].shape) == (2, e), "edge_index shape mismatch")
    for field in [
        "edge_type_ids", "edge_touches_design", "edge_touches_cdr",
        "edge_uses_native_geometry",
    ]:
        add_error(errors, sample[field].numel() == e, f"{field} edge length mismatch")
    add_error(errors, tuple(sample["edge_scalar"].shape) == (e, 5), "edge_scalar shape mismatch")
    if e:
        add_error(errors, int(sample["edge_index"].min()) >= 0, "negative edge index")
        add_error(errors, int(sample["edge_index"].max()) < n, "edge index out of range")

    design = sample["node_mask_design"].bool()
    add_error(errors, bool(design.any()), "no design nodes")
    add_error(errors, bool((sample["chain_role_ids"] == 0).any()), "no heavy nodes")
    add_error(errors, bool((sample["chain_role_ids"] == 1).any()), "no light nodes")
    add_error(errors, bool((sample["chain_role_ids"] == 2).any()), "no antigen nodes")
    if design.any():
        add_error(
            errors,
            bool((sample["seq_tokens_masked"][design] == MASK_TOKEN_ID).all()),
            "design seq_tokens_masked are not MASK/X",
        )
        add_error(
            errors,
            bool(sample["bb_atom_mask"][design].all()),
            "design nodes do not have complete N/CA/C/O",
        )
    nondesign = ~design
    add_error(
        errors,
        bool(torch.equal(
            sample["seq_tokens_masked"][nondesign], sample["seq_tokens"][nondesign]
        )),
        "non-design masked tokens differ from native tokens",
    )
    native_design_edges = (
        sample["edge_touches_design"].bool()
        & sample["edge_uses_native_geometry"].bool()
    )
    add_error(errors, not bool(native_design_edges.any()), "native geometry edge touches design")
    if sample["edge_touches_design"].any():
        distances = sample["edge_scalar"][:, 4]
        add_error(
            errors,
            bool((distances[sample["edge_touches_design"].bool()] == 0).all()),
            "an edge touching design retains native distance",
        )
    native_edge_keys = [key for key in sample if str(key).endswith("_native")]
    add_error(errors, not native_edge_keys, f"native edge tensors present: {native_edge_keys}")

    meta = sample.get("meta", {})
    source = str(meta.get("source_database", "unknown")).lower()
    add_error(errors, source in allowed_sources, f"source_database={source!r} not allowed")
    add_error(
        errors,
        bool(meta.get("seq_tokens_masked_at_serialization", False)),
        "serialization mask metadata missing",
    )

    plm_dim = 0
    if require_esm2:
        for field in ["node_plm_emb", "node_plm_emb_masked"]:
            value = sample.get(field)
            add_error(errors, isinstance(value, torch.Tensor), f"missing {field}")
            if isinstance(value, torch.Tensor):
                add_error(errors, value.ndim == 2 and value.shape[0] == n, f"{field} shape mismatch")
                add_error(errors, tensor_finite(value), f"{field} contains non-finite values")
        if isinstance(sample.get("node_plm_emb"), torch.Tensor):
            plm = sample["node_plm_emb"]
            plm_dim = int(plm.shape[1])
            if design.any():
                add_error(
                    errors,
                    float(plm[design].abs().max()) == 0.0,
                    "design PLM rows are not zero",
                )
            add_error(
                errors,
                bool(meta.get("plm_context_was_masked", False)),
                "PLM was not computed with design tokens masked before ESM",
            )
            add_error(
                errors,
                meta.get("plm_input_policy")
                == "design_tokens_masked_before_esm_and_rows_zeroed",
                "unexpected PLM input policy",
            )

    n_epitope = 0
    if require_epitope:
        for field in [
            "epitope_mask", "native_contact_mask", "node_epitope_distance",
            "node_epitope_contact_count", "node_epitope_feat",
            "node_epitope_feat_masked",
        ]:
            add_error(errors, field in sample, f"missing epitope field: {field}")
        if isinstance(sample.get("node_epitope_feat"), torch.Tensor):
            feature = sample["node_epitope_feat"]
            add_error(errors, tuple(feature.shape) == (n, 4), "node_epitope_feat shape mismatch")
            add_error(errors, tensor_finite(feature), "node_epitope_feat non-finite")
            if design.any():
                add_error(
                    errors,
                    float(feature[design].abs().max()) == 0.0,
                    "design epitope input rows are not zero",
                )
        for field in ["node_epitope_distance", "node_epitope_contact_count"]:
            value = sample.get(field)
            if isinstance(value, torch.Tensor):
                add_error(
                    errors,
                    tuple(value.shape) == (n, 1),
                    f"{field} shape mismatch",
                )
                add_error(
                    errors,
                    tensor_finite(value),
                    f"{field} contains non-finite values",
                )
        if isinstance(sample.get("epitope_mask"), torch.Tensor):
            epitope = sample["epitope_mask"].bool().view(-1)
            n_epitope = int(epitope.sum())
            add_error(errors, epitope.numel() == n, "epitope_mask length mismatch")
            add_error(errors, n_epitope > 0, "no epitope residues")
            add_error(
                errors,
                bool((sample["chain_role_ids"][epitope] == 2).all()) if epitope.any() else False,
                "epitope_mask includes non-antigen nodes",
            )
        add_error(
            errors,
            bool(meta.get("epitope_input_design_rows_zero", False)),
            "epitope masking metadata missing",
        )

    metrics = {
        "sample_id": sample_id,
        "split": split,
        "source_database": source,
        "n_nodes": n,
        "n_edges": e,
        "n_design": int(design.sum()),
        "n_epitope": n_epitope,
        "plm_dim": plm_dim,
        "bb_ca_coverage": float(sample["bb_atom_mask"][:, 1].float().mean()),
        "bb_full_coverage": float(sample["bb_atom_mask"].all(dim=1).float().mean()),
    }
    return errors, metrics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", required=True, type=Path)
    parser.add_argument("--graph_jsonl", required=True, type=Path)
    parser.add_argument("--require_esm2", action="store_true")
    parser.add_argument("--require_epitope", action="store_true")
    parser.add_argument("--allowed_sources", default="sabdab")
    parser.add_argument("--out_dir", type=Path, default=None)
    parser.add_argument("--inference_only", action="store_true", help="Audit a test-only custom inference dataset.")
    args = parser.parse_args()

    output_dir = args.out_dir or args.dataset_root
    output_dir.mkdir(parents=True, exist_ok=True)
    allowed_sources = {
        value.strip().lower() for value in args.allowed_sources.split(",") if value.strip()
    }
    files = collect_files(args.dataset_root)
    graph_records = []
    with args.graph_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                graph_records.append(json.loads(line))
    graph_map = {str(graph["sample_id"]): str(graph["split"]) for graph in graph_records}
    graph_duplicate_ids = len(graph_map) != len(graph_records)

    rows = []
    errors_rows = []
    seen_ids: Dict[str, str] = {}
    split_counts = Counter()
    plm_dims = Counter()
    for directory_split, path in files:
        sample_id = path.stem
        try:
            sample = torch_load(path)
            sample_id = str(sample.get("sample_id", path.stem))
            errors, metrics = audit_sample(
                sample, directory_split, args.require_esm2,
                args.require_epitope, allowed_sources,
            )
            if sample_id in seen_ids:
                errors.append(f"duplicate sample_id also in {seen_ids[sample_id]}")
            else:
                seen_ids[sample_id] = str(path)
            if sample_id not in graph_map:
                errors.append("sample_id absent from graph metadata")
            elif graph_map[sample_id] != directory_split:
                errors.append(
                    f"graph split mismatch: {graph_map[sample_id]} != {directory_split}"
                )
            metrics.update(
                {
                    "pt_path": str(path),
                    "n_errors": len(errors),
                    "audit_passed": len(errors) == 0,
                }
            )
            rows.append(metrics)
            split_counts[directory_split] += 1
            if metrics.get("plm_dim"):
                plm_dims[int(metrics["plm_dim"])] += 1
            for error in errors:
                errors_rows.append(
                    {
                        "sample_id": sample_id,
                        "split": directory_split,
                        "pt_path": str(path),
                        "error": error,
                    }
                )
        except Exception as exc:
            errors_rows.append(
                {
                    "sample_id": sample_id,
                    "split": directory_split,
                    "pt_path": str(path),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    missing_pt_ids = sorted(set(graph_map) - set(seen_ids))
    extra_pt_ids = sorted(set(seen_ids) - set(graph_map))
    for sample_id in missing_pt_ids:
        errors_rows.append(
            {
                "sample_id": sample_id,
                "split": graph_map[sample_id],
                "pt_path": "",
                "error": "graph sample is missing final PT",
            }
        )
    expected_splits = {"test"} if args.inference_only else set(VALID_SPLITS)
    all_split_nonempty = all(split_counts[split] > 0 for split in expected_splits)
    if args.inference_only and (split_counts["train"] or split_counts["val"]):
        errors_rows.append({"sample_id":"__DATASET__", "split":"", "pt_path":"", "error":"inference_only dataset contains train/val PT files"})
    passed = (
        not errors_rows
        and not graph_duplicate_ids
        and not missing_pt_ids
        and not extra_pt_ids
        and all_split_nonempty
        and len(files) == len(graph_records)
        and (not args.require_esm2 or len(plm_dims) == 1)
    )

    metrics_fields = [
        "sample_id", "split", "source_database", "pt_path", "n_nodes",
        "n_edges", "n_design", "n_epitope", "plm_dim",
        "bb_ca_coverage", "bb_full_coverage", "n_errors", "audit_passed",
    ]
    with (output_dir / "final_pt_audit_samples.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=metrics_fields)
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "final_pt_audit_errors.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fields = ["sample_id", "split", "pt_path", "error"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(errors_rows)
    summary = {
        "schema_version": "xabgen_final_pt_audit_v3",
        "dataset_root": str(args.dataset_root),
        "graph_jsonl": str(args.graph_jsonl),
        "n_graph_records": len(graph_records),
        "n_pt_files": len(files),
        "n_unique_pt_sample_ids": len(seen_ids),
        "split_counts": dict(split_counts),
        "n_error_records": len(errors_rows),
        "n_missing_pt_ids": len(missing_pt_ids),
        "n_extra_pt_ids": len(extra_pt_ids),
        "graph_sample_ids_unique": not graph_duplicate_ids,
        "all_splits_nonempty": all_split_nonempty,
        "require_esm2": args.require_esm2,
        "require_epitope": args.require_epitope,
        "allowed_sources": sorted(allowed_sources),
        "inference_only": bool(args.inference_only),
        "plm_dimension_counts": dict(plm_dims),
        "audit_passed": passed,
    }
    (output_dir / "final_pt_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
