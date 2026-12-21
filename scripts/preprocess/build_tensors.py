#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Serialize XAbGen graph metadata into leakage-aware PyTorch samples."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import torch


AA_VOCAB = {
    "PAD": 0,
    "A": 1, "C": 2, "D": 3, "E": 4, "F": 5,
    "G": 6, "H": 7, "I": 8, "K": 9, "L": 10,
    "M": 11, "N": 12, "P": 13, "Q": 14, "R": 15,
    "S": 16, "T": 17, "V": 18, "W": 19, "Y": 20,
    "X": 21, "U": 22, "O": 23, "-": 24,
}
MASK_TOKEN_ID = AA_VOCAB["X"]
REGION_VOCAB = {
    "UNK": 0,
    "HFR1": 1, "HCDR1": 2, "HFR2": 3, "HCDR2": 4,
    "HFR3": 5, "HCDR3": 6, "HFR4": 7,
    "LFR1": 8, "LCDR1": 9, "LFR2": 10, "LCDR2": 11,
    "LFR3": 12, "LCDR3": 13, "LFR4": 14,
    "ANTIGEN": 15,
}
CHAIN_ROLE_VOCAB = {"heavy": 0, "light": 1, "antigen": 2, "unknown": 3}
EDGE_TYPE_VOCAB = {"sequential": 0, "spatial": 1, "interface": 2, "unknown": 3}
BACKBONE_ATOMS = ("N", "CA", "C", "O")
VALID_SPLITS = {"train", "val", "test"}


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc


def atomic_torch_save(payload: Any, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def safe_filename(sample_id: str) -> str:
    filename = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(sample_id)).strip("._")
    if not filename:
        raise ValueError(f"sample_id cannot be converted to a filename: {sample_id!r}")
    return filename


def allocate_output_filename(
    sample_id: str, occupied_casefold: set[str]
) -> Tuple[str, bool]:
    """Return a readable, cross-platform-safe, deterministic PT filename.

    Exact sample identity remains in the PT payload and index.csv. Most samples
    retain the legacy readable filename. Only a case-fold or sanitization
    collision receives a stable sample-id hash suffix.
    """
    stem = safe_filename(sample_id)[:220]
    legacy = f"{stem}.pt"
    if legacy.casefold() not in occupied_casefold:
        return legacy, False

    digest = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:16]
    hashed = f"{stem[:195]}__sid_{digest}.pt"
    if hashed.casefold() in occupied_casefold:
        raise ValueError(
            "duplicate output filename remains after stable hash allocation: "
            f"{hashed}"
        )
    return hashed, True


def classify_pt_failure(exc: Exception) -> str:
    message = str(exc)
    rules = [
        ("INVALID_SPLIT", "invalid graph split:"),
        ("DUPLICATE_SAMPLE_ID", "duplicate sample_id:"),
        ("DUPLICATE_OUTPUT_FILENAME", "duplicate output filename"),
        ("EMPTY_GRAPH", "graph has no nodes"),
        ("NONCONTIGUOUS_NODE_INDEX", "node_idx must be contiguous"),
        ("MISSING_CA", "is missing CA"),
        ("UNKNOWN_EDGE_NODE", "edge references unknown node"),
        ("NO_DESIGN_NODES", "sample has no design nodes"),
        ("DESIGN_BACKBONE_INCOMPLETE", "design backbone incomplete:"),
    ]
    for code, phrase in rules:
        if phrase in message:
            return code
    if isinstance(exc, (OSError, IOError)):
        return "PT_SERIALIZATION_IO"
    if isinstance(exc, (TypeError, ValueError, KeyError, IndexError)):
        return "PT_GRAPH_CONTRACT"
    return "UNCLASSIFIED_PT_ERROR"


def aa_id(value: Any) -> int:
    return AA_VOCAB.get(str(value).strip().upper(), MASK_TOKEN_ID)


def bool_value(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(int(value)) if isinstance(value, (int, float)) else bool(value)


def atom_coord(node: Mapping[str, Any], atom: str) -> List[float] | None:
    value = (node.get("coords") or {}).get(atom)
    if value is None:
        return None
    try:
        xyz = [float(value[0]), float(value[1]), float(value[2])]
    except Exception:
        return None
    return xyz if all(math.isfinite(x) for x in xyz) else None


def pseudo_backbone(ca: Sequence[float]) -> List[List[float]]:
    x, y, z = (float(ca[0]), float(ca[1]), float(ca[2]))
    offsets = (
        (-0.52, 1.20, 0.00),
        (0.00, 0.00, 0.00),
        (1.52, 0.00, 0.00),
        (2.05, 0.55, 0.00),
    )
    return [[x + dx, y + dy, z + dz] for dx, dy, dz in offsets]


def build_node_and_backbone_tensors(
    nodes: Sequence[Dict[str, Any]]
) -> Dict[str, Any]:
    if not nodes:
        raise ValueError("graph has no nodes")
    node_indices = [int(node["node_idx"]) for node in nodes]
    if node_indices != list(range(len(nodes))):
        raise ValueError("node_idx must be contiguous and equal to node-list order")

    native_tokens: List[int] = []
    regions: List[int] = []
    roles: List[int] = []
    design_mask: List[bool] = []
    fixed_mask: List[bool] = []
    cdr_mask: List[bool] = []
    framework_mask: List[bool] = []
    positions: List[List[float]] = []
    scalar: List[List[float]] = []
    bb_coords: List[List[List[float]]] = []
    bb_mask: List[List[bool]] = []

    chain_ids_int: List[int] = []
    resseq_int: List[int] = []
    icode_int: List[int] = []
    stable_residue_ids: List[int] = []
    chain_id_str: List[str] = []
    resseq_str: List[str] = []
    icode_str: List[str] = []
    residue_uid_str: List[str] = []
    resname_str: List[str] = []
    aa_str: List[str] = []
    region_str: List[str] = []
    numbering_str: List[str] = []
    sequence_index: List[int] = []
    annotation_index: List[int] = []

    chain_map: Dict[str, int] = {}
    for node in nodes:
        aa = str(node.get("aa", "X")).strip().upper() or "X"
        region = str(node.get("region_label", "UNK")).strip()
        role = str(node.get("node_role", "unknown")).strip().lower()
        chain = str(node.get("chain_id", "_"))
        resseq = str(node.get("resseq", "0"))
        icode = str(node.get("icode", ""))
        resname = str(node.get("resname", "UNK"))
        design = bool_value(node.get("design_mask", 0))
        cdr = bool_value(node.get("cdr_mask", 0))
        framework = bool_value(node.get("framework_mask", 0))
        fixed = bool_value(node.get("fixed_mask", 1))

        if chain not in chain_map:
            chain_map[chain] = len(chain_map)
        ca = atom_coord(node, "CA")
        if ca is None:
            raise ValueError(
                f"node {node['node_idx']} ({chain}:{resseq}{icode}) is missing CA"
            )
        pseudo = pseudo_backbone(ca)
        one_bb: List[List[float]] = []
        one_mask: List[bool] = []
        for atom_i, atom in enumerate(BACKBONE_ATOMS):
            coord = atom_coord(node, atom)
            one_bb.append(pseudo[atom_i] if coord is None else coord)
            one_mask.append(coord is not None)

        native_tokens.append(aa_id(aa))
        regions.append(REGION_VOCAB.get(region, REGION_VOCAB["UNK"]))
        roles.append(CHAIN_ROLE_VOCAB.get(role, CHAIN_ROLE_VOCAB["unknown"]))
        design_mask.append(design)
        fixed_mask.append(fixed)
        cdr_mask.append(cdr)
        framework_mask.append(framework)
        positions.append(ca)
        scalar.append(
            [
                float(role == "heavy"),
                float(role == "light"),
                float(role == "antigen"),
                float(cdr),
                float(framework),
                float(design),
                float(fixed),
            ]
        )
        bb_coords.append(one_bb)
        bb_mask.append(one_mask)
        chain_ids_int.append(chain_map[chain])
        try:
            resseq_int.append(int(resseq))
        except Exception:
            resseq_int.append(0)
        icode_int.append(ord(icode[0]) if icode else 0)
        # Stable across processes and Python versions; unlike built-in hash().
        stable_residue_ids.append(aa_id(aa))
        chain_id_str.append(chain)
        resseq_str.append(resseq)
        icode_str.append(icode)
        residue_uid_str.append(f"{chain}:{resseq}{icode}")
        resname_str.append(resname)
        aa_str.append(aa)
        region_str.append(region)
        numbering = node.get("numbering_position")
        numbering_str.append("" if numbering is None else str(numbering))
        sequence_index.append(
            -1 if node.get("sequence_index") is None else int(node["sequence_index"])
        )
        annotation_index.append(
            -1 if node.get("annotation_index") is None else int(node["annotation_index"])
        )

    native = torch.tensor(native_tokens, dtype=torch.long)
    design_tensor = torch.tensor(design_mask, dtype=torch.bool)
    masked = native.clone()
    masked[design_tensor] = MASK_TOKEN_ID
    return {
        "seq_tokens": native,
        "seq_tokens_masked": masked,
        "node_label_aa": native.clone(),
        "region_ids": torch.tensor(regions, dtype=torch.long),
        "chain_role_ids": torch.tensor(roles, dtype=torch.long),
        "node_mask_design": design_tensor,
        "node_mask_fixed": torch.tensor(fixed_mask, dtype=torch.bool),
        "cdr_mask": torch.tensor(cdr_mask, dtype=torch.bool),
        "framework_mask": torch.tensor(framework_mask, dtype=torch.bool),
        "node_pos": torch.tensor(positions, dtype=torch.float32),
        "node_scalar": torch.tensor(scalar, dtype=torch.float32),
        "bb_coords": torch.tensor(bb_coords, dtype=torch.float32),
        "bb_atom_mask": torch.tensor(bb_mask, dtype=torch.bool),
        "node_chain_ids": torch.tensor(chain_ids_int, dtype=torch.long),
        "node_resseq": torch.tensor(resseq_int, dtype=torch.long),
        "node_icode": torch.tensor(icode_int, dtype=torch.long),
        "node_resname": torch.tensor(stable_residue_ids, dtype=torch.long),
        "node_sequence_index": torch.tensor(sequence_index, dtype=torch.long),
        "node_annotation_index": torch.tensor(annotation_index, dtype=torch.long),
        "node_chain_id_str": chain_id_str,
        "node_resseq_str": resseq_str,
        "node_icode_str": icode_str,
        "node_residue_uid_str": residue_uid_str,
        "node_resname_str": resname_str,
        "node_aa_str": aa_str,
        "node_region_str": region_str,
        "node_numbering_str": numbering_str,
    }


def euclidean_distance(first: Sequence[float], second: Sequence[float]) -> float:
    return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(first, second)))


def build_safe_edges(
    nodes: Sequence[Dict[str, Any]], edges: Sequence[Dict[str, Any]]
) -> Tuple[Dict[str, torch.Tensor], Dict[str, int]]:
    by_idx = {int(node["node_idx"]): node for node in nodes}
    rows = []
    n_raw = 0
    n_removed_native_design = 0
    n_zeroed_design_distance = 0
    for edge in edges:
        src, dst = int(edge["src"]), int(edge["dst"])
        if src not in by_idx or dst not in by_idx:
            raise ValueError(f"edge references unknown node: {src}->{dst}")
        n_raw += 1
        edge_type = str(edge.get("edge_type", "unknown")).lower()
        src_design = bool_value(by_idx[src].get("design_mask", 0)) or bool_value(
            by_idx[src].get("cdr_mask", 0)
        )
        dst_design = bool_value(by_idx[dst].get("design_mask", 0)) or bool_value(
            by_idx[dst].get("cdr_mask", 0)
        )
        touches_design = src_design or dst_design
        touches_cdr = bool_value(by_idx[src].get("cdr_mask", 0)) or bool_value(
            by_idx[dst].get("cdr_mask", 0)
        )
        native_geometry = edge_type in {"spatial", "interface"}
        if touches_design and native_geometry:
            n_removed_native_design += 1
            continue
        src_ca = atom_coord(by_idx[src], "CA")
        dst_ca = atom_coord(by_idx[dst], "CA")
        distance = (
            euclidean_distance(src_ca, dst_ca)
            if src_ca is not None and dst_ca is not None else 0.0
        )
        if touches_design:
            distance = 0.0
            n_zeroed_design_distance += 1
        same_chain = float(
            int(str(by_idx[src].get("chain_id")) == str(by_idx[dst].get("chain_id")))
        )
        rows.append(
            (
                src,
                dst,
                EDGE_TYPE_VOCAB.get(edge_type, EDGE_TYPE_VOCAB["unknown"]),
                [
                    float(edge_type == "sequential"),
                    float(edge_type == "spatial"),
                    float(edge_type == "interface"),
                    same_chain,
                    float(distance),
                ],
                touches_design,
                touches_cdr,
                native_geometry,
            )
        )
    if rows:
        tensors = {
            "edge_index": torch.tensor(
                [[row[0] for row in rows], [row[1] for row in rows]], dtype=torch.long
            ),
            "edge_type_ids": torch.tensor([row[2] for row in rows], dtype=torch.long),
            "edge_scalar": torch.tensor([row[3] for row in rows], dtype=torch.float32),
            "edge_touches_design": torch.tensor([row[4] for row in rows], dtype=torch.bool),
            "edge_touches_cdr": torch.tensor([row[5] for row in rows], dtype=torch.bool),
            "edge_uses_native_geometry": torch.tensor(
                [row[6] for row in rows], dtype=torch.bool
            ),
        }
    else:
        tensors = {
            "edge_index": torch.zeros((2, 0), dtype=torch.long),
            "edge_type_ids": torch.zeros((0,), dtype=torch.long),
            "edge_scalar": torch.zeros((0, 5), dtype=torch.float32),
            "edge_touches_design": torch.zeros((0,), dtype=torch.bool),
            "edge_touches_cdr": torch.zeros((0,), dtype=torch.bool),
            "edge_uses_native_geometry": torch.zeros((0,), dtype=torch.bool),
        }
    return tensors, {
        "n_edges_raw": n_raw,
        "n_edges_safe": len(rows),
        "n_removed_native_design_geometry": n_removed_native_design,
        "n_zeroed_design_distance": n_zeroed_design_distance,
    }


def build_sample(graph: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, int]]:
    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []
    node_tensors = build_node_and_backbone_tensors(nodes)
    edge_tensors, edge_audit = build_safe_edges(nodes, edges)
    sample = {
        **node_tensors,
        **edge_tensors,
        "schema_version": "xabgen_pt_v3",
        "sample_id": str(graph["sample_id"]),
        "split": str(graph["split"]),
        "meta": {
            "pdb_id": graph.get("pdb_id"),
            "entry": graph.get("entry"),
            "source_database": graph.get("source_database", "unknown"),
            "pdb_path": graph.get("pdb_path"),
            "heavy_chain": graph.get("heavy_chain"),
            "light_chain": graph.get("light_chain"),
            "antigen_chains": graph.get("antigen_chains", []),
            "n_nodes": len(nodes),
            "edge_policy": "safe_v3",
            "split_source_column": graph.get("split_source_column"),
            "graph_qc": graph.get("qc", {}),
            "seq_tokens_masked_at_serialization": True,
        },
    }
    return sample, edge_audit


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--inference_only", action="store_true", help="Allow a test-only custom inference dataset; do not require train/val splits.")
    args = parser.parse_args()

    if not args.input_jsonl.is_file():
        raise FileNotFoundError(args.input_jsonl)
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {args.out_dir}. Use a new RUN_TAG "
            "or pass --overwrite."
        )
    for split in ["train", "val", "test"]:
        (args.out_dir / split).mkdir(parents=True, exist_ok=True)

    index_rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    filenames_seen_casefold = {split: set() for split in VALID_SPLITS}
    sample_ids_seen: set[str] = set()
    input_split_counts = {split: 0 for split in VALID_SPLITS}
    split_counts = {split: 0 for split in VALID_SPLITS}
    n_input_samples = 0
    n_filename_collisions_resolved = 0
    totals = {
        "nodes": 0,
        "ca": 0,
        "full_bb": 0,
        "design": 0,
        "design_full_bb": 0,
        "edges_safe": 0,
        "removed_native_design_geometry": 0,
    }

    for graph in read_jsonl(args.input_jsonl):
        n_input_samples += 1
        sample_id = str(graph.get("sample_id", ""))
        split = str(graph.get("split", "")).lower()
        if split in input_split_counts:
            input_split_counts[split] += 1
        try:
            if split not in VALID_SPLITS:
                raise ValueError(f"invalid graph split: {split!r}")
            if sample_id in sample_ids_seen:
                raise ValueError(f"duplicate sample_id: {sample_id!r}")
            sample_ids_seen.add(sample_id)
            filename, collision_resolved = allocate_output_filename(
                sample_id, filenames_seen_casefold[split]
            )
            filenames_seen_casefold[split].add(filename.casefold())
            n_filename_collisions_resolved += int(collision_resolved)
            sample, edge_audit = build_sample(graph)
            n_nodes = int(sample["node_pos"].shape[0])
            n_edges = int(sample["edge_index"].shape[1])
            ca_count = int(sample["bb_atom_mask"][:, 1].sum())
            full_bb = int(sample["bb_atom_mask"].all(dim=1).sum())
            design = sample["node_mask_design"].bool()
            design_count = int(design.sum())
            design_full = int(sample["bb_atom_mask"][design].all(dim=1).sum())
            if design_count == 0:
                raise ValueError("sample has no design nodes")
            if design_full != design_count:
                raise ValueError(
                    f"design backbone incomplete: {design_full}/{design_count}"
                )
            output_path = args.out_dir / split / filename
            sample["meta"]["pt_filename_policy"] = (
                "readable_then_stable_hash_on_collision_v1"
            )
            sample["meta"]["pt_filename_collision_resolved"] = bool(
                collision_resolved
            )
            atomic_torch_save(sample, output_path)
            split_counts[split] += 1
            totals["nodes"] += n_nodes
            totals["ca"] += ca_count
            totals["full_bb"] += full_bb
            totals["design"] += design_count
            totals["design_full_bb"] += design_full
            totals["edges_safe"] += n_edges
            totals["removed_native_design_geometry"] += edge_audit[
                "n_removed_native_design_geometry"
            ]
            index_rows.append(
                {
                    "sample_id": sample_id,
                    "split": split,
                    "pt_path": str(output_path),
                    "pdb_id": sample["meta"].get("pdb_id", ""),
                    "source_database": sample["meta"].get("source_database", "unknown"),
                    "n_nodes": n_nodes,
                    "n_edges": n_edges,
                    "n_design": design_count,
                    "bb_ca_coverage": ca_count / max(n_nodes, 1),
                    "bb_full_coverage": full_bb / max(n_nodes, 1),
                    "design_bb_full_coverage": design_full / max(design_count, 1),
                    "filename_collision_resolved": int(collision_resolved),
                    **edge_audit,
                }
            )
        except Exception as exc:
            failures.append(
                {
                    "sample_id": sample_id,
                    "split": split,
                    "error_type": type(exc).__name__,
                    "failure_code": classify_pt_failure(exc),
                    "error": str(exc),
                }
            )

    fieldnames = [
        "sample_id", "split", "pt_path", "pdb_id", "source_database",
        "n_nodes", "n_edges", "n_design", "bb_ca_coverage",
        "bb_full_coverage", "design_bb_full_coverage",
        "filename_collision_resolved", "n_edges_raw",
        "n_edges_safe", "n_removed_native_design_geometry",
        "n_zeroed_design_distance",
    ]
    with (args.out_dir / "index.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(index_rows)
    with (args.out_dir / "pt_build_failures.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "sample_id", "split", "error_type", "failure_code", "error"
            ],
        )
        writer.writeheader()
        writer.writerows(failures)

    if args.inference_only and (input_split_counts["train"] or input_split_counts["val"]):
        raise ValueError("--inference_only requires graph records only in split=test")
    expected_splits = {"test"} if args.inference_only else set(VALID_SPLITS)
    accounting_complete = n_input_samples == len(index_rows) + len(failures)
    split_accounting_complete = all(
        input_split_counts[split]
        == split_counts[split]
        + sum(
            1
            for row in failures
            if str(row.get("split", "")).lower() == split
        )
        for split in VALID_SPLITS
    )
    passed = (
        len(failures) == 0
        and accounting_complete
        and split_accounting_complete
        and all(split_counts[split] > 0 for split in expected_splits)
        and totals["design"] == totals["design_full_bb"]
    )
    summary = {
        "schema_version": "xabgen_pt_build_summary_v3",
        "input_jsonl": str(args.input_jsonl),
        "n_input_samples": n_input_samples,
        "input_split_counts": input_split_counts,
        "n_saved_samples": len(index_rows),
        "n_failed": len(failures),
        "failure_code_counts": dict(
            sorted(Counter(row["failure_code"] for row in failures).items())
        ),
        "split_counts": split_counts,
        "filename_policy": "readable_then_stable_hash_on_collision_v1",
        "n_filename_collisions_resolved": n_filename_collisions_resolved,
        "checks": {
            "input_accounting_complete": accounting_complete,
            "split_accounting_complete": split_accounting_complete,
            "all_stage01_graphs_serialized": (
                len(failures) == 0 and len(index_rows) == n_input_samples
            ),
            "all_splits_nonempty": all(
                split_counts[split] > 0 for split in expected_splits
            ),
            "all_design_backbones_complete": (
                totals["design"] == totals["design_full_bb"]
            ),
        },
        "edge_policy": "safe_v3",
        "mask_token_id": MASK_TOKEN_ID,
        "seq_tokens_masked_saved": True,
        "native_edge_tensors_saved": False,
        "node_scalar_dim": 7,
        "edge_scalar_dim": 5,
        "bb_atoms": list(BACKBONE_ATOMS),
        "bb_ca_coverage_global": totals["ca"] / max(totals["nodes"], 1),
        "bb_full_coverage_global": totals["full_bb"] / max(totals["nodes"], 1),
        "design_bb_full_coverage_global": totals["design_full_bb"]
        / max(totals["design"], 1),
        "mean_n_edges_safe": totals["edges_safe"] / max(len(index_rows), 1),
        "native_design_geometry_edges_removed": totals[
            "removed_native_design_geometry"
        ],
        "inference_only": bool(args.inference_only),
        "audit_passed": passed,
    }
    write_json(args.out_dir / "dataset_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
