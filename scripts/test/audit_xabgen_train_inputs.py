#!/usr/bin/env python3
"""Fail-closed audit for XAbGen-D v3.5 graph, OAS and Thera inputs."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import torch


AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_ID = {aa: i for i, aa in enumerate(AA_ORDER)}
AA_TO_ID["X"] = 20
MASK_TOKEN_ID = 21
SPLITS = ("train", "val", "test")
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
SEQUENCE_COLUMN_PAIRS = (
    ("heavy_seq", "light_seq"),
    ("heavy_seq_aa", "light_seq_aa"),
    ("vh_seq", "vl_seq"),
    ("sequence_alignment_aa_heavy", "sequence_alignment_aa_light"),
)


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def canonical_split(value: Any) -> str:
    text = str(value).strip().lower()
    return SPLIT_ALIASES.get(text, text)


def clean_seq(value: Any) -> str:
    return "".join(
        aa for aa in str(value).strip().upper() if aa in AA_TO_ID
    )


def normalize_pdb_id(value: Any, sample_id: str = "") -> str:
    text = re.sub(r"[^a-z0-9]", "", str(value).strip().lower())
    match = re.search(r"pdb_0*([0-9][a-z0-9]{3})(?:_|$)", sample_id.lower())
    if match:
        return match.group(1)
    match = re.search(r"0*([0-9][a-z0-9]{3})$", text)
    return match.group(1) if match else text


def finite_tensor(sample: dict[str, Any], field: str) -> bool:
    value = sample.get(field)
    return isinstance(value, torch.Tensor) and bool(torch.isfinite(value).all())


def sample_fv_pair(sample: dict[str, Any], aa_strings: list[str]) -> str:
    roles = sample["chain_role_ids"].long().view(-1).tolist()
    heavy = "".join(
        clean_seq(aa) for aa, role in zip(aa_strings, roles) if int(role) == 0
    )
    light = "".join(
        clean_seq(aa) for aa, role in zip(aa_strings, roles) if int(role) == 1
    )
    return f"{heavy}|{light}"


def physical_uids(sample: dict[str, Any], n: int) -> list[str]:
    values = sample.get("physical_node_uid")
    if isinstance(values, list) and len(values) == n:
        return [str(v) for v in values]
    values = sample.get("node_residue_uid_str")
    if isinstance(values, list) and len(values) == n:
        return [str(v) for v in values]
    chains = sample.get("node_chain_id_str")
    resseq = sample.get("node_resseq_str")
    icodes = sample.get("node_icode_str")
    if all(isinstance(x, list) and len(x) == n for x in (chains, resseq, icodes)):
        return [
            f"{chain}:{res}{icode}"
            for chain, res, icode in zip(chains, resseq, icodes)
        ]
    return []


def audit_graph_sample(path: Path, split: str) -> tuple[dict[str, Any], str]:
    sample = torch_load(path)
    if not isinstance(sample, dict):
        return {"split": split, "path": str(path), "issues": "payload_not_dict"}, ""
    sid = str(sample.get("sample_id", path.stem))
    issues: list[str] = []
    required = (
        "seq_tokens",
        "seq_tokens_masked",
        "node_label_aa",
        "region_ids",
        "chain_role_ids",
        "node_mask_design",
        "cdr_mask",
        "framework_mask",
        "node_pos",
        "bb_coords",
        "bb_atom_mask",
        "node_scalar",
        "edge_index",
        "edge_scalar",
        "edge_touches_design",
        "edge_uses_native_geometry",
        "node_plm_emb",
        "node_epitope_feat",
    )
    for field in required:
        if field not in sample:
            issues.append(f"missing:{field}")
    if issues:
        return {
            "split": split,
            "sample_id": sid,
            "path": str(path),
            "issues": ";".join(issues),
        }, ""

    if canonical_split(sample.get("split", "")) != split:
        issues.append("split_mismatch")
    seq = sample["seq_tokens"].long().view(-1)
    target = sample["node_label_aa"].long().view(-1)
    masked = sample["seq_tokens_masked"].long().view(-1)
    design = sample["node_mask_design"].bool().view(-1)
    n = int(seq.numel())
    for field in (
        "node_label_aa",
        "seq_tokens_masked",
        "region_ids",
        "chain_role_ids",
        "node_mask_design",
        "cdr_mask",
        "framework_mask",
    ):
        if int(sample[field].numel()) != n:
            issues.append(f"length:{field}")
    if tuple(sample["node_pos"].shape) != (n, 3):
        issues.append("shape:node_pos")
    if tuple(sample["bb_coords"].shape) != (n, 4, 3):
        issues.append("shape:bb_coords")
    if tuple(sample["bb_atom_mask"].shape) != (n, 4):
        issues.append("shape:bb_atom_mask")
    if sample["node_scalar"].ndim != 2 or tuple(sample["node_scalar"].shape) != (n, 7):
        issues.append("shape:node_scalar")
    for field in ("node_pos", "bb_coords", "node_scalar", "edge_scalar"):
        if not finite_tensor(sample, field):
            issues.append(f"nonfinite:{field}")

    aa_strings = sample.get("node_aa_str")
    pair = ""
    token_mismatches = -1
    if not isinstance(aa_strings, list) or len(aa_strings) != n:
        issues.append("missing_or_invalid:node_aa_str")
    else:
        expected = torch.tensor(
            [AA_TO_ID.get(str(aa).strip().upper(), 20) for aa in aa_strings],
            dtype=torch.long,
        )
        token_mismatches = int((seq != expected).sum().item())
        if token_mismatches:
            issues.append("aa_token_semantics")
        if not torch.equal(target, expected):
            issues.append("aa_target_semantics")
        pair = sample_fv_pair(sample, aa_strings)
        if pair == "|":
            issues.append("empty_fv_pair")

    if not torch.equal(seq, target):
        issues.append("seq_target_mismatch")
    if not bool(design.any()):
        issues.append("no_design_nodes")
    elif not bool(((target[design] >= 0) & (target[design] < 20)).all()):
        issues.append("noncanonical_design_target")
    if design.any() and not bool((masked[design] == MASK_TOKEN_ID).all()):
        issues.append("design_not_mask21")
    if not bool(torch.equal(masked[~design], seq[~design])):
        issues.append("nondesign_mask_changed")
    if design.any() and not bool(sample["bb_atom_mask"].bool()[design].all()):
        issues.append("incomplete_design_backbone")

    edge_index = sample["edge_index"].long()
    edge_scalar = sample["edge_scalar"].float()
    e = int(edge_index.shape[1]) if edge_index.ndim == 2 else -1
    if tuple(edge_index.shape) != (2, max(e, 0)):
        issues.append("shape:edge_index")
    if e < 0 or tuple(edge_scalar.shape) != (e, 5):
        issues.append("shape:edge_scalar")
    elif e:
        if int(edge_index.min()) < 0 or int(edge_index.max()) >= n:
            issues.append("edge_out_of_bounds")
        touch = sample["edge_touches_design"].bool().view(-1)
        native = sample["edge_uses_native_geometry"].bool().view(-1)
        if touch.numel() != e or native.numel() != e:
            issues.append("edge_flag_length")
        else:
            if bool((touch & native).any()):
                issues.append("native_geometry_touches_design")
            if touch.any() and not bool((edge_scalar[touch, 4] == 0).all()):
                issues.append("design_edge_distance_not_zero")

    plm = sample["node_plm_emb"]
    if plm.ndim != 2 or plm.shape[0] != n or plm.shape[1] != 1280:
        issues.append("shape:node_plm_emb")
    elif design.any() and float(plm[design].abs().max().item()) != 0.0:
        issues.append("design_plm_not_zero")
    epitope = sample["node_epitope_feat"]
    if tuple(epitope.shape) != (n, 4):
        issues.append("shape:node_epitope_feat")
    elif design.any() and float(epitope[design].abs().max().item()) != 0.0:
        issues.append("design_epitope_not_zero")

    uids = physical_uids(sample, n)
    duplicate_uids = 0
    if not uids:
        issues.append("missing_physical_uid")
    else:
        duplicate_uids = len(uids) - len(set(uids))
        if duplicate_uids:
            issues.append("duplicate_physical_uid")

    dev4_status = "missing"
    if "dev4_targets" in sample:
        dev4 = sample["dev4_targets"].float().view(-1)
        dev4_status = (
            "finite"
            if dev4.numel() == 4 and bool(torch.isfinite(dev4).all())
            else "invalid"
        )
        if dev4_status == "invalid":
            issues.append("invalid_dev4")

    pdb_id = normalize_pdb_id(sample.get("meta", {}).get("pdb_id", ""), sid)
    return {
        "split": split,
        "sample_id": sid,
        "pdb_id": pdb_id,
        "path": str(path),
        "n_nodes": n,
        "n_design": int(design.sum().item()),
        "aa_token_mismatches": token_mismatches,
        "duplicate_physical_uids": duplicate_uids,
        "dev4_status": dev4_status,
        "issues": ";".join(sorted(set(issues))),
    }, pair


def pick_sequence_columns(df: pd.DataFrame) -> tuple[str, str]:
    for heavy, light in SEQUENCE_COLUMN_PAIRS:
        if heavy in df.columns and light in df.columns:
            return heavy, light
    raise ValueError(
        f"cannot find heavy/light sequence columns: {df.columns.tolist()}"
    )


def audit_external_csv(path: Path, name: str) -> dict[str, Any]:
    df = pd.read_csv(path, low_memory=False)
    if "split" not in df.columns:
        raise ValueError(f"{name} has no frozen split column: {path}")
    split = df["split"].map(canonical_split)
    unknown = sorted(set(split).difference(SPLITS))
    if unknown:
        raise ValueError(f"{name} unknown split labels: {unknown}")
    heavy_col, light_col = pick_sequence_columns(df)
    pair = (
        df[heavy_col].fillna("").map(clean_seq)
        + "|"
        + df[light_col].fillna("").map(clean_seq)
    )
    pair_split_count = (
        pd.DataFrame({"pair": pair, "split": split})
        .groupby("pair", sort=False)["split"]
        .nunique()
    )
    component_col = next(
        (
            c
            for c in (
                "strict_component_id",
                "pair_cluster_id",
                "thera_component_id",
                "component_id",
            )
            if c in df.columns
        ),
        None,
    )
    component_cross_split = 0
    if component_col is not None:
        component_cross_split = int(
            (
                pd.DataFrame(
                    {"component": df[component_col].astype(str), "split": split}
                )
                .groupby("component", sort=False)["split"]
                .nunique()
                > 1
            ).sum()
        )
    return {
        "path": str(path.resolve()),
        "n_rows": int(len(df)),
        "split_counts": {
            key: int(split.eq(key).sum()) for key in SPLITS
        },
        "heavy_col": heavy_col,
        "light_col": light_col,
        "exact_pair_cross_split": int((pair_split_count > 1).sum()),
        "component_col": component_col,
        "component_cross_split": component_cross_split,
        "_pairs_by_split": {
            key: set(pair[split.eq(key)].tolist()) for key in SPLITS
        },
        "_columns": set(df.columns),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph_root", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--oas_cdr_csv", type=Path, default=None)
    parser.add_argument("--thera_csv", type=Path, default=None)
    parser.add_argument("--expected_train", type=int, default=3467)
    parser.add_argument("--expected_val", type=int, default=399)
    parser.add_argument("--expected_test", type=int, default=1001)
    parser.add_argument("--require_graph_dev4", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    graph_pairs: dict[str, set[str]] = {split: set() for split in SPLITS}
    split_ids: dict[str, set[str]] = {split: set() for split in SPLITS}
    split_pdbs: dict[str, set[str]] = {split: set() for split in SPLITS}
    graph_counts: dict[str, int] = {}

    for split in SPLITS:
        paths = sorted((args.graph_root / split).glob("*.pt"))
        graph_counts[split] = len(paths)
        for path in paths:
            row, pair = audit_graph_sample(path, split)
            rows.append(row)
            sid = str(row.get("sample_id", ""))
            if sid:
                if sid in split_ids[split]:
                    row["issues"] = ";".join(
                        filter(None, [row.get("issues", ""), "duplicate_sample_id"])
                    )
                split_ids[split].add(sid)
            pdb_id = str(row.get("pdb_id", ""))
            if pdb_id:
                split_pdbs[split].add(pdb_id)
            if pair:
                graph_pairs[split].add(pair)

    expected = {
        "train": args.expected_train,
        "val": args.expected_val,
        "test": args.expected_test,
    }
    problems: list[str] = []
    if graph_counts != expected:
        problems.append(
            f"graph split counts differ: actual={graph_counts}, expected={expected}"
        )
    if not rows:
        problems.append("no graph PT files found")

    issue_counts: Counter[str] = Counter()
    dev4_counts: Counter[str] = Counter()
    for row in rows:
        dev4_counts[str(row.get("dev4_status", "missing"))] += 1
        for issue in filter(None, str(row.get("issues", "")).split(";")):
            issue_counts[issue] += 1
    if issue_counts:
        problems.append(f"graph tensor issues: {dict(issue_counts)}")
    if args.require_graph_dev4 and dev4_counts["finite"] != len(rows):
        problems.append(
            f"graph DEV4 coverage is not 100%: {dict(dev4_counts)}"
        )

    overlaps: dict[str, int] = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlaps[f"sample_id_{a}_{b}"] = len(split_ids[a] & split_ids[b])
        overlaps[f"pdb_id_{a}_{b}"] = len(split_pdbs[a] & split_pdbs[b])
        overlaps[f"exact_fv_{a}_{b}"] = len(graph_pairs[a] & graph_pairs[b])
    nonzero_overlaps = {k: v for k, v in overlaps.items() if v}
    if nonzero_overlaps:
        problems.append(f"graph cross-split overlaps: {nonzero_overlaps}")

    external: dict[str, Any] = {}
    for name, path in (("oas", args.oas_cdr_csv), ("thera", args.thera_csv)):
        if path is None:
            continue
        summary = audit_external_csv(path, name)
        pairs = summary.pop("_pairs_by_split")
        columns = summary.pop("_columns")
        if summary["exact_pair_cross_split"]:
            problems.append(
                f"{name} exact pairs cross splits: "
                f"{summary['exact_pair_cross_split']}"
            )
        if summary["component_cross_split"]:
            problems.append(
                f"{name} components cross splits: "
                f"{summary['component_cross_split']}"
            )
        if any(summary["split_counts"][split] == 0 for split in SPLITS):
            problems.append(f"{name} contains an empty split")

        train_vs_graph_eval = len(
            pairs["train"] & (graph_pairs["val"] | graph_pairs["test"])
        )
        summary["train_exact_pair_overlap_with_graph_eval"] = train_vs_graph_eval
        if train_vs_graph_eval:
            problems.append(
                f"{name} train exact pairs overlap graph val/test: "
                f"{train_vs_graph_eval}"
            )
        if name == "thera":
            required = {
                "is_approved",
                "is_active",
                "is_approved_mask",
                "is_active_mask",
                "sample_weight",
            }
            missing = sorted(required.difference(columns))
            summary["missing_required_columns"] = missing
            if missing:
                problems.append(f"Thera missing columns: {missing}")
        external[name] = summary

    fields = sorted({key for row in rows for key in row})
    with (args.out_dir / "graph_tensor_audit.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "schema_version": "xabgen_v35_training_input_audit_v1",
        "graph_root": str(args.graph_root.resolve()),
        "graph_split_counts": graph_counts,
        "expected_graph_split_counts": expected,
        "n_graph_samples": len(rows),
        "n_failed_graph_samples": int(
            sum(bool(row.get("issues")) for row in rows)
        ),
        "graph_issue_counts": dict(issue_counts),
        "graph_dev4_counts": dict(dev4_counts),
        "graph_split_overlaps": overlaps,
        "external_inputs": external,
        "aa_order": AA_ORDER,
        "required_token_semantics": "A=0..Y=19,X=20,MASK=21",
        "problems": problems,
        "audit_passed": not problems,
    }
    (args.out_dir / "training_input_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if problems:
        raise SystemExit(2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
