#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Optionally write graph DEV4 targets into a new PT tree.

The recommended training path uses ``--graph_dev4_csv`` and joins labels at
load time.  Use this script only when a self-contained ``*_dev4`` PT tree is
needed for compatibility with older tools.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from dev4_metrics import (
    DEV4_DEFINITION_VERSION,
    DEV4_NAMES,
    canonical_split,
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph_root", required=True, type=Path)
    parser.add_argument("--graph_dev4_csv", required=True, type=Path)
    parser.add_argument("--out_root", required=True, type=Path)
    args = parser.parse_args()

    if args.graph_root.resolve() == args.out_root.resolve():
        raise ValueError("out_root must differ from graph_root")
    labels = pd.read_csv(args.graph_dev4_csv, low_memory=False)
    required = {"sample_id", "split", *DEV4_NAMES}
    missing = sorted(required - set(labels.columns))
    if missing:
        raise ValueError(f"graph DEV4 CSV is missing columns: {missing}")
    if labels["sample_id"].astype(str).duplicated().any():
        raise ValueError("graph DEV4 CSV contains duplicate sample_id values")

    lookup = {}
    for _, row in labels.iterrows():
        sample_id = str(row["sample_id"])
        values = torch.tensor(
            [float(row[name]) for name in DEV4_NAMES],
            dtype=torch.float32,
        )
        if values.numel() != 4 or not bool(torch.isfinite(values).all()):
            raise ValueError(f"invalid DEV4 target for sample_id={sample_id}")
        lookup[sample_id] = {
            "split": canonical_split(row["split"]),
            "target": values,
        }

    args.out_root.mkdir(parents=True, exist_ok=True)
    matched: set[str] = set()
    counts = {}
    for split in ("train", "val", "test"):
        source_dir = args.graph_root / split
        output_dir = args.out_root / split
        output_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(source_dir.glob("*.pt"))
        counts[split] = len(files)
        for source_path in files:
            sample = torch_load(source_path)
            sample_id = str(sample.get("sample_id", source_path.stem))
            label = lookup.get(sample_id)
            if label is None:
                raise ValueError(f"missing DEV4 label for sample_id={sample_id}")
            if label["split"] != split:
                raise ValueError(
                    f"DEV4 split mismatch for {sample_id}: "
                    f"{label['split']} != {split}"
                )
            sample["dev4_targets"] = label["target"]
            sample["dev4_names"] = list(DEV4_NAMES)
            sample["dev4_definition_version"] = DEV4_DEFINITION_VERSION
            meta = sample.get("meta")
            if not isinstance(meta, dict):
                meta = {}
                sample["meta"] = meta
            meta["has_dev4_targets"] = True
            meta["dev4_definition_version"] = DEV4_DEFINITION_VERSION

            output_path = output_dir / source_path.name
            temporary = output_path.with_suffix(output_path.suffix + ".tmp")
            torch.save(sample, temporary)
            os.replace(temporary, output_path)
            matched.add(sample_id)

    extra = set(lookup) - matched
    if extra:
        raise ValueError(
            f"DEV4 CSV contains {len(extra)} labels without graph files; "
            f"examples={sorted(extra)[:10]}"
        )
    summary = {
        "schema_version": "xabgen_graph_dev4_materialization_v2",
        "source_graph_root": str(args.graph_root.resolve()),
        "source_label_csv": str(args.graph_dev4_csv.resolve()),
        "output_graph_root": str(args.out_root.resolve()),
        "split_counts": counts,
        "matched": len(matched),
        "missing": 0,
        "dev4_names": DEV4_NAMES,
        "definition_version": DEV4_DEFINITION_VERSION,
        "audit_passed": True,
    }
    summary_path = args.out_root / "graph_dev4_materialization.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
