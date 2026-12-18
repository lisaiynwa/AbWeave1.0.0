#!/usr/bin/env python3
"""Build the weak OAS amino-acid prior from the frozen training split only."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd


AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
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


def pick_col(columns: list[str], candidates: tuple[str, ...]) -> str:
    lower = {str(c).strip().lower(): c for c in columns}
    for candidate in candidates:
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    raise ValueError(
        f"none of {candidates} found; columns={columns}"
    )


def normalize(counter: Counter[str], pseudocount: float) -> dict[str, float]:
    total = sum(counter.get(aa, 0) + pseudocount for aa in AA_ORDER)
    return {
        aa: float((counter.get(aa, 0) + pseudocount) / total)
        for aa in AA_ORDER
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oas_csv", required=True, type=Path)
    parser.add_argument("--out_json", required=True, type=Path)
    parser.add_argument("--pseudocount", type=float, default=1.0)
    args = parser.parse_args()

    df = pd.read_csv(args.oas_csv, low_memory=False)
    split_col = pick_col(list(df.columns), ("split",))
    heavy_col = pick_col(
        list(df.columns), ("heavy_seq", "heavy_seq_aa", "vh_seq", "h_seq")
    )
    light_col = pick_col(
        list(df.columns), ("light_seq", "light_seq_aa", "vl_seq", "l_seq")
    )
    split = (
        df[split_col].fillna("").astype(str).str.strip().str.lower()
        .map(lambda x: SPLIT_ALIASES.get(x, x))
    )
    unknown = sorted(set(split).difference({"train", "val", "test"}))
    if unknown:
        raise ValueError(f"unknown split labels: {unknown}")
    train = df.loc[split.eq("train")].copy()
    if train.empty:
        raise ValueError("OAS training split is empty")

    heavy_counter: Counter[str] = Counter()
    light_counter: Counter[str] = Counter()
    for sequence in train[heavy_col].fillna("").astype(str):
        heavy_counter.update(aa for aa in sequence.upper() if aa in AA_ORDER)
    for sequence in train[light_col].fillna("").astype(str):
        light_counter.update(aa for aa in sequence.upper() if aa in AA_ORDER)

    payload = {
        "heavy": normalize(heavy_counter, args.pseudocount),
        "light": normalize(light_counter, args.pseudocount),
        "meta": {
            "source_csv": str(args.oas_csv.resolve()),
            "split_column": split_col,
            "split_used": "train",
            "n_train_rows": int(len(train)),
            "n_validation_rows_excluded": int(split.eq("val").sum()),
            "n_test_rows_excluded": int(split.eq("test").sum()),
            "pseudocount": float(args.pseudocount),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload["meta"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
