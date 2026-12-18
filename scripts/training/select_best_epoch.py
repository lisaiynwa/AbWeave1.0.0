#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
select_best_epoch_from_metrics.py

Select and resolve the best epoch for each XAbGen-D training stage.
It produces:
  - <stage>_epoch_selection_summary.csv
  - <stage>_best_epoch.json
  - curve PNG files for epoch_score and key metrics
  - selected_checkpoint.txt containing the verified checkpoint for the next stage

Selection is validation-based. Do not use test metrics for epoch selection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def numeric(s):
    return pd.to_numeric(s, errors="coerce").astype(float)


def minmax(s):
    x = numeric(s)
    finite = x[np.isfinite(x)]
    if finite.empty:
        return pd.Series(np.zeros(len(x)), index=x.index)
    mn, mx = float(finite.min()), float(finite.max())
    if not np.isfinite(mn) or not np.isfinite(mx) or abs(mx - mn) < 1e-12:
        return pd.Series(np.zeros(len(x)), index=x.index)
    return (x - mn) / (mx - mn + 1e-12)


def first_existing(df: pd.DataFrame, names: List[str]) -> Optional[str]:
    for n in names:
        if n in df.columns:
            return n
    return None


def add_score(df: pd.DataFrame, col: Optional[str], weight: float, higher_is_better: bool, name: str):
    if col is None or col not in df.columns:
        df[f"score_component_{name}"] = 0.0
        return
    v = minmax(df[col])
    if not higher_is_better:
        v = -v
    df[f"score_component_{name}"] = weight * v
    df["epoch_score"] += df[f"score_component_{name}"]


def plot_metric(df: pd.DataFrame, xcol: str, ycol: str, out: Path, best_epoch: int, early_epoch: int, ylabel: Optional[str] = None):
    if ycol not in df.columns:
        return
    y = numeric(df[ycol])
    if y.notna().sum() == 0:
        return
    plt.figure(figsize=(10, 5.5))
    plt.plot(df[xcol], y, marker="o", linewidth=1.5, markersize=4)
    plt.axvline(best_epoch, linestyle="--", linewidth=1.2, label=f"best={best_epoch}")
    plt.axvline(early_epoch, linestyle=":", linewidth=1.5, label=f"early={early_epoch}")
    plt.xlabel("Epoch")
    plt.ylabel(ylabel or ycol)
    plt.title(ycol)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics_csv", required=True)
    ap.add_argument("--stage", required=True, choices=["oas_pretrain", "joint", "graph_dev4", "oas_dev4", "thera_dev4"])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument(
        "--checkpoint_dir",
        required=True,
        help="Directory containing epoch_XXX.pt files.",
    )
    ap.add_argument(
        "--selection_policy",
        choices=["max", "conservative"],
        default="max",
        help="Checkpoint passed to the next stage. Default is the true maximum validation score.",
    )
    ap.add_argument("--early_within", type=float, default=0.98, help="Select earliest epoch with score >= this fraction of best score range.")
    ap.add_argument("--smooth", type=int, default=1, help="Optional rolling smoothing window for plotting only. 1 disables smoothing.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.metrics_csv)
    if df.empty:
        raise ValueError("metrics_csv contains no completed epochs")
    if "epoch" not in df.columns:
        raise ValueError("metrics_csv must contain an epoch column")
    epochs = numeric(df["epoch"])
    if epochs.isna().any():
        raise ValueError("metrics_csv contains non-numeric epoch values")
    if epochs.duplicated().any():
        duplicates = sorted(
            set(int(x) for x in epochs[epochs.duplicated(False)])
        )
        raise ValueError(
            f"metrics_csv contains duplicate epochs: {duplicates}"
        )
    df = df.sort_values("epoch").reset_index(drop=True)

    # Flexible aliases from the modified trainer and older logs.
    cdr_col = first_existing(df, ["val_cdr_acc", "val_graph_cdr_acc", "cdr_acc"])
    ca_col = first_existing(df, ["val_ca_l1", "val_graph_ca_l1", "val_bb_ca_l1", "bb_rmsd_mean"])
    bb_col = first_existing(df, ["val_bb_ca_l1", "val_graph_bb_ca_l1", "val_ca_l1"])
    oas_acc_col = first_existing(df, ["val_oas_cdr_acc", "val_oas_acc", "oas_acc"])
    oas_loss_col = first_existing(df, ["val_oas_loss"])
    oas_top3_col = first_existing(df, ["val_oas_top3", "val_oas_top3_acc"])
    dev4_col = first_existing(df, ["val_dev4_mae", "val_graph_dev4_mae_raw", "val_graph_dev4_mae", "dev4_mae"])
    oas_dev4_col = first_existing(df, ["val_oas_dev4_mae", "val_oas_oas_dev4_mae_raw", "val_oas_dev4_loss"])
    thera_col = first_existing(df, ["val_thera_dev4_mae", "val_thera_thera_dev4_mae_raw", "val_thera_dev4_loss", "thera_dev4"])
    # Mean coordinate displacement (val_delta) is not an explosion rate: a
    # correct loop reconstruction may require a large update. Use only an
    # explicitly logged stability rate and otherwise omit this component.
    explosion_col = first_existing(
        df,
        ["explosion_rate", "val_explosion_rate", "pred_vs_true_gt20"],
    )
    train_cdr_col = first_existing(df, ["train_cdr_acc", "train_graph_cdr_acc"])
    train_loss_col = first_existing(df, ["train_graph_loss", "train_loss"])
    val_loss_col = first_existing(df, ["val_graph_loss", "val_loss"])

    df["epoch_score"] = 0.0
    required_by_stage = {
        "oas_pretrain": {
            "oas_loss": oas_loss_col,
            "oas_acc": oas_acc_col,
        },
        "joint": {
            "cdr_acc": cdr_col,
            "ca_l1": ca_col,
            "oas_acc": oas_acc_col,
        },
        "graph_dev4": {
            "cdr_acc": cdr_col,
            "ca_l1": ca_col,
            "dev4_mae": dev4_col,
        },
        "oas_dev4": {
            "cdr_acc": cdr_col,
            "oas_acc": oas_acc_col,
            "oas_dev4_mae": oas_dev4_col,
        },
        "thera_dev4": {
            "cdr_acc": cdr_col,
            "thera_dev4_mae": thera_col,
            "dev4_mae": dev4_col,
        },
    }
    missing_required = [
        name
        for name, column in required_by_stage[args.stage].items()
        if column is None
        or numeric(df[column]).notna().sum() == 0
    ]
    if missing_required:
        raise ValueError(
            f"{args.stage} selection is missing required validation metrics: "
            f"{missing_required}. Available columns={df.columns.tolist()}"
        )

    if args.stage in {"graph_dev4", "oas_dev4", "thera_dev4"}:
        stage_metric = {
            "graph_dev4": dev4_col,
            "oas_dev4": oas_dev4_col,
            "thera_dev4": thera_col,
        }[args.stage]
        values = numeric(df[stage_metric])
        if values.fillna(0.0).abs().max() <= 1e-12:
            raise ValueError(
                f"{args.stage} metric {stage_metric} is identically zero. "
                "The auxiliary target/head is inactive; do not select an epoch."
            )

    # Stage-specific validation score. Higher is better.
    if args.stage == "oas_pretrain":
        add_score(df, oas_loss_col, 0.50, False, "oas_loss")
        add_score(df, oas_acc_col, 0.40, True, "oas_acc")
        add_score(df, oas_top3_col, 0.10, True, "oas_top3")
    elif args.stage == "joint":
        add_score(df, ca_col, 0.30, False, "ca_l1")
        add_score(df, cdr_col, 0.40, True, "cdr_acc")
        add_score(df, oas_acc_col, 0.15, True, "oas_acc")
        add_score(df, explosion_col, 0.10, False, "explosion_proxy")
        if train_cdr_col and cdr_col:
            df["train_val_cdr_gap"] = numeric(df[train_cdr_col]) - numeric(df[cdr_col])
            add_score(df, "train_val_cdr_gap", 0.05, False, "train_val_cdr_gap")
    elif args.stage == "graph_dev4":
        add_score(df, ca_col, 0.25, False, "ca_l1")
        add_score(df, cdr_col, 0.30, True, "cdr_acc")
        add_score(df, dev4_col, 0.20, False, "dev4_mae")
        add_score(df, oas_acc_col, 0.10, True, "oas_acc")
        add_score(df, explosion_col, 0.10, False, "explosion_proxy")
        if train_cdr_col and cdr_col:
            df["train_val_cdr_gap"] = numeric(df[train_cdr_col]) - numeric(df[cdr_col])
            add_score(df, "train_val_cdr_gap", 0.05, False, "train_val_cdr_gap")
    elif args.stage == "oas_dev4":
        add_score(df, ca_col, 0.25, False, "ca_l1")
        add_score(df, cdr_col, 0.30, True, "cdr_acc")
        add_score(df, oas_acc_col, 0.15, True, "oas_acc")
        add_score(df, oas_dev4_col, 0.15, False, "oas_dev4_mae")
        add_score(df, explosion_col, 0.10, False, "explosion_proxy")
        if train_cdr_col and cdr_col:
            df["train_val_cdr_gap"] = numeric(df[train_cdr_col]) - numeric(df[cdr_col])
            add_score(df, "train_val_cdr_gap", 0.05, False, "train_val_cdr_gap")
    elif args.stage == "thera_dev4":
        # User-requested formula, validation proxy version:
        # -0.25*BB_RMSD +0.35*CDR_acc -0.10*Thera_penalty +0.10*OAS_acc
        # -0.10*explosion_rate -0.10*dev4_MAE
        add_score(df, bb_col, 0.25, False, "bb_rmsd_proxy")
        add_score(df, cdr_col, 0.35, True, "cdr_acc")
        add_score(df, thera_col, 0.10, False, "thera_penalty")
        add_score(df, oas_acc_col, 0.10, True, "oas_acc")
        add_score(df, explosion_col, 0.10, False, "explosion_proxy")
        add_score(df, dev4_col, 0.10, False, "dev4_mae")

    if train_cdr_col and cdr_col and "train_val_cdr_gap" not in df.columns:
        df["train_val_cdr_gap"] = numeric(df[train_cdr_col]) - numeric(df[cdr_col])
    if train_loss_col and val_loss_col:
        df["train_val_loss_gap"] = numeric(df[val_loss_col]) - numeric(df[train_loss_col])

    # Pick best and conservative early epoch.
    best_idx = df["epoch_score"].idxmax()
    best = df.loc[best_idx]
    score_min = df["epoch_score"].min()
    score_max = df["epoch_score"].max()
    # Earliest epoch within early_within of score range.
    threshold = score_min + args.early_within * (score_max - score_min)
    early = df[df["epoch_score"] >= threshold].sort_values("epoch").iloc[0]
    selected = best if args.selection_policy == "max" else early
    selected_epoch = int(selected["epoch"])
    checkpoint_dir = Path(args.checkpoint_dir).resolve()
    selected_checkpoint = (
        checkpoint_dir / f"epoch_{selected_epoch:03d}.pt"
    )
    if not selected_checkpoint.is_file():
        raise FileNotFoundError(
            f"Selected checkpoint does not exist: {selected_checkpoint}"
        )

    summary_csv = out_dir / f"{args.stage}_epoch_selection_summary.csv"
    df.to_csv(summary_csv, index=False)

    payload = {
        "stage": args.stage,
        "metrics_csv": str(Path(args.metrics_csv).resolve()),
        "best_epoch_by_max_score": int(best["epoch"]),
        "best_epoch_score": float(best["epoch_score"]),
        "conservative_early_epoch": int(early["epoch"]),
        "conservative_early_epoch_score": float(early["epoch_score"]),
        "selection_policy": args.selection_policy,
        "selected_epoch": selected_epoch,
        "selected_checkpoint": str(selected_checkpoint),
        "threshold": float(threshold),
        "used_columns": {
            "cdr_col": cdr_col,
            "ca_col": ca_col,
            "bb_col": bb_col,
            "oas_acc_col": oas_acc_col,
            "oas_loss_col": oas_loss_col,
            "oas_top3_col": oas_top3_col,
            "dev4_col": dev4_col,
            "oas_dev4_col": oas_dev4_col,
            "thera_col": thera_col,
            "explosion_col": explosion_col,
            "train_cdr_col": train_cdr_col,
            "train_loss_col": train_loss_col,
            "val_loss_col": val_loss_col,
        },
        "notes": [
            "Selection uses validation metrics only.",
            "val_delta is intentionally not treated as explosion_rate.",
            "ca_l1 and bb_ca_l1 are coordinate L1 metrics, not RMSD.",
        ],
    }
    best_json = out_dir / f"{args.stage}_best_epoch.json"
    best_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    selected_txt = out_dir / "selected_checkpoint.txt"
    selected_txt.write_text(
        str(selected_checkpoint) + "\n",
        encoding="utf-8",
    )

    print("[BEST by max validation epoch_score]")
    print(best.to_string())
    print("\n[CONSERVATIVE early epoch]")
    print(early.to_string())
    print("\n[INFO] saved:", summary_csv)
    print("[INFO] saved:", best_json)
    print("[INFO] selected checkpoint:", selected_checkpoint)

    # Curves.
    plot_metric(df, "epoch", "epoch_score", out_dir / f"{args.stage}_epoch_score_curve.png", int(best["epoch"]), int(early["epoch"]), "validation composite epoch score")

    key_cols = [
        cdr_col, ca_col, bb_col, oas_acc_col, oas_loss_col, oas_top3_col,
        dev4_col, oas_dev4_col, thera_col, explosion_col,
        "train_val_cdr_gap" if "train_val_cdr_gap" in df.columns else None,
        "train_val_loss_gap" if "train_val_loss_gap" in df.columns else None,
    ]
    seen = set()
    for c in key_cols:
        if c and c in df.columns and c not in seen:
            seen.add(c)
            plot_metric(df, "epoch", c, out_dir / f"{args.stage}_{c}_curve.png", int(best["epoch"]), int(early["epoch"]))

    # Combined compact plot.
    norm_cols = []
    for c in [cdr_col, ca_col, oas_acc_col, dev4_col, oas_dev4_col, thera_col]:
        if c and c in df.columns and c not in norm_cols:
            norm_cols.append(c)
    if norm_cols:
        plt.figure(figsize=(11, 6.5))
        for c in norm_cols:
            y = minmax(df[c])
            # Invert losses/errors for intuitive upward=better view.
            if any(tok in c.lower() for tok in ["loss", "l1", "mae", "delta", "rmsd"]):
                y = 1 - y
            plt.plot(df["epoch"], y, marker="o", linewidth=1.3, markersize=3, label=c)
        plt.axvline(int(best["epoch"]), linestyle="--", linewidth=1.1, label=f"best={int(best['epoch'])}")
        plt.xlabel("Epoch")
        plt.ylabel("Normalized metric; upward is better")
        plt.title(f"{args.stage}: normalized validation curves")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(out_dir / f"{args.stage}_normalized_metrics_overview.png", dpi=300)
        plt.close()


if __name__ == "__main__":
    main()
