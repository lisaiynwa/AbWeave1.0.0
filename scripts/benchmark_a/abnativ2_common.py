#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared utilities for AbNatiV2 common968 analysis."""

from __future__ import annotations
from pathlib import Path
import re
import numpy as np
import pandas as pd

MODEL_ORDER = [
    "AbWeave",
    "AntiBMPNN",
    "AntiFold",
    "DiffAb",
    "ProteinMPNN-Ab",
    "ProteinMPNN-AbAg",
    "dyMEAN",
]

def norm_seq(x):
    if pd.isna(x):
        return ""
    return re.sub(r"\s+", "", str(x)).replace("-", "").upper()

def find_col(df, preferred=(), contains=(), exclude=()):
    for c in preferred:
        if c in df.columns:
            return c
    contains = [x.lower() for x in contains]
    exclude = [x.lower() for x in exclude]
    matches = []
    for c in df.columns:
        lc = str(c).lower()
        if all(k in lc for k in contains) and not any(k in lc for k in exclude):
            matches.append(c)
    if len(matches) == 1:
        return matches[0]
    return None

def resolve_candidate_columns(df):
    aliases = {
        "model": ["model", "method"],
        "target": ["sample_id", "target_id", "complex_id", "pdb_id"],
        "heavy": ["heavy_seq", "vh_seq", "VH", "vh"],
        "light": ["light_seq", "vl_seq", "VL", "vl"],
    }
    out = {}
    for k, opts in aliases.items():
        for c in opts:
            if c in df.columns:
                out[k] = c
                break
        if k not in out:
            raise ValueError(f"Cannot resolve candidate column '{k}'. columns={list(df.columns)}")
    return out

def resolve_native_columns(df):
    aliases = {
        "target": ["sample_id", "target_id", "complex_id", "pdb_id"],
        "heavy": ["native_heavy_seq", "heavy_seq", "vh_seq", "VH"],
        "light": ["native_light_seq", "light_seq", "vl_seq", "VL"],
    }
    out = {}
    for k, opts in aliases.items():
        for c in opts:
            if c in df.columns:
                out[k] = c
                break
        if k not in out:
            raise ValueError(f"Cannot resolve canonical column '{k}'. columns={list(df.columns)}")
    return out

def discover_score_file(scores_root, kind):
    """
    Discover the FINAL AbNatiV2 score CSV.

    Priority:
      paired -> paired_full/
      vh2    -> VH2_full/
      vl2    -> VL2_full/

    Any path component containing "smoke" is excluded.
    We fail loudly if the final directory contains zero or >1 score files.
    """
    root = Path(scores_root)

    final_dir_name = {
        "paired": "paired_full",
        "vh2": "VH2_full",
        "vl2": "VL2_full",
    }[kind]

    final_dir = root / final_dir_name
    if final_dir.exists():
        hits = sorted(
            p for p in final_dir.rglob("*_abnativ_seq_scores.csv")
            if "smoke" not in str(p).lower()
        )
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise ValueError(
                f"Multiple FINAL {kind} score CSVs found under {final_dir}: {hits}. "
                f"Pass explicit --{kind}-csv."
            )

    # Fallback for nonstandard directory layouts, still excluding smoke outputs.
    candidates = [
        p for p in root.rglob("*_abnativ_seq_scores.csv")
        if "smoke" not in str(p).lower()
    ]
    tokens = {
        "paired": ["paired"],
        "vh2": ["vh2"],
        "vl2": ["vl2"],
    }[kind]
    hits = [p for p in candidates if all(t in str(p).lower() for t in tokens)]

    if len(hits) != 1:
        raise ValueError(
            f"Could not uniquely discover FINAL {kind} score CSV under {root}. "
            f"hits={hits}. Pass explicit --{kind}-csv."
        )
    return hits[0]

def resolve_pair_score_columns(df):
    required = {
        "pAbNatiV_HL": "AbNatiV Heavy-Light Score",
        "pAbNatiV_Pairing": "AbNatiV Pairing Score (%)",
        "pAbNatiV_H": "AbNatiV Heavy Score",
        "pAbNatiV_L": "AbNatiV Light Score",
        "pAbNatiV_HCDR1": "AbNatiV CDR1-Heavy Score",
        "pAbNatiV_HCDR2": "AbNatiV CDR2-Heavy Score",
        "pAbNatiV_HCDR3": "AbNatiV CDR3-Heavy Score",
        "pAbNatiV_LCDR1": "AbNatiV CDR1-Light Score",
        "pAbNatiV_LCDR2": "AbNatiV CDR2-Light Score",
        "pAbNatiV_LCDR3": "AbNatiV CDR3-Light Score",
        "pAbNatiV_FRH": "AbNatiV FR-Heavy Score",
        "pAbNatiV_FRL": "AbNatiV FR-Light Score",
    }
    missing = [c for c in required.values() if c not in df.columns]
    if missing:
        raise ValueError(f"Paired AbNatiV CSV missing columns: {missing}")
    return required

def resolve_chain_score(df, kind, explicit=None):
    if explicit:
        if explicit not in df.columns:
            raise ValueError(f"{kind} score column not found: {explicit}")
        score_col = explicit
    else:
        # Prefer common generic names first.
        preferred = [
            "AbNatiV Score",
            f"AbNatiV {kind.upper()} Score",
            f"AbNatiV {kind} Score",
            f"AbNatiV {kind.upper()}2 Score",
        ]
        score_col = next((c for c in preferred if c in df.columns), None)
        if score_col is None:
            numeric_candidates = []
            for c in df.columns:
                lc = str(c).lower()
                if "abnativ" in lc and "score" in lc and "percentile" not in lc:
                    vals = pd.to_numeric(df[c], errors="coerce")
                    if vals.notna().sum() > 0:
                        numeric_candidates.append(c)
            if len(numeric_candidates) == 1:
                score_col = numeric_candidates[0]
            else:
                raise ValueError(
                    f"Cannot uniquely resolve {kind} score column. "
                    f"Candidates={numeric_candidates}; columns={list(df.columns)}. "
                    f"Use --{kind}-score-col."
                )

    seq_col = next(
        (c for c in ["input_seq", "input_sequence", "sequence", "seq"] if c in df.columns),
        None
    )
    if seq_col is None:
        # Fallback: one column containing input and seq, excluding aligned.
        hits = [c for c in df.columns
                if "seq" in str(c).lower()
                and "input" in str(c).lower()
                and "aligned" not in str(c).lower()]
        if len(hits) == 1:
            seq_col = hits[0]
        else:
            raise ValueError(
                f"Cannot resolve input sequence column for {kind}. columns={list(df.columns)}"
            )
    return seq_col, score_col

def load_pair_scores(path):
    df = pd.read_csv(path)
    pair_cols = resolve_pair_score_columns(df)
    vh_col = "input_seq_vh"
    vl_col = "input_seq_vl"
    if vh_col not in df.columns or vl_col not in df.columns:
        raise ValueError("Paired score CSV must contain input_seq_vh and input_seq_vl.")
    out = pd.DataFrame({
        "_vh": df[vh_col].map(norm_seq),
        "_vl": df[vl_col].map(norm_seq),
    })
    for new, old in pair_cols.items():
        out[new] = pd.to_numeric(df[old], errors="coerce")
    if out.duplicated(["_vh","_vl"]).any():
        dup = out[out.duplicated(["_vh","_vl"], keep=False)].copy()
        # Duplicates are acceptable only if scores are identical.
        for c in pair_cols:
            if dup.groupby(["_vh","_vl"])[c].nunique(dropna=False).max() > 1:
                raise ValueError(f"Conflicting duplicate paired scores for column {c}")
        out = out.drop_duplicates(["_vh","_vl"], keep="first")
    return out

def load_chain_scores(path, kind, explicit_score_col=None, duplicate_tol=1e-5):
    """
    Load VH2/VL2 chain scores keyed by cleaned input sequence.

    The chain FASTA may contain the same VH/VL sequence multiple times because
    inference was prepared from unique VH/VL PAIRS rather than unique individual
    chains. Identical sequences can therefore be evaluated in different batches.

    Policy:
    - exact/near-exact repeated scores (range <= duplicate_tol) are collapsed
      to their arithmetic mean;
    - materially conflicting repeats (range > duplicate_tol) cause a hard stop.

    This avoids both:
    1) false failures from tiny floating-point differences, and
    2) silently averaging biologically/materially inconsistent evaluator outputs.
    """
    df = pd.read_csv(path)
    seq_col, score_col = resolve_chain_score(df, kind, explicit_score_col)

    value_col = f"{kind.upper()}_nativeness"
    tmp = pd.DataFrame({
        "_seq": df[seq_col].map(norm_seq),
        value_col: pd.to_numeric(df[score_col], errors="coerce"),
    })
    tmp = tmp[tmp["_seq"].ne("")].copy()

    # Aggregate finite score behavior per exact cleaned sequence.
    stats = tmp.groupby("_seq", sort=False)[value_col].agg(
        n_rows="size",
        n_finite="count",
        score_min="min",
        score_max="max",
        score_mean="mean",
    )
    stats["spread"] = stats["score_max"] - stats["score_min"]

    bad = stats[
        (stats["n_rows"] > 1)
        & stats["spread"].notna()
        & (stats["spread"] > duplicate_tol)
    ]
    if len(bad):
        worst = bad.sort_values("spread", ascending=False).head(20)
        raise ValueError(
            f"Materially conflicting duplicate {kind} scores: "
            f"{len(bad)} sequences have within-sequence score spread > "
            f"{duplicate_tol:g}. Worst examples:\\n{worst.to_string()}\\n"
            f"Run 11_diagnose_abnativ2_chain_duplicates.py before proceeding."
        )

    n_dup = int((stats["n_rows"] > 1).sum())
    if n_dup:
        max_spread = float(stats.loc[stats["n_rows"] > 1, "spread"].fillna(0).max())
        print(
            f"[INFO] {kind}: collapsing {n_dup} duplicated cleaned sequences "
            f"by mean score; max within-sequence spread={max_spread:.3g}, "
            f"tolerance={duplicate_tol:g}"
        )

    # Mean is appropriate only after confirming repeat disagreement is negligible.
    out = (
        tmp.groupby("_seq", as_index=False, sort=False)[value_col]
        .mean()
    )
    return out, seq_col, score_col

def bootstrap_mean_ci(values, n_boot=10000, seed=20260903):
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    # Chunk to avoid large memory spikes.
    chunk = 1000
    means = []
    for start in range(0, n_boot, chunk):
        n = min(chunk, n_boot-start)
        idx = rng.integers(0, len(x), size=(n, len(x)))
        means.append(x[idx].mean(axis=1))
    b = np.concatenate(means)
    return float(x.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))

def paired_bootstrap_diff_ci(ref, base, n_boot=10000, seed=20260903):
    a = np.asarray(ref, float)
    b = np.asarray(base, float)
    mask = np.isfinite(a) & np.isfinite(b)
    d = a[mask] - b[mask]
    if len(d) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    chunk = 1000
    means = []
    for start in range(0, n_boot, chunk):
        n = min(chunk, n_boot-start)
        idx = rng.integers(0, len(d), size=(n, len(d)))
        means.append(d[idx].mean(axis=1))
    z = np.concatenate(means)
    return float(d.mean()), float(np.quantile(z,.025)), float(np.quantile(z,.975))

def holm_adjust(pvals):
    p = np.asarray(pvals, float)
    out = np.full(len(p), np.nan)
    finite = np.isfinite(p)
    ids = np.where(finite)[0]
    if len(ids) == 0:
        return out
    vals = p[ids]
    order = np.argsort(vals)
    sorted_p = vals[order]
    m = len(sorted_p)
    adj_sorted = np.empty(m, float)
    running = 0.0
    for i, pv in enumerate(sorted_p):
        adj = (m - i) * pv
        running = max(running, adj)
        adj_sorted[i] = min(running, 1.0)
    inv = np.empty(m, int)
    inv[order] = np.arange(m)
    out[ids] = adj_sorted[inv]
    return out
