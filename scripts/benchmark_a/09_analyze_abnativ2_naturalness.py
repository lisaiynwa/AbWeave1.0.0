#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Matched target-level AbNatiV2 naturalness analysis for common968.

Primary statistical unit: target complex.

Main analysis:
- each model-target must have >= min_valid candidates scored (default 95/100)
- each target is equally weighted, regardless of how many valid candidates remain
- comparisons use only common targets satisfying coverage for all 7 models
- delta-vs-native metrics additionally require a valid native score
- paired bootstrap 10,000 + Wilcoxon signed-rank + Holm correction vs AbWeave

Important:
Deduplication was ONLY used to reduce AbNatiV2 inference cost.
Scores are mapped back to the original 677,600 fair100 candidate rows, so
duplicates retain their original benchmark weight.

Outputs include:
- target_naturalness_metrics.csv
- native_naturalness_metrics.csv
- naturalness_model_summary_long.csv
- naturalness_pairwise_vs_abweave.csv
- naturalness_main_table.csv
- naturalness_cdr_table.csv
- naturalness_sensitivity_thresholds.csv
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from abnativ2_common import (
    MODEL_ORDER, norm_seq, resolve_candidate_columns, resolve_native_columns,
    discover_score_file, load_pair_scores, load_chain_scores,
    bootstrap_mean_ci, paired_bootstrap_diff_ci, holm_adjust
)

PAIR_METRICS = [
    "pAbNatiV_HL",
    "pAbNatiV_Pairing",
    "pAbNatiV_H",
    "pAbNatiV_L",
    "pAbNatiV_HCDR1",
    "pAbNatiV_HCDR2",
    "pAbNatiV_HCDR3",
    "pAbNatiV_LCDR1",
    "pAbNatiV_LCDR2",
    "pAbNatiV_LCDR3",
    "pAbNatiV_FRH",
    "pAbNatiV_FRL",
]
CDR_METRICS = [
    "pAbNatiV_HCDR1","pAbNatiV_HCDR2","pAbNatiV_HCDR3",
    "pAbNatiV_LCDR1","pAbNatiV_LCDR2","pAbNatiV_LCDR3",
]
ALL_METRICS = PAIR_METRICS + ["VH2_nativeness","VL2_nativeness"]

def fmt(mean, lo, hi):
    if not np.isfinite(mean):
        return "nan"
    return f"{mean:.4f} [{lo:.4f}, {hi:.4f}]"

def safe_wilcoxon(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    mask=np.isfinite(a)&np.isfinite(b)
    d=a[mask]-b[mask]
    if len(d)==0:
        return np.nan
    if np.allclose(d,0):
        return 1.0
    try:
        return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
    except ValueError:
        return 1.0

def build_scored_tables(args):
    paired_path = Path(args.paired_csv) if args.paired_csv else discover_score_file(args.scores_root,"paired")
    vh2_path = Path(args.vh2_csv) if args.vh2_csv else discover_score_file(args.scores_root,"vh2")
    vl2_path = Path(args.vl2_csv) if args.vl2_csv else discover_score_file(args.scores_root,"vl2")

    cand=pd.read_csv(args.candidates,dtype=str).fillna("")
    cc=resolve_candidate_columns(cand)
    cand=cand.rename(columns={
        cc["model"]:"model",cc["target"]:"sample_id",
        cc["heavy"]:"heavy_seq",cc["light"]:"light_seq"
    })
    cand["_vh"]=cand["heavy_seq"].map(norm_seq)
    cand["_vl"]=cand["light_seq"].map(norm_seq)

    counts=cand.groupby(["model","sample_id"]).size()
    if not (counts==args.expected_candidates).all():
        raise ValueError("Fair100 candidate counts are not exact.")
    for m in MODEL_ORDER:
        if cand.loc[cand["model"].eq(m),"sample_id"].nunique()!=args.expected_targets:
            raise ValueError(f"{m} does not contain {args.expected_targets} targets.")

    canon=pd.read_csv(args.canonical,dtype=str).fillna("")
    nc=resolve_native_columns(canon)
    canon=canon.rename(columns={
        nc["target"]:"sample_id",
        nc["heavy"]:"native_heavy_seq",
        nc["light"]:"native_light_seq"
    })
    canon["_vh"]=canon["native_heavy_seq"].map(norm_seq)
    canon["_vl"]=canon["native_light_seq"].map(norm_seq)

    pair=load_pair_scores(paired_path)
    vh2,_,_=load_chain_scores(vh2_path,"vh2",args.vh2_score_col or None)
    vl2,_,_=load_chain_scores(vl2_path,"vl2",args.vl2_score_col or None)

    # Pair scores map by exact original VH/VL pair.
    cand=cand.merge(pair,on=["_vh","_vl"],how="left",validate="many_to_one")
    canon=canon.merge(pair,on=["_vh","_vl"],how="left",validate="many_to_one")

    # Independent chain models map by chain sequence.
    cand=cand.merge(
        vh2.rename(columns={"_seq":"_vh"}),on="_vh",how="left",validate="many_to_one"
    )
    cand=cand.merge(
        vl2.rename(columns={"_seq":"_vl"}),on="_vl",how="left",validate="many_to_one"
    )
    canon=canon.merge(
        vh2.rename(columns={"_seq":"_vh"}),on="_vh",how="left",validate="many_to_one"
    )
    canon=canon.merge(
        vl2.rename(columns={"_seq":"_vl"}),on="_vl",how="left",validate="many_to_one"
    )

    return cand, canon

def aggregate_targets(cand):
    pieces=[]
    for metric in ALL_METRICS:
        g=(
            cand.groupby(["model","sample_id"])[metric]
            .agg(["mean","count"])
            .reset_index()
            .rename(columns={"mean":metric, "count":f"n_{metric}"})
        )
        pieces.append(g)
    out=pieces[0]
    for x in pieces[1:]:
        out=out.merge(x,on=["model","sample_id"],how="outer",validate="one_to_one")
    return out

def native_table(canon):
    keep=["sample_id"]+ALL_METRICS
    if canon["sample_id"].duplicated().any():
        # Canonical should be one row/target; if duplicated, require identical scores.
        for c in ALL_METRICS:
            if canon.groupby("sample_id")[c].nunique(dropna=False).max()>1:
                raise ValueError(f"Canonical duplicates disagree for {c}")
        canon=canon.drop_duplicates("sample_id")
    return canon[keep].copy()

def common_targets_for_metric(target, native, metric, min_valid, need_native):
    ncol=f"n_{metric}"
    pivot_n=target.pivot(index="sample_id",columns="model",values=ncol)
    good=(pivot_n.reindex(columns=MODEL_ORDER)>=min_valid).all(axis=1)
    ids=set(pivot_n.index[good])
    if need_native:
        nat_ok=set(native.loc[pd.to_numeric(native[metric],errors="coerce").notna(),"sample_id"])
        ids &= nat_ok
    return sorted(ids)

def summarize_metric(target, native, metric, min_valid, n_boot, seed, delta=False):
    ids=common_targets_for_metric(target,native,metric,min_valid,need_native=delta)
    if not ids:
        return [], [], []

    sub=target[target["sample_id"].isin(ids)].copy()
    if delta:
        nat=native[["sample_id",metric]].rename(columns={metric:"native_value"})
        sub=sub.merge(nat,on="sample_id",how="left",validate="many_to_one")
        value_col=f"delta_{metric}"
        sub[value_col]=sub[metric]-sub["native_value"]
    else:
        value_col=metric

    wide=sub.pivot(index="sample_id",columns="model",values=value_col).reindex(columns=MODEL_ORDER)
    if wide.isna().any().any():
        raise RuntimeError(f"Unexpected NaN after common-target filtering: {metric}, delta={delta}")

    metric_name=value_col
    summary=[]
    for m in MODEL_ORDER:
        mean,lo,hi=bootstrap_mean_ci(wide[m].values,n_boot=n_boot,seed=seed)
        summary.append({
            "metric":metric_name,"model":m,"n_common_targets":len(wide),
            "mean":mean,"ci95_low":lo,"ci95_high":hi,
            "median":float(np.median(wide[m].values)),
            "formatted":fmt(mean,lo,hi),
            "min_valid_candidates":min_valid,
        })

    pairwise=[]
    ref=wide["AbWeave"].values
    raw_ps=[]
    temp=[]
    for b in MODEL_ORDER:
        if b=="AbWeave": continue
        base=wide[b].values
        diff,lo,hi=paired_bootstrap_diff_ci(ref,base,n_boot=n_boot,seed=seed)
        p=safe_wilcoxon(ref,base)
        raw_ps.append(p)
        d=ref-base
        temp.append({
            "metric":metric_name,
            "higher_better":True,
            "reference":"AbWeave",
            "baseline":b,
            "raw_mean_difference_ref_minus_baseline":diff,
            "direction_aligned_advantage_ref":diff,
            "advantage_ci95_low":lo,
            "advantage_ci95_high":hi,
            "win_rate_ref_better":float(np.mean(d>0)),
            "tie_rate":float(np.mean(np.isclose(d,0))),
            "wilcoxon_p":p,
            "n_paired_targets":len(wide),
            "min_valid_candidates":min_valid,
        })
    adj=holm_adjust(raw_ps)
    for r,a in zip(temp,adj):
        r["holm_adjusted_p"]=a
    pairwise.extend(temp)

    values=wide.reset_index().melt(
        id_vars="sample_id",var_name="model",value_name=metric_name
    )
    return summary,pairwise,values

def sensitivity(target,native,thresholds,n_boot,seed):
    rows=[]
    key_metrics=["pAbNatiV_HL","VH2_nativeness","VL2_nativeness","pAbNatiV_Pairing"]
    for thr in thresholds:
        for metric in key_metrics:
            for delta in [False,True]:
                # Pairing delta is useful; all key metrics can be delta'd.
                s,_,_=summarize_metric(
                    target,native,metric,thr,
                    n_boot=min(n_boot,2000),seed=seed,delta=delta
                )
                for r in s:
                    rows.append({
                        "threshold":thr,
                        "metric":r["metric"],
                        "model":r["model"],
                        "n_common_targets":r["n_common_targets"],
                        "mean":r["mean"],
                        "ci95_low":r["ci95_low"],
                        "ci95_high":r["ci95_high"],
                    })
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--candidates",required=True)
    ap.add_argument("--canonical",required=True)
    ap.add_argument("--scores-root",required=True)
    ap.add_argument("--paired-csv",default="")
    ap.add_argument("--vh2-csv",default="")
    ap.add_argument("--vl2-csv",default="")
    ap.add_argument("--vh2-score-col",default="")
    ap.add_argument("--vl2-score-col",default="")
    ap.add_argument("--out-dir",required=True)
    ap.add_argument("--expected-targets",type=int,default=968)
    ap.add_argument("--expected-candidates",type=int,default=100)
    ap.add_argument("--min-valid",type=int,default=95)
    ap.add_argument("--n-bootstrap",type=int,default=10000)
    ap.add_argument("--seed",type=int,default=20260903)
    args=ap.parse_args()

    outdir=Path(args.out_dir)
    outdir.mkdir(parents=True,exist_ok=True)

    cand,canon=build_scored_tables(args)
    target=aggregate_targets(cand)
    native=native_table(canon)

    target.to_csv(outdir/"target_naturalness_metrics.csv",index=False)
    native.to_csv(outdir/"native_naturalness_metrics.csv",index=False)

    all_summary=[]
    all_pairwise=[]

    # Absolute and candidate-minus-native for every evaluator metric.
    for metric in ALL_METRICS:
        for delta in [False,True]:
            s,p,_=summarize_metric(
                target,native,metric,args.min_valid,
                args.n_bootstrap,args.seed,delta=delta
            )
            all_summary.extend(s)
            all_pairwise.extend(p)

    summary=pd.DataFrame(all_summary)
    pairwise=pd.DataFrame(all_pairwise)
    summary.to_csv(outdir/"naturalness_model_summary_long.csv",index=False)
    pairwise.to_csv(outdir/"naturalness_pairwise_vs_abweave.csv",index=False)

    # Main table: independent whole-pair + independent chain validation + pairing.
    main_metrics=[
        "pAbNatiV_HL",
        "delta_pAbNatiV_HL",
        "pAbNatiV_Pairing",
        "delta_pAbNatiV_Pairing",
        "VH2_nativeness",
        "delta_VH2_nativeness",
        "VL2_nativeness",
        "delta_VL2_nativeness",
    ]
    main=summary[summary["metric"].isin(main_metrics)].pivot(
        index="model",columns="metric",values="formatted"
    ).reindex(MODEL_ORDER)
    main.to_csv(outdir/"naturalness_main_table.csv")

    # CDR-specific table is especially important because only six CDRs were redesigned.
    cdr_metrics=[]
    for c in CDR_METRICS:
        cdr_metrics.extend([c,f"delta_{c}"])
    cdr=summary[summary["metric"].isin(cdr_metrics)].pivot(
        index="model",columns="metric",values="formatted"
    ).reindex(MODEL_ORDER)
    cdr.to_csv(outdir/"naturalness_cdr_table.csv")

    sens=sensitivity(
        target,native,[90,95,99,100],args.n_bootstrap,args.seed
    )
    sens.to_csv(outdir/"naturalness_sensitivity_thresholds.csv",index=False)

    print("\n=== NATURALNESS MAIN TABLE ===")
    print(main.to_string())
    print("\n=== CDR-SPECIFIC NATURALNESS TABLE ===")
    print(cdr.to_string())
    print("\n[OK] output:",outdir)
    print("[NOTE] Main statistical unit = target; duplicates were restored before target aggregation.")
    print(f"[NOTE] Main minimum valid candidates/model/target = {args.min_valid}/100.")

if __name__=="__main__":
    main()
