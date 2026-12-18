#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Normalize all Benchmark-A candidate outputs into one candidate-level CSV.

Supported sources:
  - AbWeave candidate CSV (schema auto-detected)
  - ProteinMPNN-Ab FASTA directory
  - ProteinMPNN-AbAg/complex FASTA directory
  - AntiBMPNN FASTA directory
  - AntiFold FASTA directory
  - DiffAb generated numbered PDBs
  - dyMEAN fair100 common CSV

Duplicates are intentionally preserved. No reranking, deduplication, filtering,
or model-native score selection is performed.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from benchmark_a_common import (
    AA20, CDR_ORDER, assign_heavy_light_from_parts, candidate_index_from_header,
    cdr_lengths_match, clean_seq, concat_cdrs, detect_column,
    extract_cdrs_from_hl, find_sample_id, framework_unchanged,
    is_aa20, parse_fasta, parse_pdb_chains, parts_from_raw_fasta_sequence,
    sequence_identity, split_all_cdr_sequence,
)


def target_lookup(canonical):
    return {str(r["sample_id"]): r for _, r in canonical.iterrows()}


def make_row(model, sid, idx, cdrs, target, source_file,
             heavy_seq="", light_seq="", candidate_id="", parse_note=""):
    cdrs = {k: clean_seq(cdrs.get(k, "")) for k in CDR_ORDER}
    all_cdr = concat_cdrs(cdrs)
    status = "ok"
    reasons = []
    if not cdr_lengths_match(cdrs, target):
        status = "invalid"
        reasons.append("cdr_length_mismatch")
    if not all(is_aa20(cdrs[c]) for c in CDR_ORDER):
        status = "invalid"
        reasons.append("non_AA20")
    fw = ""
    if heavy_seq and light_seq:
        fw = bool(framework_unchanged(heavy_seq, light_seq, target))

    return {
        "model": model,
        "sample_id": sid,
        "candidate_index": int(idx),
        "candidate_id": candidate_id or f"{sid}__{model}__{int(idx):03d}",
        "heavy_seq": clean_seq(heavy_seq) if heavy_seq else "",
        "light_seq": clean_seq(light_seq) if light_seq else "",
        **cdrs,
        "all_cdr_seq": all_cdr,
        "hcdr3_seq": cdrs["HCDR3"],
        "framework_unchanged": fw,
        "parse_status": status,
        "parse_note": ";".join(reasons + ([parse_note] if parse_note else [])),
        "source_file": str(source_file),
    }


def collect_fasta_dir(model, seq_dir, canonical, extension_patterns=("*.fa","*.fasta")):
    lookup = target_lookup(canonical)
    sids = list(lookup)
    files = []
    for pat in extension_patterns:
        files.extend(Path(seq_dir).glob(pat))
    files = sorted(set(files))
    rows, issues = [], []

    for fp in files:
        records = parse_fasta(fp)
        if not records:
            issues.append({"model":model,"source":str(fp),"issue":"empty_fasta"})
            continue

        sid = find_sample_id(fp.name, sids)
        if sid is None:
            sid = find_sample_id(records[0][0].split(",")[0], sids)
        if sid is None:
            issues.append({"model":model,"source":str(fp),"issue":"cannot_map_sample_id"})
            continue

        target = lookup[sid]
        candidate_records = [(h, raw) for h, _, raw in records if re.search(r"\bsample\s*=", h, re.I)]
        if not candidate_records:
            # Standard model FASTAs put native first, candidates after.
            candidate_records = [(h, raw) for h, _, raw in records[1:]]

        for fallback, (header, raw) in enumerate(candidate_records, start=1):
            idx = candidate_index_from_header(header, fallback)
            parts = parts_from_raw_fasta_sequence(raw)
            try:
                hseq, lseq = assign_heavy_light_from_parts(
                    parts, target["native_heavy_seq"], target["native_light_seq"]
                )
                cdrs = extract_cdrs_from_hl(hseq, lseq, target)
                rows.append(make_row(
                    model, sid, idx, cdrs, target, fp,
                    heavy_seq=hseq, light_seq=lseq,
                    candidate_id=f"{sid}__{model}__{idx:03d}",
                ))
            except Exception as e:
                issues.append({
                    "model": model, "sample_id": sid, "source": str(fp),
                    "candidate_index": idx, "issue": f"parse_candidate:{type(e).__name__}:{e}"
                })
    return rows, issues


def find_best_diffab_dir(sample_out: Path):
    best = None
    for d in sample_out.rglob("*"):
        if not d.is_dir():
            continue
        pdbs = sorted(
            p for p in d.glob("*.pdb")
            if re.fullmatch(r"\d{4}\.pdb", p.name)
        )
        if pdbs and (best is None or len(pdbs) > len(best[1])):
            best = (d, pdbs)
    return best


def collect_diffab(root, canonical, model="DiffAb"):
    lookup = target_lookup(canonical)
    rows, issues = [], []
    for sid, target in lookup.items():
        sample_out = Path(root) / sid
        best = find_best_diffab_dir(sample_out) if sample_out.exists() else None
        if best is None:
            issues.append({"model":model,"sample_id":sid,"source":str(sample_out),"issue":"no_numbered_pdb_dir"})
            continue
        result_dir, pdbs = best
        for fp in pdbs:
            idx = int(fp.stem) + 1
            try:
                chains = parse_pdb_chains(fp, keep_positions=False)
                hseq, lseq = assign_heavy_light_from_parts(
                    list(chains.values()),
                    target["native_heavy_seq"], target["native_light_seq"]
                )
                cdrs = extract_cdrs_from_hl(hseq, lseq, target)
                rows.append(make_row(
                    model, sid, idx, cdrs, target, fp,
                    heavy_seq=hseq, light_seq=lseq,
                    candidate_id=f"{sid}__{model}__{idx:03d}",
                    parse_note=f"diffab_result_dir={result_dir}",
                ))
            except Exception as e:
                issues.append({
                    "model":model,"sample_id":sid,"source":str(fp),
                    "candidate_index":idx,"issue":f"parse_pdb:{type(e).__name__}:{e}"
                })
    return rows, issues


CDR_ALIASES = {
    "HCDR1": ["HCDR1","H_CDR1","H1","cdr_h1","hcdr1","heavy_cdr1","candidate_HCDR1"],
    "HCDR2": ["HCDR2","H_CDR2","H2","cdr_h2","hcdr2","heavy_cdr2","candidate_HCDR2"],
    "HCDR3": ["HCDR3","H_CDR3","H3","cdr_h3","hcdr3","heavy_cdr3","candidate_HCDR3"],
    "LCDR1": ["LCDR1","L_CDR1","L1","cdr_l1","lcdr1","light_cdr1","candidate_LCDR1"],
    "LCDR2": ["LCDR2","L_CDR2","L2","cdr_l2","lcdr2","light_cdr2","candidate_LCDR2"],
    "LCDR3": ["LCDR3","L_CDR3","L3","cdr_l3","lcdr3","light_cdr3","candidate_LCDR3"],
}


def collect_candidate_csv(path, canonical, model, strict_dymean=False):
    df = pd.read_csv(path, dtype=str).fillna("")
    lookup = target_lookup(canonical)

    sid_col = detect_column(df, ["sample_id","target_id","complex_id","name"], required=True)
    h_col = detect_column(df, ["heavy_seq","candidate_heavy_seq","generated_heavy_seq","H_seq","hseq"])
    l_col = detect_column(df, ["light_seq","candidate_light_seq","generated_light_seq","L_seq","lseq"])
    all_col = detect_column(df, [
        "candidate_seq","all_cdr_seq","cdr_seq","design_seq","designed_seq",
        "generated_seq","pred_seq","target_design_seq"
    ])
    idx_col = detect_column(df, [
        "draw_id","candidate_index","sample_index","sample_idx","design_idx","rank"
    ])
    id_col = detect_column(df, ["candidate_id","design_id","sequence_id"])

    cdr_cols = {cdr: detect_column(df, aliases) for cdr, aliases in CDR_ALIASES.items()}
    has_all_cdr_cols = all(cdr_cols.values())

    if strict_dymean:
        for c in ["sample_id","candidate_seq","heavy_seq","light_seq",
                  "HCDR1","HCDR2","HCDR3","LCDR1","LCDR2","LCDR3"]:
            if c not in df.columns:
                raise ValueError(f"dyMEAN CSV missing expected column {c}")

    rows, issues = [], []
    counters = {}

    for ridx, r in df.iterrows():
        sid = str(r[sid_col]).strip()
        if sid not in lookup:
            issues.append({"model":model,"row":ridx,"sample_id":sid,"source":str(path),"issue":"sample_id_not_in_canonical"})
            continue
        target = lookup[sid]

        counters[sid] = counters.get(sid, 0) + 1
        if idx_col:
            try:
                rawidx = int(float(str(r[idx_col])))
                # dyMEAN draw_id is zero-based; other candidate indices are often one-based.
                idx = rawidx + 1 if str(idx_col).lower() == "draw_id" else rawidx
                if idx <= 0:
                    idx = counters[sid]
            except Exception:
                idx = counters[sid]
        else:
            idx = counters[sid]

        try:
            hseq = clean_seq(r[h_col]) if h_col else ""
            lseq = clean_seq(r[l_col]) if l_col else ""

            if has_all_cdr_cols:
                cdrs = {cdr: clean_seq(r[col]) for cdr, col in cdr_cols.items()}
            elif hseq and lseq:
                cdrs = extract_cdrs_from_hl(hseq, lseq, target)
            elif all_col:
                cdrs = split_all_cdr_sequence(r[all_col], target)
            else:
                raise ValueError(
                    "No usable sequence schema. Need six CDR columns, H/L full sequences, "
                    f"or an all-CDR candidate column. columns={list(df.columns)}"
                )

            cid = str(r[id_col]).strip() if id_col else f"{sid}__{model}__{idx:03d}"
            rows.append(make_row(
                model, sid, idx, cdrs, target, path,
                heavy_seq=hseq, light_seq=lseq, candidate_id=cid,
            ))
        except Exception as e:
            issues.append({
                "model":model,"row":ridx,"sample_id":sid,"source":str(path),
                "candidate_index":idx,"issue":f"parse_csv:{type(e).__name__}:{e}",
                "available_columns":"|".join(map(str, df.columns)),
            })
    return rows, issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canonical", required=True)
    ap.add_argument("--abweave-csv", required=True)
    ap.add_argument("--proteinmpnn-ab-seqs", required=True)
    ap.add_argument("--proteinmpnn-abag-seqs", required=True)
    ap.add_argument("--antibmpnn-seqs", required=True)
    ap.add_argument("--antifold-dir", required=True)
    ap.add_argument("--diffab-dir", required=True)
    ap.add_argument("--dymean-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--audit-out", required=True)
    ap.add_argument("--issues-out", required=True)
    ap.add_argument("--expected-targets", type=int, default=969)
    ap.add_argument("--expected-candidates", type=int, default=100)
    args = ap.parse_args()

    canonical = pd.read_csv(args.canonical, dtype=str).fillna("")
    if len(canonical) != args.expected_targets:
        raise ValueError(f"canonical rows={len(canonical)}, expected={args.expected_targets}")

    all_rows, all_issues = [], []

    sources = [
        ("AbWeave", lambda: collect_candidate_csv(args.abweave_csv, canonical, "AbWeave")),
        ("ProteinMPNN-Ab", lambda: collect_fasta_dir("ProteinMPNN-Ab", args.proteinmpnn_ab_seqs, canonical)),
        ("ProteinMPNN-AbAg", lambda: collect_fasta_dir("ProteinMPNN-AbAg", args.proteinmpnn_abag_seqs, canonical)),
        ("AntiBMPNN", lambda: collect_fasta_dir("AntiBMPNN", args.antibmpnn_seqs, canonical)),
        ("AntiFold", lambda: collect_fasta_dir("AntiFold", args.antifold_dir, canonical, ("*.fasta",))),
        ("DiffAb", lambda: collect_diffab(args.diffab_dir, canonical, "DiffAb")),
        ("dyMEAN", lambda: collect_candidate_csv(args.dymean_csv, canonical, "dyMEAN", strict_dymean=True)),
    ]

    for name, fn in sources:
        print(f"[COLLECT] {name}", flush=True)
        rows, issues = fn()
        all_rows.extend(rows)
        all_issues.extend(issues)
        print(f"          rows={len(rows)} issues={len(issues)}", flush=True)

    outdf = pd.DataFrame(all_rows)
    if len(outdf):
        order_map = {sid:i for i, sid in enumerate(canonical["sample_id"].astype(str))}
        outdf["_target_order"] = outdf["sample_id"].map(order_map)
        outdf = outdf.sort_values(["model","_target_order","candidate_index"]).drop(columns="_target_order")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    outdf.to_csv(args.out, index=False)

    issues_df = pd.DataFrame(all_issues)
    issues_df.to_csv(args.issues_out, index=False)

    audit_rows = []
    models = [x[0] for x in sources]
    for model in models:
        mdf = outdf[outdf["model"] == model] if len(outdf) else pd.DataFrame()
        for sid in canonical["sample_id"].astype(str):
            g = mdf[mdf["sample_id"] == sid] if len(mdf) else pd.DataFrame()
            audit_rows.append({
                "model": model,
                "sample_id": sid,
                "n_candidates": len(g),
                "n_parse_ok": int((g["parse_status"] == "ok").sum()) if len(g) else 0,
                "n_unique_candidate_index": int(g["candidate_index"].nunique()) if len(g) else 0,
                "n_unique_all_cdr_seq": int(g["all_cdr_seq"].nunique()) if len(g) else 0,
                "complete_100": bool(
                    len(g) == args.expected_candidates
                    and (g["parse_status"] == "ok").all()
                    and g["candidate_index"].nunique() == args.expected_candidates
                ) if len(g) else False,
            })
    audit = pd.DataFrame(audit_rows)
    audit.to_csv(args.audit_out, index=False)

    summary = audit.groupby("model").agg(
        targets=("sample_id","size"),
        complete_targets=("complete_100","sum"),
        min_candidates=("n_candidates","min"),
        max_candidates=("n_candidates","max"),
        total_candidates=("n_candidates","sum"),
        total_parse_ok=("n_parse_ok","sum"),
    )
    print("\n=== COLLECTION AUDIT ===")
    print(summary.to_string())

    bad = audit[~audit["complete_100"]]
    if len(bad):
        bad_path = Path(args.audit_out).with_name("candidate_collection_incomplete.csv")
        bad.to_csv(bad_path, index=False)
        raise SystemExit(
            f"STOP: {len(bad)} model-target groups are not exactly "
            f"{args.expected_candidates} valid candidates. See {bad_path} and {args.issues_out}"
        )

    print(f"\n[OK] unified candidates: {args.out}")
    print(f"[OK] total rows        : {len(outdf)}")
    print(f"[OK] expected          : {len(models)*args.expected_targets*args.expected_candidates}")


if __name__ == "__main__":
    main()
