#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare deduplicated candidate + native VH/VL pairs for external AbNatiV scoring.

The script does NOT change fair100 statistics. It only avoids rescoring identical
VH/VL pairs and creates a mapping for restoring scores to every candidate.
"""

import argparse
from pathlib import Path
import pandas as pd

def clean(x):
    return "".join(a for a in str(x).upper() if a in set("ACDEFGHIKLMNPQRSTVWY"))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--candidates",required=True)
    ap.add_argument("--canonical",required=True)
    ap.add_argument("--out-dir",required=True)
    args=ap.parse_args()

    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    c=pd.read_csv(args.candidates,dtype=str).fillna("")
    n=pd.read_csv(args.canonical,dtype=str).fillna("")

    c2=c[["model","sample_id","candidate_index","heavy_seq","light_seq"]].copy()
    c2["kind"]="candidate"
    c2["heavy_seq"]=c2["heavy_seq"].map(clean)
    c2["light_seq"]=c2["light_seq"].map(clean)

    n2=n[["sample_id","native_heavy_seq","native_light_seq"]].copy()
    n2["model"]="native"
    n2["candidate_index"]="native"
    n2["kind"]="native"
    n2=n2.rename(columns={"native_heavy_seq":"heavy_seq","native_light_seq":"light_seq"})
    n2["heavy_seq"]=n2["heavy_seq"].map(clean)
    n2["light_seq"]=n2["light_seq"].map(clean)

    allx=pd.concat([c2,n2],ignore_index=True)
    allx["pair_key"]=allx["heavy_seq"]+"||"+allx["light_seq"]

    unique=allx[["pair_key","heavy_seq","light_seq"]].drop_duplicates("pair_key").reset_index(drop=True)
    unique["abnativ_id"]=[f"abn_{i:08d}" for i in range(len(unique))]

    # Generic paired CSV; adapt column names to the installed AbNatiV CLI if needed.
    unique[["abnativ_id","heavy_seq","light_seq"]].to_csv(
        out/"abnativ_unique_pairs.csv",index=False
    )

    mapping=allx.merge(unique[["pair_key","abnativ_id"]],on="pair_key",how="left",validate="many_to_one")
    mapping.to_csv(out/"abnativ_mapping_all_rows.csv",index=False)

    # Also write individual FASTAs, useful for tools that score VH and VL separately.
    with open(out/"abnativ_unique_VH.fasta","w") as fh:
        for _,r in unique.iterrows():
            fh.write(f">{r['abnativ_id']}\n{r['heavy_seq']}\n")
    with open(out/"abnativ_unique_VL.fasta","w") as fh:
        for _,r in unique.iterrows():
            fh.write(f">{r['abnativ_id']}\n{r['light_seq']}\n")

    print(f"[OK] fair100 candidate rows : {len(c)}")
    print(f"[OK] native target rows     : {len(n)}")
    print(f"[OK] unique VH/VL pairs     : {len(unique)}")
    print(f"[OK] {out}")

if __name__=="__main__":
    main()
