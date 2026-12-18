#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--summary",required=True); ap.add_argument("--targets",required=True)
    ap.add_argument("--variant",required=True); ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--out",required=True); a=ap.parse_args()
    s=pd.read_csv(a.summary,dtype=str); t=pd.read_csv(a.targets,dtype=str)
    assert len(s)==9500 and s.sample_id.nunique()==950
    assert len(t)==950 and t.sample_id.nunique()==950
    cols=["sample_id","reference_pdb","heavy_chain","light_chain","antigen_chains"]
    d=s.merge(t[cols],on="sample_id",how="left",validate="many_to_one")
    if d.reference_pdb.isna().any(): raise SystemExit("STOP: unmatched target")
    d["model"]="AbWeave"; d["variant"]=a.variant; d["seed"]=a.seed
    d["candidate_index"]=pd.to_numeric(d["candidate_id"],errors="raise").astype(int)
    d["native_pdb"]=d["raw_pdb"]
    d["pred_heavy_chain"]=d["heavy_chain"]; d["pred_light_chain"]=d["light_chain"]; d["pred_antigen_chains"]=d["antigen_chains"]
    d["reference_heavy_chain"]=d["heavy_chain"]; d["reference_light_chain"]=d["light_chain"]; d["reference_antigen_chains"]=d["antigen_chains"]
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); d.to_csv(out,index=False)
    print(f"[PASS] native manifest rows={len(d)} -> {out}")
if __name__=="__main__": main()
