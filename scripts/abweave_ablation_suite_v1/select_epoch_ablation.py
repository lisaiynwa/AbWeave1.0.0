#!/usr/bin/env python3
"""
Common validation-only selector used for every ablation variant.

Frozen rule:
  0.50*minmax(val_cdr_acc)
- 0.40*minmax(val_bb_ca_l1)
- 0.10*minmax(val_delta)
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np, pandas as pd

REQ=["epoch","val_cdr_acc","val_bb_ca_l1","val_delta"]

def mm(s):
    x=pd.to_numeric(s,errors="coerce").astype(float)
    if x.notna().sum()==0: raise ValueError("all non-finite")
    lo,hi=np.nanmin(x),np.nanmax(x)
    if abs(hi-lo)<1e-12:
        return pd.Series(np.zeros(len(x)),index=x.index)
    return (x-lo)/(hi-lo)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--metrics-csv",required=True)
    ap.add_argument("--checkpoint-dir",required=True)
    ap.add_argument("--out-dir",required=True)
    a=ap.parse_args()
    d=pd.read_csv(a.metrics_csv)
    miss=[c for c in REQ if c not in d]
    if miss: raise SystemExit(f"STOP: selector missing {miss}")
    for c in REQ:
        if pd.to_numeric(d[c],errors="coerce").notna().sum()!=len(d):
            raise SystemExit(f"STOP: non-finite values in {c}")
    d=d.sort_values("epoch").reset_index(drop=True)
    d["sel_cdr"]=0.50*mm(d["val_cdr_acc"])
    d["sel_bb"]=-0.40*mm(d["val_bb_ca_l1"])
    d["sel_delta"]=-0.10*mm(d["val_delta"])
    d["ablation_selection_score"]=d.sel_cdr+d.sel_bb+d.sel_delta
    b=d.sort_values(["ablation_selection_score","epoch"],ascending=[False,True],kind="stable").iloc[0]
    ep=int(b.epoch)
    ck=Path(a.checkpoint_dir)/f"epoch_{ep:03d}.pt"
    if not ck.is_file(): raise SystemExit(f"STOP: selected checkpoint missing: {ck}")
    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    d.to_csv(out/"selection_table.csv",index=False)
    (out/"selected_checkpoint.txt").write_text(str(ck.resolve())+"\n")
    payload={
        "selected_epoch":ep,
        "selected_checkpoint":str(ck.resolve()),
        "score":float(b.ablation_selection_score),
        "rule":"0.50*minmax(val_cdr_acc)-0.40*minmax(val_bb_ca_l1)-0.10*minmax(val_delta)",
        "validation_only":True,
        "test_metrics_used":False,
        "oas_metrics_used":False,
        "thera_metrics_used":False,
        "dev4_metrics_used":False,
    }
    (out/"selection.json").write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(payload,indent=2))
if __name__=="__main__": main()
