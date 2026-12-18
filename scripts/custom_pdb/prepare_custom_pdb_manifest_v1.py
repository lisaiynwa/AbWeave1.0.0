#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare a small custom paired-Fv antibody-antigen PDB manifest for XAbGen inference.

Input CSV minimum columns:
    sample_id,pdb_path,rep_heavy_chain,rep_light_chain,antigen_chains

Optional:
    pdb_id,heavy_seq,light_seq

If heavy_seq/light_seq are blank, sequences are extracted directly from ATOM/HETATM
records in the supplied PDB file. `antigen_chains` should be semicolon-separated,
e.g. A or A;B.

All rows are written as split=test, source_database=custom, antibody_format=paired_fv.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

AA3 = {
    "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G",
    "HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S",
    "THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M","SEC":"X","PYL":"X",
    "SEP":"S","TPO":"T","PTR":"Y","CSO":"C","CSD":"C","CME":"C","KCX":"K","MLY":"K",
    "M3L":"K","HYP":"P",
}
AA20 = set("ACDEFGHIKLMNPQRSTVWY")


def clean(x) -> str:
    if x is None:
        return ""
    s = str(x).strip()
    return "" if s.lower() in {"", "nan", "none", "null"} else s


def pdb_chain_sequence(path: Path, chain_id: str) -> Tuple[str, int]:
    """
    Extract residue sequence from a PDB file in coordinate order.
    Unique residues are keyed by (chain, resseq, icode). Non-amino-acid residues
    are ignored. Modified amino acids in AA3 are normalized.
    """
    residues: List[Tuple[Tuple[str, str], str]] = []
    seen = set()
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
                continue
            if len(line) < 27:
                continue
            chain = line[21:22].strip()
            if chain != chain_id:
                continue
            resname = line[17:20].strip().upper()
            aa = AA3.get(resname)
            if aa is None:
                continue
            resseq = line[22:26].strip()
            icode = line[26:27].strip()
            key = (resseq, icode)
            if key in seen:
                continue
            seen.add(key)
            residues.append((key, aa))
    seq = "".join(aa for _, aa in residues)
    return seq, len(residues)


def validate_seq(seq: str, label: str, allow_x: bool = False) -> None:
    if not seq:
        raise ValueError(f"{label} sequence is empty")
    allowed = AA20 | ({"X"} if allow_x else set())
    bad = sorted(set(seq) - allowed)
    if bad:
        raise ValueError(f"{label} contains non-canonical residues: {bad}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True, type=Path)
    ap.add_argument("--out_csv", required=True, type=Path)
    ap.add_argument("--allow_x", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.input_csv, dtype=str, keep_default_na=False, low_memory=False)
    required = {"sample_id","pdb_path","rep_heavy_chain","rep_light_chain","antigen_chains"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df.empty:
        raise ValueError("Input CSV is empty")

    rows = []
    for i, r in df.iterrows():
        sid = clean(r.get("sample_id"))
        path = Path(clean(r.get("pdb_path"))).expanduser().resolve()
        h = clean(r.get("rep_heavy_chain"))
        l = clean(r.get("rep_light_chain"))
        ag = clean(r.get("antigen_chains"))
        if not sid or not path.is_file() or not h or not l or not ag:
            raise ValueError(
                f"row {i+2}: require valid sample_id,pdb_path,rep_heavy_chain,"
                "rep_light_chain,antigen_chains"
            )
        if h == l:
            raise ValueError(f"row {i+2}: heavy and light chain IDs are identical")

        heavy_seq = re.sub(r"[^A-Za-z]", "", clean(r.get("heavy_seq"))).upper()
        light_seq = re.sub(r"[^A-Za-z]", "", clean(r.get("light_seq"))).upper()
        if not heavy_seq:
            heavy_seq, _ = pdb_chain_sequence(path, h)
        if not light_seq:
            light_seq, _ = pdb_chain_sequence(path, l)
        validate_seq(heavy_seq, f"{sid}/heavy", allow_x=args.allow_x)
        validate_seq(light_seq, f"{sid}/light", allow_x=args.allow_x)

        pdb_id = clean(r.get("pdb_id")) or path.stem
        row = dict(r)
        row.update({
            "sample_id": sid,
            "entry": sid,
            "pdb_id": pdb_id.lower(),
            "PDB_ID": pdb_id.lower(),
            "pdb_path": str(path),
            "source": "custom",
            "source_database": "custom",
            "split": "test",
            "official_split": "test",
            "antibody_format": "paired_fv",
            "heavy_seq": heavy_seq,
            "light_seq": light_seq,
            "rep_heavy_chain": h,
            "rep_light_chain": l,
            "antigen_chains": ag,
        })
        rows.append(row)

    out = pd.DataFrame(rows)
    if out["sample_id"].duplicated().any():
        raise ValueError("sample_id must be unique")
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(out[[
        "sample_id","pdb_path","rep_heavy_chain","rep_light_chain",
        "antigen_chains","heavy_seq","light_seq","split"
    ]].to_string(index=False))
    print(f"[DONE] custom manifest: {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
