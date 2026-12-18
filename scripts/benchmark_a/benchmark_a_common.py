#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Iterable

AA20 = set("ACDEFGHIKLMNPQRSTVWY")
AA3_TO_1 = {
    "ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E",
    "GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F",
    "PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V",
    "MSE":"M","SEC":"U","PYL":"O",
}
CDR_ORDER = ["HCDR1","HCDR2","HCDR3","LCDR1","LCDR2","LCDR3"]


def clean_seq(x) -> str:
    s = re.sub(r"[^A-Za-z]", "", str(x)).upper()
    return s


def is_aa20(s: str) -> bool:
    return bool(s) and set(s).issubset(AA20)


def parse_index_list(x) -> list[int]:
    if x is None:
        return []
    s = str(x).strip()
    if not s:
        return []
    return [int(v) for v in s.split(";") if str(v).strip()]


def sequence_identity(a: str, b: str) -> float:
    a, b = clean_seq(a), clean_seq(b)
    if not a or not b:
        return -1.0
    if len(a) != len(b):
        # Strongly discourage mismatched chain lengths.
        m = min(len(a), len(b))
        if m == 0:
            return -1.0
        matches = sum(x == y for x, y in zip(a[:m], b[:m]))
        return matches / max(len(a), len(b)) - 1.0
    return sum(x == y for x, y in zip(a, b)) / len(a)


def parse_pdb_chains(pdb_path: Path, keep_positions: bool = False):
    """Parse standard amino-acid residues from ATOM/HETATM records.

    Returns dict chain -> sequence, or chain -> list[(resseq, icode, aa)].
    Residue order follows first occurrence in the PDB.
    """
    chains = {}
    seen = {}
    with Path(pdb_path).open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            rec = line[:6].strip()
            if rec not in {"ATOM", "HETATM"} or len(line) < 27:
                continue
            altloc = line[16:17]
            if altloc not in {" ", "A", ""}:
                continue
            resname = line[17:20].strip().upper()
            if resname not in AA3_TO_1:
                continue
            aa = AA3_TO_1[resname]
            if aa not in AA20:
                continue
            chain = line[21:22].strip()
            if not chain:
                chain = "_"
            try:
                resseq = int(line[22:26])
            except ValueError:
                continue
            icode = line[26:27].strip()
            key = (resseq, icode)
            seen.setdefault(chain, set())
            if key in seen[chain]:
                continue
            seen[chain].add(key)
            chains.setdefault(chain, []).append((resseq, icode, aa))

    if keep_positions:
        return chains
    return {c: "".join(x[2] for x in recs) for c, recs in chains.items()}


def assign_heavy_light_from_parts(parts: list[str], native_h: str, native_l: str):
    """Assign candidate chain sequence parts to H and L by native similarity.

    Robust to H/L ordering and to extra antigen chains.
    """
    parts = [clean_seq(x) for x in parts if clean_seq(x)]
    native_h, native_l = clean_seq(native_h), clean_seq(native_l)

    # One concatenated H+L string.
    if len(parts) == 1 and len(parts[0]) == len(native_h) + len(native_l):
        s = parts[0]
        cand1 = (s[:len(native_h)], s[len(native_h):])
        cand2 = (s[:len(native_l)], s[len(native_l):])
        score1 = sequence_identity(cand1[0], native_h) + sequence_identity(cand1[1], native_l)
        score2 = sequence_identity(cand2[1], native_h) + sequence_identity(cand2[0], native_l)
        return cand1 if score1 >= score2 else (cand2[1], cand2[0])

    if len(parts) < 2:
        raise ValueError(f"Need at least two chain sequences; got lengths={[len(x) for x in parts]}")

    best = None
    for i, h in enumerate(parts):
        for j, l in enumerate(parts):
            if i == j:
                continue
            score = sequence_identity(h, native_h) + sequence_identity(l, native_l)
            if len(h) == len(native_h):
                score += 0.25
            if len(l) == len(native_l):
                score += 0.25
            if best is None or score > best[0]:
                best = (score, h, l)

    if best is None:
        raise ValueError("Could not assign H/L")
    _, h, l = best
    return h, l


def extract_cdrs_from_hl(hseq: str, lseq: str, target_row) -> dict[str, str]:
    hseq, lseq = clean_seq(hseq), clean_seq(lseq)
    out = {}
    for cdr in CDR_ORDER:
        idx = parse_index_list(target_row[f"{cdr}_indices0"])
        seq = hseq if cdr.startswith("H") else lseq
        if not idx:
            raise ValueError(f"{cdr}: no canonical indices")
        if max(idx) >= len(seq):
            raise ValueError(
                f"{cdr}: canonical index max={max(idx)} exceeds candidate length={len(seq)}"
            )
        out[cdr] = "".join(seq[i] for i in idx)
    return out


def split_all_cdr_sequence(seq: str, target_row) -> dict[str, str]:
    seq = clean_seq(seq)
    out = {}
    pos = 0
    for cdr in CDR_ORDER:
        n = int(target_row[f"{cdr}_len"])
        out[cdr] = seq[pos:pos+n]
        pos += n
    if pos != len(seq):
        raise ValueError(f"all-CDR candidate length={len(seq)} but canonical length={pos}")
    return out


def concat_cdrs(cdrs: dict[str, str]) -> str:
    return "".join(cdrs[x] for x in CDR_ORDER)


def parse_fasta(path: Path):
    records = []
    header = None
    seq_chunks = []
    with Path(path).open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, clean_seq("".join(seq_chunks).replace("/", "")),
                                    "".join(seq_chunks)))
                header = line[1:].strip()
                seq_chunks = []
            else:
                seq_chunks.append(line.strip())
    if header is not None:
        records.append((header, clean_seq("".join(seq_chunks).replace("/", "")),
                        "".join(seq_chunks)))
    return records


def candidate_index_from_header(header: str, fallback: int) -> int:
    m = re.search(r"\bsample\s*=\s*(\d+)\b", header, re.I)
    if m:
        return int(m.group(1))
    return fallback


def parts_from_raw_fasta_sequence(raw_seq: str) -> list[str]:
    return [clean_seq(x) for x in str(raw_seq).split("/") if clean_seq(x)]


def find_sample_id(text: str, sample_ids: Iterable[str]) -> str | None:
    text = str(text)
    # Exact prefix is preferred; longest IDs first prevents prefix collisions.
    for sid in sorted(sample_ids, key=len, reverse=True):
        if text.startswith(sid) or sid in text:
            return sid
    return None


def detect_column(df, aliases, required=False):
    lower = {str(c).lower(): c for c in df.columns}
    for a in aliases:
        if a.lower() in lower:
            return lower[a.lower()]
    if required:
        raise ValueError(
            f"Could not detect any of columns {aliases}; available={list(df.columns)}"
        )
    return None


def framework_unchanged(hseq: str, lseq: str, target_row):
    hseq, lseq = clean_seq(hseq), clean_seq(lseq)
    native_h = clean_seq(target_row["native_heavy_seq"])
    native_l = clean_seq(target_row["native_light_seq"])
    if len(hseq) != len(native_h) or len(lseq) != len(native_l):
        return False

    h_design = set()
    l_design = set()
    for cdr in CDR_ORDER:
        idx = set(parse_index_list(target_row[f"{cdr}_indices0"]))
        if cdr.startswith("H"):
            h_design |= idx
        else:
            l_design |= idx

    for i, (a, b) in enumerate(zip(native_h, hseq)):
        if i not in h_design and a != b:
            return False
    for i, (a, b) in enumerate(zip(native_l, lseq)):
        if i not in l_design and a != b:
            return False
    return True


def cdr_lengths_match(cdrs: dict[str, str], target_row) -> bool:
    return all(len(cdrs[c]) == int(target_row[f"{c}_len"]) for c in CDR_ORDER)
