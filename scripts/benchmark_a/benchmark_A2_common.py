#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import math
import re
import numpy as np
import pandas as pd

AA20 = set("ACDEFGHIKLMNPQRSTVWY")
CDRS = ("HCDR1","HCDR2","HCDR3","LCDR1","LCDR2","LCDR3")

PKA = {
    "n_term": 8.0, "c_term": 3.1,
    "D": 3.9, "E": 4.2, "C": 8.3, "Y": 10.1,
    "H": 6.0, "K": 10.5, "R": 12.5,
}

# Kyte-Doolittle hydropathy.
KD = {
    "I":4.5, "V":4.2, "L":3.8, "F":2.8, "C":2.5,
    "M":1.9, "A":1.8, "G":-0.4, "T":-0.7, "S":-0.8,
    "W":-0.9, "Y":-1.3, "P":-1.6, "H":-3.2, "E":-3.5,
    "Q":-3.5, "D":-3.5, "N":-3.5, "K":-3.9, "R":-4.5,
}

HYDROPHOBIC = set("AVILMFWY")
POSITIVE = set("KR")
NEGATIVE = set("DE")


def clean_seq(x) -> str:
    return "".join(a for a in str(x).upper() if a in AA20)


def net_charge(seq: str, ph: float = 7.4, include_termini: bool = True) -> float:
    seq = clean_seq(seq)
    if not seq:
        return np.nan
    q = 0.0
    if include_termini:
        q += 1.0 / (1.0 + 10.0 ** (ph - PKA["n_term"]))
        q -= 1.0 / (1.0 + 10.0 ** (PKA["c_term"] - ph))
    for aa in seq:
        if aa in {"K","R","H"}:
            q += 1.0 / (1.0 + 10.0 ** (ph - PKA[aa]))
        elif aa in {"D","E","C","Y"}:
            q -= 1.0 / (1.0 + 10.0 ** (PKA[aa] - ph))
    return float(q)


def fv_net_charge(heavy: str, light: str, ph: float = 7.4) -> float:
    qh = net_charge(heavy, ph)
    ql = net_charge(light, ph)
    return float(qh + ql) if np.isfinite(qh) and np.isfinite(ql) else np.nan


def estimate_fv_pi(heavy: str, light: str, lo: float = 2.0, hi: float = 12.0,
                   n_iter: int = 80) -> float:
    """Approximate pI by solving Q_H(pH)+Q_L(pH)=0."""
    heavy, light = clean_seq(heavy), clean_seq(light)
    if not heavy or not light:
        return np.nan
    f_lo = net_charge(heavy, lo) + net_charge(light, lo)
    f_hi = net_charge(heavy, hi) + net_charge(light, hi)
    if not np.isfinite(f_lo) or not np.isfinite(f_hi):
        return np.nan
    if f_lo * f_hi > 0:
        return np.nan
    for _ in range(n_iter):
        mid = 0.5*(lo+hi)
        f_mid = net_charge(heavy, mid) + net_charge(light, mid)
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return float(0.5*(lo+hi))


def cdr_concat(row) -> str:
    return "".join(clean_seq(row[c]) for c in CDRS)


def hcdr3(row) -> str:
    return clean_seq(row["HCDR3"])


def mean_hydropathy(seq: str) -> float:
    seq = clean_seq(seq)
    if not seq:
        return np.nan
    return float(np.mean([KD[a] for a in seq]))


def hydrophobic_fraction(seq: str) -> float:
    seq = clean_seq(seq)
    if not seq:
        return np.nan
    return float(sum(a in HYDROPHOBIC for a in seq) / len(seq))


def charge_fractions(seq: str):
    seq = clean_seq(seq)
    if not seq:
        return np.nan, np.nan, np.nan
    pos = sum(a in POSITIVE for a in seq)/len(seq)
    neg = sum(a in NEGATIVE for a in seq)/len(seq)
    return float(pos), float(neg), float(pos-neg)


def hisum(seq: str) -> float:
    """Matches current XAbGen dev4 implementation: sum positive KD terms."""
    seq = clean_seq(seq)
    if not seq:
        return np.nan
    return float(sum(max(KD[a], 0.0) for a in seq))


def longest_hydrophobic_run(seq: str) -> int:
    seq = clean_seq(seq)
    best = cur = 0
    for a in seq:
        if a in HYDROPHOBIC:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return int(best)


def motif_counts(seq: str):
    """Heuristic sequence-liability motifs.

    These are sequence-only flags, not experimental measurements.
    """
    s = clean_seq(seq)
    # N-X-S/T, X != P
    n_gly = sum(1 for i in range(len(s)-2)
                if s[i]=="N" and s[i+1]!="P" and s[i+2] in {"S","T"})

    # Conservative hotspot motif proxies.
    deamid = sum(s.count(x) for x in ("NG","NS","NT","NN"))
    isom = sum(s.count(x) for x in ("DG","DS","DT"))
    oxidation = sum(s.count(x) for x in ("M","W"))

    return {
        "N_GlycoMotifCount": int(n_gly),
        "DeamidationMotifCount": int(deamid),
        "AspIsomerizationMotifCount": int(isom),
        "OxidationProneMWCount": int(oxidation),
    }


def compute_sequence_properties(heavy: str, light: str, cdrs: dict[str,str],
                                ph: float = 7.4) -> dict[str,float]:
    heavy = clean_seq(heavy)
    light = clean_seq(light)
    all_cdr = "".join(clean_seq(cdrs[c]) for c in CDRS)
    h3 = clean_seq(cdrs["HCDR3"])

    qh = net_charge(heavy, ph)
    ql = net_charge(light, ph)
    qfv = qh + ql
    asym = abs(qh-ql)
    # IMPORTANT: this reproduces the user's current XAbGen charge-symmetry proxy.
    csp = 1.0 - asym/(abs(qh)+abs(ql)+1e-6)

    cdr_pos, cdr_neg, cdr_balance = charge_fractions(all_cdr)
    h3_pos, h3_neg, h3_balance = charge_fractions(h3)

    liab_h = motif_counts(heavy)
    liab_l = motif_counts(light)
    liab_cdr = motif_counts(all_cdr)

    total_liab_fv = sum(liab_h[k] + liab_l[k] for k in liab_h)
    total_liab_cdr = sum(liab_cdr.values())

    cys_fv = heavy.count("C") + light.count("C")
    cys_cdr = all_cdr.count("C")

    out = {
        "FvNetCharge": float(qfv),
        "VHNetCharge": float(qh),
        "VLNetCharge": float(ql),
        "FvChargeAsymmetry": float(asym),
        "FvCSP_XAbGen": float(csp),
        "Fv_pI_est": estimate_fv_pi(heavy, light),

        "CDR_KD_mean": mean_hydropathy(all_cdr),
        "CDR_hydrophobic_fraction": hydrophobic_fraction(all_cdr),
        "CDR_HISum": hisum(all_cdr),
        "CDR_longest_hydrophobic_run": longest_hydrophobic_run(all_cdr),
        "CDR_positive_fraction": cdr_pos,
        "CDR_negative_fraction": cdr_neg,
        "CDR_charge_balance": cdr_balance,

        "HCDR3_KD_mean": mean_hydropathy(h3),
        "HCDR3_hydrophobic_fraction": hydrophobic_fraction(h3),
        "HCDR3_HISum": hisum(h3),
        "HCDR3_positive_fraction": h3_pos,
        "HCDR3_negative_fraction": h3_neg,
        "HCDR3_charge_balance": h3_balance,

        "Fv_CysCount": int(cys_fv),
        "CDR_CysCount": int(cys_cdr),
        # only a proxy; disulfide pairing is structural.
        "OddFvCysCountFlag": int(cys_fv % 2 == 1),
        "OddCDRCysCountFlag": int(cys_cdr % 2 == 1),

        "Fv_N_GlycoMotifCount": liab_h["N_GlycoMotifCount"] + liab_l["N_GlycoMotifCount"],
        "Fv_DeamidationMotifCount": liab_h["DeamidationMotifCount"] + liab_l["DeamidationMotifCount"],
        "Fv_AspIsomerizationMotifCount": liab_h["AspIsomerizationMotifCount"] + liab_l["AspIsomerizationMotifCount"],
        "Fv_OxidationProneMWCount": liab_h["OxidationProneMWCount"] + liab_l["OxidationProneMWCount"],

        "CDR_N_GlycoMotifCount": liab_cdr["N_GlycoMotifCount"],
        "CDR_DeamidationMotifCount": liab_cdr["DeamidationMotifCount"],
        "CDR_AspIsomerizationMotifCount": liab_cdr["AspIsomerizationMotifCount"],
        "CDR_OxidationProneMWCount": liab_cdr["OxidationProneMWCount"],

        "Fv_SequenceLiabilityCount": int(total_liab_fv),
        "CDR_SequenceLiabilityCount": int(total_liab_cdr),
        "Fv_SequenceLiabilityFree": int(total_liab_fv == 0),
        "CDR_SequenceLiabilityFree": int(total_liab_cdr == 0),
    }
    return out


def bootstrap_mean_ci(values, rng, n_boot=10000, alpha=0.05, chunk=1000):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    res = []
    left = int(n_boot)
    n = len(x)
    while left > 0:
        b = min(chunk, left)
        idx = rng.integers(0, n, size=(b,n))
        res.append(x[idx].mean(axis=1))
        left -= b
    res = np.concatenate(res)
    return float(np.quantile(res,alpha/2)), float(np.quantile(res,1-alpha/2))


def holm_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m-rank)*p[idx])
        adj[idx] = min(running,1.0)
    return adj
