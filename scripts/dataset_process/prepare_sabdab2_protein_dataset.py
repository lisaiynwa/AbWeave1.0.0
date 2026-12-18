#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare a protein-antigen subset from the SAbDab2 ML dataset (v0.1.0).

This script is intentionally manifest-based: it never moves or renames the
official CIF files and never replaces the official ab-ag test split.

Default main-task policy
------------------------
1. Read ``abag_split.csv`` (not ``ab_split.csv``).
2. Keep antigen-bound, protein/peptide-antigen structures only.
3. Keep these antibody formats:
     * paired_fv: FAB, FAB+FC and FV with both numbered VH and VL domains;
     * single_domain_heavy: SD-H with a numbered VH-like domain and no VL.
4. Quarantine SD-L, VNAR, DNA/RNA, mixed/non-protein antigens and malformed
   records instead of silently discarding them.
5. Validate CIF structure content, antigen backbone completeness and the
   antibody-antigen interface when ``--cif-check required`` (default).
6. Preserve the official ab-ag test set.  Construct validation only from the
   official train pool, using connected components of PDB/SAbDab2 IDs,
   official antibody/antigen clusters and exact VH/VL/CDR/antigen sequences.
7. Write combined and format-specific manifests, a quarantine table, leakage
   audit, and held-out blacklists/FASTA files for later OAS/ANDD/Thera/SKEMPI
   decontamination.

The ``+`` in an INSTANCE/CIF name is an empty antibody-domain placeholder:
``..._D_+`` means heavy domain D and no light domain; ``..._+_A`` means no
heavy domain and light domain A.  It is not an antigen chain.  Antigen chains
are recorded by ``agchains`` and are independently checked in the CIF.

Dependencies
------------
    python -m pip install "pandas>=2.0" "numpy>=1.24" "gemmi>=0.6"

Example
-------
    python prepare_sabdab2_protein_dataset.py \
      --root /data/lis/xabgen_v2/dataset/splits_final \
      --out-dir /data/lis/xabgen_v2/dataset/sabdab2_protein_v1 \
      --workers 16 \
      --val-fraction 0.10 \
      --seed 42

For a fast metadata-only dry run (not recommended for the final dataset):
    python prepare_sabdab2_protein_dataset.py ... --cif-check off
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence, Set, Tuple

import numpy as np
import pandas as pd


SOURCE_DATABASE = "sabdab2"
DEFAULT_SOURCE_RELEASE = "0.1.0"
AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")
AA_WITH_UNK = AA20 | {"X"}

# Conservative residue normalization for structure inspection.  Modified
# protein residues are mapped to their canonical parent where unambiguous.
AA3_TO_AA1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "X", "PYL": "X", "SEP": "S", "TPO": "T",
    "PTR": "Y", "CSO": "C", "CSD": "C", "CME": "C", "KCX": "K",
    "MLY": "K", "M3L": "K", "HYP": "P",
}

PAIRED_TYPES = frozenset({"FAB", "FAB+FC", "FV"})
SUPPORTED_FORMATS = frozenset({"paired_fv", "single_domain_heavy"})
VALID_OFFICIAL_SPLITS = frozenset({"train", "test"})

REQUIRED_COLUMNS = {
    "INSTANCE", "PDB_ID", "SABDAB_ID", "type", "holo",
    "Hchain", "Lchain", "VH_numerable_seq", "VL_numerable_seq",
    "CDRH1", "CDRH2", "CDRH3", "CDRL1", "CDRL2", "CDRL3",
    "agchains", "agtypes", "agresolvedseqs", "agexpectedseqs",
    "ab_cluster", "agclusters", "ab_ag_cluster", "ab_ag_split",
}

PROTEIN_TYPE_PATTERNS = (
    r"\bPROTEIN\b", r"\bPEPTIDE\b", r"\bPOLYPEPTIDE\b",
)
UNSUPPORTED_AG_PATTERNS = {
    "DNA": r"\bDNA\b|DEOXYRIBO",
    "RNA": r"\bRNA\b|RIBONUCLE",
    "NUCLEIC_ACID": r"NUCLEIC[\s_-]*ACID",
    "CARBOHYDRATE": r"CARBOHYDRATE|SACCHARIDE|GLYCAN|POLYSACCHARIDE",
    "LIPID": r"\bLIPID\b",
    "NON_POLYMER": r"NON[\s_-]*(?:POLYMER|PROTEIN)|SMALL[\s_-]*MOLECULE|\bLIGAND\b",
    "ION": r"\bION\b|\bMETAL\b",
    "OTHER": r"\bOTHER\b|\bUNKNOWN\b|\bUNDEFINED\b",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean and split the protein-antigen SAbDab2 ML dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--root", required=True, type=Path,
                        help="Directory containing abag_split.csv and all CIF files.")
    parser.add_argument("--csv", default="abag_split.csv",
                        help="Official metadata CSV basename. Must contain ab_ag_split.")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--source-release", default=DEFAULT_SOURCE_RELEASE)
    parser.add_argument("--val-fraction", type=float, default=0.10,
                        help="Validation fraction drawn only from official train.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--cif-check", choices=("required", "auto", "off"),
                        default="required",
                        help="required: fail without gemmi; auto: use gemmi if installed; off: metadata only.")
    parser.add_argument("--min-vh-length", type=int, default=70)
    parser.add_argument("--min-vl-length", type=int, default=60)
    parser.add_argument("--min-antigen-length", type=int, default=5,
                        help="Minimum total resolved protein/peptide antigen sequence length.")
    parser.add_argument("--min-antigen-coordinate-residues", type=int, default=5)
    parser.add_argument("--min-antigen-backbone-fraction", type=float, default=0.80,
                        help="Fraction of detected protein-antigen residues with N/CA/C/O.")
    parser.add_argument("--min-protein-residue-fraction", type=float, default=0.80,
                        help="Minimum AA-like residue fraction for a non-antibody CIF chain.")
    parser.add_argument("--contact-cutoff", type=float, default=5.0,
                        help="Heavy-atom distance cutoff in angstrom.")
    parser.add_argument("--min-interface-residue-pairs", type=int, default=5,
                        help="Minimum unique antibody-antigen residue pairs within cutoff.")
    parser.add_argument("--reject-antigen-x", action="store_true",
                        help="Reject protein-antigen sequences containing X/ambiguous residues.")
    parser.add_argument("--allow-leakage", action="store_true",
                        help="Write audit but do not exit non-zero if a leakage assertion fails.")
    args = parser.parse_args()

    if not 0.0 < args.val_fraction < 0.5:
        parser.error("--val-fraction must be in (0, 0.5)")
    for name in ("min_antigen_backbone_fraction", "min_protein_residue_fraction"):
        value = getattr(args, name)
        if not 0.0 <= value <= 1.0:
            parser.error(f"--{name.replace('_', '-')} must be in [0, 1]")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.contact_cutoff <= 0:
        parser.error("--contact-cutoff must be > 0")
    return args


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return str(value).strip() in {"", ".", "?", "None", "none", "nan", "NaN"}


def clean_text(value: Any) -> str:
    return "" if is_missing(value) else str(value).strip()


def clean_chain(value: Any) -> str:
    text = clean_text(value)
    return "" if text == "+" else text


def parse_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = clean_text(value).lower()
    if text in {"1", "true", "t", "yes", "y"}:
        return True
    if text in {"0", "false", "f", "no", "n", ""}:
        return False
    raise ValueError(f"Unrecognized boolean value: {value!r}")


def safe_float(value: Any) -> float:
    try:
        number = float(clean_text(value))
        return number if math.isfinite(number) else math.nan
    except (TypeError, ValueError):
        return math.nan


def flatten_values(value: Any) -> List[str]:
    """Flatten JSON/Python-list-like metadata while preserving scalar strings."""
    if is_missing(value):
        return []
    if isinstance(value, Mapping):
        result: List[str] = []
        for item in value.values():
            result.extend(flatten_values(item))
        return result
    if isinstance(value, (list, tuple, set)):
        result = []
        for item in value:
            result.extend(flatten_values(item))
        return result

    text = clean_text(value)
    if not text:
        return []
    if text[0] in "[{(" and text[-1] in "]})":
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(text)
                if parsed != value:
                    return flatten_values(parsed)
            except Exception:
                continue
    return [text]


def parse_collection(value: Any) -> List[str]:
    """
    Parse a metadata collection without splitting an unseparated chain ID.

    JSON/Python lists and explicit ',', ';' or '|' separators are supported.
    A plain value remains one token.
    """
    flattened = flatten_values(value)
    result: List[str] = []
    for item in flattened:
        if re.search(r"[,;|]", item):
            result.extend(x.strip() for x in re.split(r"[,;|]+", item) if x.strip())
        else:
            result.append(item.strip())
    return [x for x in result if x and x not in {".", "?", "+"}]


def normalize_sequence(value: Any, map_ambiguous_to_x: bool = False) -> str:
    text = clean_text(value).upper()
    text = re.sub(r"[\s._\-*/:]+", "", text)
    text = re.sub(r"[^A-Z]", "", text)
    if map_ambiguous_to_x:
        text = "".join(aa if aa in AA20 else "X" for aa in text)
    return text


def parse_sequence_list(value: Any, map_ambiguous_to_x: bool = True) -> List[str]:
    values = flatten_values(value)
    result: List[str] = []
    for item in values:
        # Explicit separators are safe here because sequences cannot contain them.
        parts = re.split(r"[,;|]+", item) if re.search(r"[,;|]", item) else [item]
        for part in parts:
            seq = normalize_sequence(part, map_ambiguous_to_x=map_ambiguous_to_x)
            if seq:
                result.append(seq)
    return result


def classify_antigen_types(value: Any) -> Tuple[str, List[str]]:
    raw = " ".join(flatten_values(value)).upper()
    unsupported = [
        label for label, pattern in UNSUPPORTED_AG_PATTERNS.items()
        if re.search(pattern, raw)
    ]
    protein_like = any(re.search(pattern, raw) for pattern in PROTEIN_TYPE_PATTERNS)
    if unsupported:
        return "unsupported_or_mixed", sorted(set(unsupported))
    if protein_like:
        return "protein_or_peptide", []
    return "unknown", ["UNRECOGNIZED_ANTIGEN_TYPE"]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def short_hash(text: str, length: int = 20) -> str:
    return sha256_text(text)[:length]


def determine_antibody_format(row: Mapping[str, Any]) -> Tuple[str, str]:
    ab_type = clean_text(row.get("type")).upper()
    vh = normalize_sequence(row.get("VH_numerable_seq"), map_ambiguous_to_x=True)
    vl = normalize_sequence(row.get("VL_numerable_seq"), map_ambiguous_to_x=True)

    if ab_type in PAIRED_TYPES:
        if vh and vl:
            return "paired_fv", ""
        return "invalid", f"{ab_type}_MISSING_VH_OR_VL"
    if ab_type == "SD-H":
        if vh and not vl:
            return "single_domain_heavy", ""
        return "invalid", "SD_H_DOMAIN_CONFIGURATION_INVALID"
    if ab_type == "SD-L":
        return "unsupported", "SD_L_EXCLUDED"
    if ab_type == "VNAR":
        return "unsupported", "VNAR_EXCLUDED"
    return "unsupported", f"UNSUPPORTED_ANTIBODY_TYPE:{ab_type or 'EMPTY'}"


def validate_design_cdrs(row: Mapping[str, Any], antibody_format: str) -> List[str]:
    required = ["CDRH1", "CDRH2", "CDRH3"]
    if antibody_format == "paired_fv":
        required += ["CDRL1", "CDRL2", "CDRL3"]
    reasons: List[str] = []
    for column in required:
        seq = normalize_sequence(row.get(column), map_ambiguous_to_x=False)
        if not seq:
            reasons.append(f"MISSING_{column}")
        elif not set(seq).issubset(AA20):
            reasons.append(f"NONSTANDARD_DESIGN_RESIDUE_{column}")
    return reasons


def resolve_expected_chains(raw: Any, available_chains: Set[str]) -> List[str]:
    """
    Resolve agchains only when unambiguous.

    ``AB`` is split into A/B only if AB itself is not a CIF chain and both
    one-character chains exist.  Multi-character chain IDs such as E1 remain
    intact when present in the CIF.
    """
    explicit = parse_collection(raw)
    if len(explicit) > 1:
        return explicit
    if not explicit:
        return []
    token = explicit[0]
    if token in available_chains:
        return [token]
    if len(token) > 1 and all(char in available_chains for char in token):
        return list(token)
    return []


def _cif_column(block: Any, tag: str, n_rows: int, default: str = "") -> List[str]:
    values = [str(x) for x in block.find_values(tag)]
    if len(values) == n_rows:
        return values
    return [default] * n_rows


def inspect_cif(job: Mapping[str, Any]) -> Dict[str, Any]:
    """Worker: inspect one cropped SAbDab2 CIF with gemmi."""
    try:
        import gemmi  # type: ignore
    except ImportError as exc:
        return {"ok": False, "error": f"GEMMI_IMPORT_ERROR:{exc}"}

    path = Path(str(job["cif_path"]))
    try:
        block = gemmi.cif.read_file(str(path)).sole_block()
        group = [str(x).upper() for x in block.find_values("_atom_site.group_PDB")]
        n_rows = len(group)
        if n_rows == 0:
            return {"ok": False, "error": "NO_ATOM_SITE_ROWS"}

        auth_chain = _cif_column(block, "_atom_site.auth_asym_id", n_rows)
        label_chain = _cif_column(block, "_atom_site.label_asym_id", n_rows)
        auth_seq = _cif_column(block, "_atom_site.auth_seq_id", n_rows)
        label_seq = _cif_column(block, "_atom_site.label_seq_id", n_rows)
        ins_code = _cif_column(block, "_atom_site.pdbx_PDB_ins_code", n_rows)
        auth_comp = _cif_column(block, "_atom_site.auth_comp_id", n_rows)
        label_comp = _cif_column(block, "_atom_site.label_comp_id", n_rows)
        auth_atom = _cif_column(block, "_atom_site.auth_atom_id", n_rows)
        label_atom = _cif_column(block, "_atom_site.label_atom_id", n_rows)
        type_symbol = _cif_column(block, "_atom_site.type_symbol", n_rows)
        model_num = _cif_column(block, "_atom_site.pdbx_PDB_model_num", n_rows, "1")
        alt_id = _cif_column(block, "_atom_site.label_alt_id", n_rows)
        x_col = _cif_column(block, "_atom_site.Cartn_x", n_rows)
        y_col = _cif_column(block, "_atom_site.Cartn_y", n_rows)
        z_col = _cif_column(block, "_atom_site.Cartn_z", n_rows)

        first_model = next((x for x in model_num if x not in {"", ".", "?"}), "1")
        residues: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}

        for i in range(n_rows):
            if model_num[i] not in {"", ".", "?", first_model}:
                continue
            if alt_id[i] not in {"", ".", "?", "A", "1"}:
                continue
            chain = auth_chain[i]
            if chain in {"", ".", "?"}:
                chain = label_chain[i]
            if chain in {"", ".", "?"}:
                continue
            seq_id = auth_seq[i]
            if seq_id in {"", ".", "?"}:
                seq_id = label_seq[i]
            comp = auth_comp[i]
            if comp in {"", ".", "?"}:
                comp = label_comp[i]
            comp = comp.upper().strip()
            atom = auth_atom[i]
            if atom in {"", ".", "?"}:
                atom = label_atom[i]
            atom = atom.strip().upper()
            insertion = "" if ins_code[i] in {"", ".", "?"} else ins_code[i]
            try:
                xyz = (float(x_col[i]), float(y_col[i]), float(z_col[i]))
            except (TypeError, ValueError):
                continue
            key = (chain, seq_id, insertion, comp)
            rec = residues.setdefault(
                key,
                {"chain": chain, "comp": comp, "aa": AA3_TO_AA1.get(comp),
                 "atoms": {}, "elements": {}, "groups": set()},
            )
            rec["groups"].add(group[i])
            # First accepted conformer wins.
            if atom and atom not in rec["atoms"]:
                rec["atoms"][atom] = xyz
                rec["elements"][atom] = type_symbol[i].upper().strip()

        if not residues:
            return {"ok": False, "error": "NO_PARSEABLE_COORDINATE_RESIDUES"}

        ab_chains = {
            chain for chain in (clean_chain(job.get("hchain")), clean_chain(job.get("lchain")))
            if chain
        }
        available_chains = {key[0] for key in residues}
        expected_ag = resolve_expected_chains(job.get("agchains"), available_chains)

        chain_records: Dict[str, List[Tuple[Tuple[str, str, str, str], Dict[str, Any]]]] = defaultdict(list)
        for key, rec in residues.items():
            chain_records[rec["chain"]].append((key, rec))

        min_protein_fraction = float(job["min_protein_residue_fraction"])
        detected_protein: Set[str] = set()
        chain_metrics: Dict[str, Dict[str, Any]] = {}
        for chain, records in chain_records.items():
            if chain in ab_chains:
                continue
            # Ignore unrelated HETATM waters/ligands when estimating polymer
            # chemistry. Modified amino acids such as MSE remain included.
            polymer_records = [
                (key, rec) for key, rec in records
                if "ATOM" in rec["groups"] or rec["aa"] is not None
            ]
            n_all = len(polymer_records)
            aa_records = [
                (key, rec) for key, rec in polymer_records if rec["aa"] is not None
            ]
            n_aa = len(aa_records)
            fraction = n_aa / n_all if n_all else 0.0
            if n_aa > 0 and fraction >= min_protein_fraction:
                detected_protein.add(chain)
                n_bb = sum(
                    all(atom in rec["atoms"] for atom in ("N", "CA", "C", "O"))
                    for _, rec in aa_records
                )
                chain_metrics[chain] = {
                    "n_residues": n_aa,
                    "n_backbone_complete": n_bb,
                    "backbone_fraction": n_bb / n_aa if n_aa else 0.0,
                }

        if expected_ag:
            missing_expected = sorted(set(expected_ag) - detected_protein)
            antigen_chains = sorted(set(expected_ag) & detected_protein)
        else:
            missing_expected = []
            antigen_chains = sorted(detected_protein)

        if not antigen_chains:
            return {
                "ok": False,
                "error": "NO_PROTEIN_ANTIGEN_CHAIN_DETECTED",
                "available_chains": sorted(available_chains),
                "antibody_chains": sorted(ab_chains),
                "expected_antigen_chains": expected_ag,
            }
        if missing_expected:
            return {
                "ok": False,
                "error": "ANNOTATED_ANTIGEN_CHAIN_NOT_PROTEIN_OR_NOT_FOUND:"
                         + ",".join(missing_expected),
                "available_chains": sorted(available_chains),
                "detected_protein_antigen_chains": sorted(detected_protein),
            }

        ag_residue_keys: List[Tuple[str, str, str, str]] = []
        ab_residue_keys: List[Tuple[str, str, str, str]] = []
        for key, rec in residues.items():
            if rec["aa"] is None:
                continue
            if rec["chain"] in antigen_chains:
                ag_residue_keys.append(key)
            elif rec["chain"] in ab_chains:
                ab_residue_keys.append(key)

        n_ag = len(ag_residue_keys)
        n_ag_bb = sum(
            all(atom in residues[key]["atoms"] for atom in ("N", "CA", "C", "O"))
            for key in ag_residue_keys
        )
        bb_fraction = n_ag_bb / n_ag if n_ag else 0.0

        ab_xyz: List[Tuple[float, float, float]] = []
        ab_atom_residue: List[int] = []
        ag_xyz: List[Tuple[float, float, float]] = []
        ag_atom_residue: List[int] = []

        def append_heavy_atoms(
            keys: Sequence[Tuple[str, str, str, str]],
            coords: List[Tuple[float, float, float]],
            residue_ids: List[int],
        ) -> None:
            for rid, key in enumerate(keys):
                rec = residues[key]
                for atom_name, xyz in rec["atoms"].items():
                    element = rec["elements"].get(atom_name, "")
                    if element in {"H", "D"} or atom_name.startswith(("H", "D")):
                        continue
                    coords.append(xyz)
                    residue_ids.append(rid)

        append_heavy_atoms(ab_residue_keys, ab_xyz, ab_atom_residue)
        append_heavy_atoms(ag_residue_keys, ag_xyz, ag_atom_residue)

        contact_pairs: Set[Tuple[int, int]] = set()
        if ab_xyz and ag_xyz:
            ab_array = np.asarray(ab_xyz, dtype=np.float32)
            ag_array = np.asarray(ag_xyz, dtype=np.float32)
            ab_rid = np.asarray(ab_atom_residue, dtype=np.int32)
            ag_rid = np.asarray(ag_atom_residue, dtype=np.int32)
            cutoff2 = float(job["contact_cutoff"]) ** 2
            # Chunking bounds peak memory for large antigens.
            for start in range(0, len(ab_array), 256):
                block_xyz = ab_array[start:start + 256]
                dist2 = np.sum(
                    (block_xyz[:, None, :] - ag_array[None, :, :]) ** 2,
                    axis=2,
                )
                left, right = np.where(dist2 <= cutoff2)
                for li, ri in zip(left.tolist(), right.tolist()):
                    contact_pairs.add((int(ab_rid[start + li]), int(ag_rid[ri])))

        return {
            "ok": True,
            "error": "",
            "available_chains": sorted(available_chains),
            "antibody_chains": sorted(ab_chains),
            "expected_antigen_chains": expected_ag,
            "detected_antigen_chains": antigen_chains,
            "antigen_coordinate_residues": n_ag,
            "antigen_backbone_complete_residues": n_ag_bb,
            "antigen_backbone_fraction": bb_fraction,
            "interface_residue_pairs": len(contact_pairs),
            "chain_metrics": chain_metrics,
        }
    except Exception as exc:
        return {"ok": False, "error": f"CIF_PARSE_ERROR:{type(exc).__name__}:{exc}"}


class UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {item: item for item in items}
        self.rank = {item: 0 for item in items}

    def find(self, item: str) -> str:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        root_l, root_r = self.find(left), self.find(right)
        if root_l == root_r:
            return
        if self.rank[root_l] < self.rank[root_r]:
            root_l, root_r = root_r, root_l
        self.parent[root_r] = root_l
        if self.rank[root_l] == self.rank[root_r]:
            self.rank[root_l] += 1


def row_hard_keys(row: Mapping[str, Any]) -> List[str]:
    keys: List[str] = []

    def add(prefix: str, value: Any) -> None:
        text = clean_text(value)
        if text:
            keys.append(f"{prefix}:{text}")

    add("PDB", row.get("PDB_ID"))
    add("SABDAB", row.get("SABDAB_ID"))
    add("AB_CLUSTER", row.get("ab_cluster"))
    add("ABAG_CLUSTER", row.get("ab_ag_cluster"))
    add("CDRH_CLUSTER", row.get("cdrh123_cluster"))
    add("CDRL_CLUSTER", row.get("cdrl123_cluster"))
    add("VH_EXACT", row.get("vh_seq_hash"))
    add("VL_EXACT", row.get("vl_seq_hash"))
    add("CDRH_EXACT", row.get("cdrh123_hash"))
    add("CDRL_EXACT", row.get("cdrl123_hash"))
    add("COMPLEX_EXACT", row.get("exact_complex_hash"))
    for token in parse_collection(row.get("agclusters")):
        add("AG_CLUSTER_MEMBER", token)
    for token in parse_collection(row.get("antigen_entity_hashes_json")):
        add("AG_EXACT_MEMBER", token)
    return keys


def assign_components(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    ids = result["sample_id"].astype(str).tolist()
    if len(ids) != len(set(ids)):
        duplicates = result.loc[result["sample_id"].duplicated(False), "sample_id"].tolist()
        raise ValueError(f"sample_id is not unique; examples: {duplicates[:10]}")
    uf = UnionFind(ids)
    owner: Dict[str, str] = {}
    for row in result.to_dict(orient="records"):
        sid = str(row["sample_id"])
        for key in row_hard_keys(row):
            previous = owner.setdefault(key, sid)
            uf.union(sid, previous)
    roots = {sid: uf.find(sid) for sid in ids}
    canonical: Dict[str, str] = {}
    for root in sorted(set(roots.values())):
        members = sorted(sid for sid, item_root in roots.items() if item_root == root)
        canonical[root] = "cmp_" + short_hash("|".join(members), 16)
    result["component_id"] = [canonical[roots[sid]] for sid in ids]
    return result


def h3_bucket(sequence: Any) -> str:
    length = len(normalize_sequence(sequence, map_ambiguous_to_x=True))
    if length <= 10:
        return "h3_short"
    if length <= 16:
        return "h3_medium"
    return "h3_long"


def choose_validation_components(
    train_pool: pd.DataFrame,
    fraction: float,
    seed: int,
) -> Set[str]:
    """
    Greedily approximate the requested fraction while softly balancing format
    and HCDR3-length strata.  Components are never split.
    """
    work = train_pool.copy()
    work["h3_bucket"] = work["CDRH3"].map(h3_bucket)
    dimensions = [
        "all",
        "format:paired_fv",
        "format:single_domain_heavy",
        "h3:h3_short",
        "h3:h3_medium",
        "h3:h3_long",
    ]

    def vector(frame: pd.DataFrame) -> np.ndarray:
        return np.asarray([
            len(frame),
            int((frame["antibody_format"] == "paired_fv").sum()),
            int((frame["antibody_format"] == "single_domain_heavy").sum()),
            int((frame["h3_bucket"] == "h3_short").sum()),
            int((frame["h3_bucket"] == "h3_medium").sum()),
            int((frame["h3_bucket"] == "h3_long").sum()),
        ], dtype=np.float64)

    totals = vector(work)
    targets = totals * fraction
    component_vectors: Dict[str, np.ndarray] = {
        component: vector(group)
        for component, group in work.groupby("component_id", sort=False)
    }
    remaining = set(component_vectors)
    selected: Set[str] = set()
    current = np.zeros(len(dimensions), dtype=np.float64)
    scales = np.maximum(targets, 1.0)

    def objective(counts: np.ndarray) -> float:
        under = np.maximum(targets - counts, 0.0) / scales
        over = np.maximum(counts - targets, 0.0) / scales
        # Overshoot is costlier than undershoot for small held-out sets.
        return float(np.sum(under ** 2) + 1.5 * np.sum(over ** 2))

    while remaining:
        current_score = objective(current)
        best_component = ""
        best_score = float("inf")
        for component in remaining:
            candidate_score = objective(current + component_vectors[component])
            # Stable, seed-dependent microscopic tie break.
            tie = int(short_hash(f"{seed}|{component}", 8), 16) / 16**8 * 1e-9
            candidate_score += tie
            if candidate_score < best_score:
                best_score = candidate_score
                best_component = component

        if not best_component:
            break
        # Continue until at least 90% of the target size.  Afterwards, add only
        # components that improve the multi-stratum objective.
        if current[0] >= 0.90 * targets[0] and best_score >= current_score:
            break
        selected.add(best_component)
        current += component_vectors[best_component]
        remaining.remove(best_component)
        if current[0] >= targets[0] and objective(current) <= 0.02:
            break

    if not selected and component_vectors:
        selected.add(min(
            component_vectors,
            key=lambda c: (
                abs(component_vectors[c][0] - targets[0]),
                short_hash(f"{seed}|{c}", 8),
            ),
        ))
    return selected


def expanded_values(df: pd.DataFrame, field: str) -> Set[str]:
    values: Set[str] = set()
    if field not in df.columns:
        return values
    for value in df[field]:
        if field in {"agclusters", "antigen_entity_hashes_json"}:
            values.update(parse_collection(value))
        else:
            text = clean_text(value)
            if text:
                values.add(text)
    return values


def build_leakage_audit(df: pd.DataFrame) -> Dict[str, Any]:
    fields = [
        "component_id", "PDB_ID", "SABDAB_ID", "ab_cluster", "ab_ag_cluster",
        "vh_seq_hash", "vl_seq_hash", "cdrh123_hash", "cdrl123_hash",
        "exact_complex_hash", "agclusters", "antigen_entity_hashes_json",
    ]
    splits = ("train", "validation", "test")
    pairs = (("train", "validation"), ("train", "test"), ("validation", "test"))
    audit: Dict[str, Any] = {"pairs": {}, "passed": True}
    for left, right in pairs:
        pair_key = f"{left}__{right}"
        pair_result: Dict[str, Any] = {}
        left_df = df[df["split"] == left]
        right_df = df[df["split"] == right]
        for field in fields:
            overlap = expanded_values(left_df, field) & expanded_values(right_df, field)
            pair_result[field] = {
                "n_overlap": len(overlap),
                "examples": sorted(overlap)[:20],
            }
            if overlap:
                audit["passed"] = False
        audit["pairs"][pair_key] = pair_result
    audit["n_by_split"] = {
        split: int((df["split"] == split).sum()) for split in splits
    }
    return audit


def jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(jsonable(payload), handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def write_ids(path: Path, values: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(str(value) + "\n")


def write_fasta(path: Path, records: Iterable[Tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    seen: Set[Tuple[str, str]] = set()
    with path.open("w", encoding="utf-8") as handle:
        for name, sequence in records:
            if not sequence or (name, sequence) in seen:
                continue
            seen.add((name, sequence))
            handle.write(f">{name}\n{sequence}\n")


def prepare_rows(df: pd.DataFrame, args: argparse.Namespace, use_cif: bool) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    candidates: List[Dict[str, Any]] = []
    quarantine: List[Dict[str, Any]] = []

    for source_row in df.to_dict(orient="records"):
        rec = dict(source_row)
        reasons: List[str] = []
        instance = clean_text(rec.get("INSTANCE"))
        rec["sample_id"] = instance
        rec["source_database"] = SOURCE_DATABASE
        rec["source_release"] = args.source_release
        rec["Hchain"] = clean_chain(rec.get("Hchain"))
        rec["Lchain"] = clean_chain(rec.get("Lchain"))
        rec["official_split"] = clean_text(rec.get("ab_ag_split")).lower()

        antibody_format, format_reason = determine_antibody_format(rec)
        rec["antibody_format"] = antibody_format
        if format_reason:
            reasons.append(format_reason)

        vh = normalize_sequence(rec.get("VH_numerable_seq"), map_ambiguous_to_x=True)
        vl = normalize_sequence(rec.get("VL_numerable_seq"), map_ambiguous_to_x=True)
        rec["vh_seq"] = vh
        rec["vl_seq"] = vl
        rec["heavy_seq"] = vh
        rec["light_seq"] = vl
        rec["vh_length"] = len(vh)
        rec["vl_length"] = len(vl)
        rec["light_present"] = antibody_format == "paired_fv"
        if antibody_format in SUPPORTED_FORMATS:
            if len(vh) < args.min_vh_length:
                reasons.append("VH_TOO_SHORT")
            if antibody_format == "paired_fv" and len(vl) < args.min_vl_length:
                reasons.append("VL_TOO_SHORT")
            reasons.extend(validate_design_cdrs(rec, antibody_format))

        try:
            holo = parse_bool(rec.get("holo"))
        except ValueError:
            holo = False
            reasons.append("INVALID_HOLO_VALUE")
        rec["holo_normalized"] = holo
        if not holo:
            reasons.append("NOT_HOLO")

        if rec["official_split"] not in VALID_OFFICIAL_SPLITS:
            reasons.append("INVALID_OFFICIAL_AB_AG_SPLIT")

        antigen_class, ag_detail = classify_antigen_types(rec.get("agtypes"))
        rec["antigen_type_class"] = antigen_class
        rec["unsupported_antigen_classes_json"] = json.dumps(ag_detail)
        if antigen_class != "protein_or_peptide":
            reasons.append(
                "UNSUPPORTED_ANTIGEN_TYPE:" + (
                    ",".join(ag_detail) if ag_detail else antigen_class
                )
            )

        antigen_sequences = parse_sequence_list(
            rec.get("agresolvedseqs"), map_ambiguous_to_x=True
        )
        rec["_antigen_sequences"] = antigen_sequences
        rec["antigen_sequences_json"] = json.dumps(antigen_sequences)
        rec["antigen_seq_joined"] = "|".join(antigen_sequences)
        rec["antigen_total_length"] = sum(map(len, antigen_sequences))
        rec["antigen_has_x"] = any("X" in seq for seq in antigen_sequences)
        rec["antigen_chain_annotation"] = clean_text(rec.get("agchains"))
        if not clean_text(rec.get("agchains")):
            reasons.append("NO_ANTIGEN_CHAIN_ANNOTATION")
        if not antigen_sequences:
            reasons.append("NO_RESOLVED_ANTIGEN_SEQUENCE")
        elif rec["antigen_total_length"] < args.min_antigen_length:
            reasons.append("ANTIGEN_SEQUENCE_TOO_SHORT")
        if args.reject_antigen_x and rec["antigen_has_x"]:
            reasons.append("ANTIGEN_CONTAINS_X")

        cif_name = instance if instance.lower().endswith(".cif") else instance + ".cif"
        cif_path = (args.root / cif_name).resolve()
        rec["cif_path"] = str(cif_path)
        rec["pdb_path"] = str(cif_path)
        if not instance:
            reasons.append("MISSING_INSTANCE")
        elif not cif_path.is_file():
            reasons.append("MISSING_CIF")

        rec["heavy_chains"] = rec["Hchain"]
        rec["light_chains"] = rec["Lchain"]
        rec["rep_heavy_chain"] = rec["Hchain"]
        rec["rep_light_chain"] = rec["Lchain"]
        rec["antigen_chains"] = clean_text(rec.get("agchains"))

        if reasons:
            rec["filter_reason"] = ";".join(sorted(set(reasons)))
            quarantine.append(rec)
        else:
            candidates.append(rec)

    if not use_cif:
        for rec in candidates:
            rec.update({
                "cif_validation_status": "not_run",
                "detected_antigen_chains_json": "[]",
                "antigen_coordinate_residues": pd.NA,
                "antigen_backbone_complete_residues": pd.NA,
                "antigen_backbone_fraction": pd.NA,
                "interface_residue_pairs": pd.NA,
            })
        return candidates, quarantine

    jobs = []
    for rec in candidates:
        jobs.append({
            "sample_id": rec["sample_id"],
            "cif_path": rec["cif_path"],
            "hchain": rec["Hchain"],
            "lchain": rec["Lchain"],
            "agchains": rec.get("agchains", ""),
            "contact_cutoff": args.contact_cutoff,
            "min_protein_residue_fraction": args.min_protein_residue_fraction,
        })

    print(f"[INFO] CIF validation: {len(jobs)} candidates, {args.workers} workers")
    metrics_by_id: Dict[str, Dict[str, Any]] = {}
    if args.workers == 1:
        for i, job in enumerate(jobs, start=1):
            metrics_by_id[str(job["sample_id"])] = inspect_cif(job)
            if i % 250 == 0 or i == len(jobs):
                print(f"[INFO] CIF validated {i}/{len(jobs)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(inspect_cif, job): str(job["sample_id"]) for job in jobs}
            for i, future in enumerate(as_completed(futures), start=1):
                sid = futures[future]
                try:
                    metrics_by_id[sid] = future.result()
                except Exception as exc:
                    metrics_by_id[sid] = {
                        "ok": False,
                        "error": f"WORKER_ERROR:{type(exc).__name__}:{exc}",
                    }
                if i % 250 == 0 or i == len(futures):
                    print(f"[INFO] CIF validated {i}/{len(futures)}", flush=True)

    accepted: List[Dict[str, Any]] = []
    for rec in candidates:
        metrics = metrics_by_id.get(rec["sample_id"], {"ok": False, "error": "MISSING_WORKER_RESULT"})
        reasons = []
        rec["cif_validation_status"] = "passed" if metrics.get("ok") else "failed"
        rec["cif_validation_error"] = clean_text(metrics.get("error"))
        rec["detected_antigen_chains_json"] = json.dumps(
            metrics.get("detected_antigen_chains", [])
        )
        for field in (
            "antigen_coordinate_residues",
            "antigen_backbone_complete_residues",
            "antigen_backbone_fraction",
            "interface_residue_pairs",
        ):
            rec[field] = metrics.get(field, pd.NA)
        rec["cif_chain_metrics_json"] = json.dumps(metrics.get("chain_metrics", {}))

        if not metrics.get("ok"):
            reasons.append(clean_text(metrics.get("error")) or "CIF_VALIDATION_FAILED")
        else:
            if int(metrics.get("antigen_coordinate_residues", 0)) < args.min_antigen_coordinate_residues:
                reasons.append("TOO_FEW_ANTIGEN_COORDINATE_RESIDUES")
            if float(metrics.get("antigen_backbone_fraction", 0.0)) < args.min_antigen_backbone_fraction:
                reasons.append("LOW_ANTIGEN_BACKBONE_COMPLETENESS")
            if int(metrics.get("interface_residue_pairs", 0)) < args.min_interface_residue_pairs:
                reasons.append("TOO_FEW_INTERFACE_RESIDUE_PAIRS")

        if reasons:
            rec["filter_reason"] = ";".join(sorted(set(reasons)))
            quarantine.append(rec)
        else:
            accepted.append(rec)
    return accepted, quarantine


def add_hashes(clean: pd.DataFrame, source_release: str) -> pd.DataFrame:
    df = clean.copy()
    df["vh_seq_hash"] = df["vh_seq"].map(lambda x: sha256_text(clean_text(x)) if clean_text(x) else "")
    df["vl_seq_hash"] = df["vl_seq"].map(lambda x: sha256_text(clean_text(x)) if clean_text(x) else "")
    df["cdrh123"] = (
        df["CDRH1"].map(normalize_sequence)
        + df["CDRH2"].map(normalize_sequence)
        + df["CDRH3"].map(normalize_sequence)
    )
    df["cdrl123"] = (
        df["CDRL1"].map(normalize_sequence)
        + df["CDRL2"].map(normalize_sequence)
        + df["CDRL3"].map(normalize_sequence)
    )
    df["cdrh123_hash"] = df["cdrh123"].map(lambda x: sha256_text(x) if x else "")
    df["cdrl123_hash"] = df["cdrl123"].map(lambda x: sha256_text(x) if x else "")

    antigen_hash_lists = []
    antigen_keys = []
    for sequences in df["_antigen_sequences"]:
        hashes = sorted(sha256_text(seq) for seq in sequences)
        antigen_hash_lists.append(hashes)
        antigen_keys.append("|".join(sorted(sequences)))
    df["antigen_entity_hashes_json"] = [json.dumps(x) for x in antigen_hash_lists]
    df["antigen_exact_hash"] = [sha256_text(x) if x else "" for x in antigen_keys]

    ab_keys = []
    for row in df.to_dict(orient="records"):
        if row["antibody_format"] == "paired_fv":
            key = f"paired_fv|VH:{row['vh_seq']}|VL:{row['vl_seq']}"
        else:
            key = f"single_domain_heavy|VH:{row['vh_seq']}"
        ab_keys.append(key)
    df["antibody_exact_hash"] = [sha256_text(x) for x in ab_keys]
    df["exact_complex_hash"] = [
        sha256_text(f"{ab}|AG:{ag}")
        for ab, ag in zip(ab_keys, antigen_keys)
    ]
    df["sample_uid"] = [
        sha256_text(
            f"{SOURCE_DATABASE}|{source_release}|{sid}|{sabid}|{complex_hash}"
        )
        for sid, sabid, complex_hash in zip(
            df["sample_id"], df["SABDAB_ID"], df["exact_complex_hash"]
        )
    ]
    multiplicity = df.groupby("exact_complex_hash")["sample_id"].transform("size")
    df["exact_complex_multiplicity"] = multiplicity.astype(int)
    df["structure_sample_weight"] = 1.0 / multiplicity.astype(float)
    return df


def build_blacklist(df: pd.DataFrame) -> Dict[str, Any]:
    heldout = df[df["split"].isin(["validation", "test"])]
    return {
        "schema_version": "sabdab2_heldout_blacklist_v1",
        "source_release": sorted(expanded_values(heldout, "source_release")),
        "splits": ["validation", "test"],
        "pdb_ids": sorted(expanded_values(heldout, "PDB_ID")),
        "sabdab2_ids": sorted(expanded_values(heldout, "SABDAB_ID")),
        "ab_clusters": sorted(expanded_values(heldout, "ab_cluster")),
        "ab_ag_clusters": sorted(expanded_values(heldout, "ab_ag_cluster")),
        "antigen_clusters": sorted(expanded_values(heldout, "agclusters")),
        "vh_exact_hashes": sorted(expanded_values(heldout, "vh_seq_hash")),
        "vl_exact_hashes": sorted(expanded_values(heldout, "vl_seq_hash")),
        "cdrh123_exact_hashes": sorted(expanded_values(heldout, "cdrh123_hash")),
        "cdrl123_exact_hashes": sorted(expanded_values(heldout, "cdrl123_hash")),
        "antigen_entity_exact_hashes": sorted(
            expanded_values(heldout, "antigen_entity_hashes_json")
        ),
        "exact_complex_hashes": sorted(expanded_values(heldout, "exact_complex_hash")),
    }


def save_outputs(
    clean: pd.DataFrame,
    quarantine: pd.DataFrame,
    args: argparse.Namespace,
    leakage_audit: Dict[str, Any],
    initial_count: int,
    use_cif: bool,
) -> None:
    out = args.out_dir
    manifest_dir = out / "manifests"
    split_dir = out / "splits"
    quarantine_dir = out / "quarantine"
    audit_dir = out / "audits"
    blacklist_dir = out / "heldout_blacklist"
    for directory in (manifest_dir, split_dir, quarantine_dir, audit_dir, blacklist_dir):
        directory.mkdir(parents=True, exist_ok=True)

    internal_columns = [column for column in clean.columns if column.startswith("_")]
    clean_out = clean.drop(columns=internal_columns, errors="ignore").copy()
    quarantine_out = quarantine.drop(
        columns=[column for column in quarantine.columns if column.startswith("_")],
        errors="ignore",
    ).copy()

    clean_out.to_csv(manifest_dir / "sabdab2_protein_clean.csv", index=False)
    for antibody_format in ("paired_fv", "single_domain_heavy"):
        clean_out[clean_out["antibody_format"] == antibody_format].to_csv(
            manifest_dir / f"sabdab2_protein_{antibody_format}.csv", index=False
        )
    quarantine_out.to_csv(quarantine_dir / "sabdab2_quarantine.csv", index=False)

    for split in ("train", "validation", "test"):
        split_frame = clean_out[clean_out["split"] == split].copy()
        split_frame.to_csv(split_dir / f"{split}.csv", index=False)
        write_ids(
            split_dir / f"{split}_ids.txt",
            split_frame["sample_id"].astype(str).tolist(),
        )
        for antibody_format in ("paired_fv", "single_domain_heavy"):
            subset = split_frame[split_frame["antibody_format"] == antibody_format]
            subset.to_csv(split_dir / f"{split}_{antibody_format}.csv", index=False)

    blacklist = build_blacklist(clean_out)
    write_json(blacklist_dir / "heldout_blacklist.json", blacklist)
    heldout = clean_out[clean_out["split"].isin(["validation", "test"])]
    antibody_records: List[Tuple[str, str]] = []
    for row in heldout.itertuples():
        if clean_text(row.vh_seq):
            antibody_records.append((f"{row.sample_id}|VH", row.vh_seq))
        if clean_text(row.vl_seq):
            antibody_records.append((f"{row.sample_id}|VL", row.vl_seq))
    write_fasta(blacklist_dir / "heldout_antibody_domains.fasta", antibody_records)

    antigen_records: List[Tuple[str, str]] = []
    for row in heldout.itertuples():
        sequences = parse_sequence_list(row.antigen_sequences_json)
        for index, seq in enumerate(sequences, start=1):
            antigen_records.append((f"{row.sample_id}|AG{index}", seq))
    write_fasta(blacklist_dir / "heldout_antigen_entities.fasta", antigen_records)

    write_json(audit_dir / "leakage_audit.json", leakage_audit)

    reason_counts: Dict[str, int] = Counter()
    if not quarantine_out.empty and "filter_reason" in quarantine_out:
        for raw in quarantine_out["filter_reason"].fillna(""):
            for reason in str(raw).split(";"):
                if reason:
                    reason_counts[reason] += 1

    summary = {
        "schema_version": "sabdab2_protein_manifest_v1",
        "source_database": SOURCE_DATABASE,
        "source_release": args.source_release,
        "input_csv": str((args.root / args.csv).resolve()),
        "input_rows": initial_count,
        "accepted_rows": int(len(clean_out)),
        "quarantined_rows": int(len(quarantine_out)),
        "cif_validation_enabled": use_cif,
        "official_test_preserved": True,
        "n_by_split": clean_out["split"].value_counts().sort_index().to_dict(),
        "n_by_format": clean_out["antibody_format"].value_counts().sort_index().to_dict(),
        "n_by_format_and_split": (
            clean_out.groupby(["antibody_format", "split"]).size()
            .rename("n").reset_index().to_dict(orient="records")
        ),
        "quarantine_reason_counts": dict(sorted(reason_counts.items())),
        "exact_complex_groups": int(clean_out["exact_complex_hash"].nunique()),
        "duplicate_structural_instances_retained": int(
            (clean_out["exact_complex_multiplicity"] > 1).sum()
        ),
        "leakage_audit_passed": bool(leakage_audit["passed"]),
        "parameters": vars(args),
    }
    write_json(audit_dir / "summary.json", summary)

    print(json.dumps(jsonable(summary), ensure_ascii=False, indent=2))
    print(f"[DONE] Outputs written to: {out.resolve()}")


def main() -> int:
    args = parse_args()
    args.root = args.root.resolve()
    args.out_dir = args.out_dir.resolve()
    csv_path = args.root / args.csv
    if args.csv != "abag_split.csv":
        print(
            f"[WARN] --csv is {args.csv!r}; antigen-aware modelling should use abag_split.csv.",
            file=sys.stderr,
        )
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    use_cif = args.cif_check != "off"
    if use_cif:
        try:
            import gemmi  # noqa: F401
        except ImportError:
            if args.cif_check == "required":
                raise SystemExit(
                    "gemmi is required for final structural filtering. Install it with:\n"
                    "  python -m pip install 'gemmi>=0.6'\n"
                    "or use --cif-check off only for a metadata dry run."
                )
            print("[WARN] gemmi unavailable: running metadata-only because --cif-check auto.", file=sys.stderr)
            use_cif = False

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, low_memory=False)
    missing_columns = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns in {csv_path}: {missing_columns}")
    if df["INSTANCE"].duplicated().any():
        duplicate_examples = df.loc[df["INSTANCE"].duplicated(False), "INSTANCE"].head(20).tolist()
        raise ValueError(f"INSTANCE must be unique; duplicates: {duplicate_examples}")

    print(f"[INFO] Loaded {len(df):,} SAbDab2 ML instances from {csv_path}")
    accepted_rows, quarantine_rows = prepare_rows(df, args, use_cif)
    if not accepted_rows:
        raise RuntimeError("No samples passed filtering; inspect thresholds and metadata.")

    clean = add_hashes(pd.DataFrame(accepted_rows), args.source_release)
    quarantine = pd.DataFrame(quarantine_rows)

    # Build components across the clean official train+test set.  If any of our
    # stricter hard keys bridge official train and official test, quarantine
    # only the train-side records; never modify the official test membership.
    clean = assign_components(clean)
    component_splits = clean.groupby("component_id")["official_split"].agg(
        lambda s: sorted(set(s))
    )
    conflicting_components = {
        component for component, splits in component_splits.items()
        if "train" in splits and "test" in splits
    }
    if conflicting_components:
        conflict_mask = (
            clean["component_id"].isin(conflicting_components)
            & (clean["official_split"] == "train")
        )
        conflicted = clean[conflict_mask].copy()
        conflicted["filter_reason"] = "OVERLAP_WITH_OFFICIAL_TEST_UNDER_HARD_KEYS"
        quarantine = pd.concat([quarantine, conflicted], ignore_index=True, sort=False)
        clean = clean[~conflict_mask].copy()
        print(
            f"[WARN] Quarantined {len(conflicted)} official-train rows connected "
            f"to official test under strict hard keys."
        )
        clean = assign_components(clean)

    train_pool = clean[clean["official_split"] == "train"].copy()
    val_components = choose_validation_components(
        train_pool, args.val_fraction, args.seed
    )
    clean["split"] = np.where(
        clean["official_split"] == "test",
        "test",
        np.where(clean["component_id"].isin(val_components), "validation", "train"),
    )

    leakage_audit = build_leakage_audit(clean)
    save_outputs(
        clean=clean,
        quarantine=quarantine,
        args=args,
        leakage_audit=leakage_audit,
        initial_count=len(df),
        use_cif=use_cif,
    )
    if not leakage_audit["passed"] and not args.allow_leakage:
        print(
            "[ERROR] Leakage audit failed. Outputs were retained for inspection. "
            "Use --allow-leakage only for diagnosis.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
