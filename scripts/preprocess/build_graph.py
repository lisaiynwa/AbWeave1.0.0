#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build leakage-aware residue graphs from an already split numbered CSV.

This builder never creates or changes a split.  It reads the precomputed split
column directly and fails closed on missing/ambiguous split values.

Compared with the legacy builder it also:
  * keeps sample identifiers unique (no silent .pt overwrite later);
  * resolves stale manifest paths against an explicit structure root;
  * reads both PDB and mmCIF structures;
  * aligns numbered antibody annotations to observed structure residues;
  * records coordinate/alignment QC for every retained sample;
  * uses correct same-chain flags for spatial edges;
  * distinguishes expected graph-QC exclusions from pipeline/contract errors;
  * can quarantine QC exclusions in every split without hiding hard errors;
  * requires complete N/CA/C/O coordinates at designable CDR positions.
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
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover - optional acceleration
    cKDTree = None


AA3_TO_AA1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "X", "PYL": "X", "SEP": "S", "TPO": "T",
    "PTR": "Y", "CSO": "C", "CSD": "C", "CME": "C", "KCX": "K",
    "MLY": "K", "M3L": "K", "HYP": "P",
}
VALID_SPLITS = {"train", "val", "test"}
BB_ATOMS = ("N", "CA", "C", "O")
MISSING_TEXT = {"", "nan", "none", "null", "na", "n/a", "-"}

QC_FAILURE_PATTERNS = (
    ("CHAIN_SEQUENCE_IDENTITY", r"^(?:heavy|light) sequence/PDB identity "),
    (
        "NUMBERED_ANNOTATION_COVERAGE",
        r"^(?:heavy|light) numbered annotation coverage ",
    ),
    ("DESIGN_CA_MISSING", r"^(?:heavy|light) design residue lacks CA "),
    ("DESIGN_BACKBONE_INCOMPLETE", r"^CDR full-backbone fraction "),
    ("NO_CDR_ANTIGEN_CONTACT", r"^CDR-antigen CA contacts "),
)


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    text = str(value).strip()
    return "" if text.lower() in MISSING_TEXT else text


def clean_sequence(value: Any) -> str:
    return re.sub(r"[^A-Za-z]", "", clean_text(value)).upper()


def normalize_split(value: Any) -> str:
    split = clean_text(value).lower()
    aliases = {
        "training": "train", "tr": "train",
        "validation": "val", "valid": "val", "dev": "val",
        "testing": "test", "te": "test",
    }
    return aliases.get(split, split)


def parse_json_list(value: Any, field: str) -> List[Any]:
    if isinstance(value, list):
        return value
    text = clean_text(value)
    if not text:
        raise ValueError(f"missing required JSON-list field: {field}")
    try:
        parsed = json.loads(text)
    except Exception as exc:
        raise ValueError(f"invalid JSON in {field}: {exc}") from exc
    if not isinstance(parsed, list):
        raise ValueError(f"{field} must decode to a list")
    return parsed


def parse_chain_list(value: Any) -> List[str]:
    if isinstance(value, (list, tuple, set)):
        return list(
            dict.fromkeys(clean_text(item) for item in value if clean_text(item))
        )
    text = clean_text(value)
    if not text:
        return []
    if text[0] in "[(" and text[-1] in "])":
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(text)
            except Exception:
                continue
            if isinstance(parsed, (list, tuple, set)):
                return list(
                    dict.fromkeys(
                        clean_text(item) for item in parsed if clean_text(item)
                    )
                )
    values = [x.strip() for x in re.split(r"[;,|]+", text) if x.strip()]
    return list(dict.fromkeys(values))


def resolve_antigen_chain_ids(
    row: pd.Series,
    antigen_chain_col: str,
    available_chains: Sequence[str],
    antibody_chains: Sequence[str],
) -> Tuple[List[str], str]:
    """Resolve SAbDab2 antigen chains without corrupting multi-character IDs.

    The SAbDab2 preparation stage already validates the mmCIF and records the
    authoritative result in ``detected_antigen_chains_json``.  Prefer that
    field.  For older manifests, a compact value such as ``AB`` is expanded to
    ``A`` and ``B`` only when ``AB`` itself is not a structure chain and both
    one-character chains really exist.
    """
    available = set(str(value) for value in available_chains)
    antibody = set(str(value) for value in antibody_chains if str(value))

    detected = parse_chain_list(row.get("detected_antigen_chains_json", ""))
    if detected:
        resolved = [
            chain for chain in detected
            if chain in available and chain not in antibody
        ]
        if resolved:
            return list(dict.fromkeys(resolved)), "detected_antigen_chains_json"

    raw = parse_chain_list(row.get(antigen_chain_col, ""))
    resolved: List[str] = []
    for token in raw:
        if token in available:
            resolved.append(token)
            continue
        if (
            len(token) > 1
            and all(character in available for character in token)
        ):
            resolved.extend(list(token))
    resolved = [
        chain for chain in dict.fromkeys(resolved)
        if chain not in antibody
    ]
    return resolved, "manifest_antigen_chains"


def classify_graph_failure(exc: Exception) -> Tuple[str, str]:
    """Return (failure_category, failure_code) for audit and policy decisions."""
    message = str(exc)
    for code, pattern in QC_FAILURE_PATTERNS:
        if re.search(pattern, message):
            return "qc_exclusion", code
    if isinstance(exc, FileNotFoundError):
        return "hard_error", "STRUCTURE_FILE_NOT_FOUND"
    if isinstance(exc, ImportError):
        return "hard_error", "DEPENDENCY_ERROR"
    hard_patterns = (
        ("HEAVY_CHAIN_NOT_FOUND", r"^heavy chain missing from PDB:"),
        ("LIGHT_CHAIN_NOT_FOUND", r"^light chain missing from PDB:"),
        ("ANTIGEN_CHAIN_NOT_FOUND", r"^no mapped antigen chain is present"),
        ("IDENTICAL_ANTIBODY_CHAINS", r"^heavy and light chain IDs are identical"),
        ("ANNOTATION_CONTRACT_ERROR", r"(annotation lengths disagree|annotation length invalid|missing required JSON-list|invalid JSON in)"),
        ("DOMAIN_MAPPING_ERROR", r"(domain span out of bounds|ANARCI .*domain|annotations cover .* no domain start)"),
        ("NO_DESIGN_NODES", r"^graph contains no designable CDR nodes"),
        ("STRUCTURE_FORMAT_ERROR", r"^(unsupported structure format|mmCIF contains no coordinate models)"),
    )
    for code, pattern in hard_patterns:
        if re.search(pattern, message):
            return "hard_error", code
    return "hard_error", "UNCLASSIFIED_ERROR"


def jsonable(value: Any) -> Any:
    if value is pd.NA:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return value


def residue_sort_key(resseq: str, icode: str) -> Tuple[int, str]:
    try:
        number = int(str(resseq).strip())
    except Exception:
        number = 10**9
    return number, clean_text(icode)


def atom_is_hydrogen(atom_name: str, element: str) -> bool:
    element = clean_text(element).upper()
    if element:
        return element in {"H", "D"}
    return atom_name.lstrip("0123456789").upper().startswith(("H", "D"))


def normalize_altloc(value: Any) -> str:
    text = str(value).strip()
    return "" if text in {"", "\x00", ".", "?"} else text


def parse_pdb_residues(pdb_path: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Parse the first PDB model with deterministic alternate-location choice."""
    residues: Dict[str, Dict[Tuple[str, str], Dict[str, Any]]] = defaultdict(dict)
    in_first_model = True
    saw_model = False

    with pdb_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            record = line[:6].strip()
            if record == "MODEL":
                if saw_model:
                    in_first_model = False
                else:
                    saw_model = True
                    in_first_model = True
                continue
            if record == "ENDMDL" and in_first_model:
                break
            if not in_first_model or record not in {"ATOM", "HETATM"} or len(line) < 54:
                continue

            resname = line[17:20].strip().upper()
            if record == "HETATM" and resname not in AA3_TO_AA1:
                continue
            atom_name = line[12:16].strip()
            altloc = line[16].strip()
            chain_id = line[21].strip() or "_"
            resseq = line[22:26].strip()
            icode = line[26].strip()
            element = line[76:78].strip() if len(line) >= 78 else ""
            try:
                xyz = [
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                ]
                occupancy = float(line[54:60].strip() or 0.0)
            except Exception:
                continue

            key = (resseq, icode)
            if key not in residues[chain_id]:
                residues[chain_id][key] = {
                    "chain_id": chain_id,
                    "resseq": resseq,
                    "icode": icode,
                    "resname": resname,
                    "aa": AA3_TO_AA1.get(resname, "X"),
                    "atoms": {},
                    "_atom_rank": {},
                }
            residue = residues[chain_id][key]
            # blank altloc > A > other; occupancy breaks ties.
            alt_priority = 2 if altloc == "" else (1 if altloc == "A" else 0)
            rank = (alt_priority, occupancy)
            if atom_name not in residue["_atom_rank"] or rank > residue["_atom_rank"][atom_name]:
                residue["_atom_rank"][atom_name] = rank
                residue["atoms"][atom_name] = xyz
                residue.setdefault("heavy_atom_coords", {})[atom_name] = (
                    None if atom_is_hydrogen(atom_name, element) else xyz
                )

    output: Dict[str, List[Dict[str, Any]]] = {}
    for chain_id, chain_map in residues.items():
        chain = []
        for residue in chain_map.values():
            residue.pop("_atom_rank", None)
            heavy = residue.pop("heavy_atom_coords", {})
            residue["heavy_atoms"] = [v for v in heavy.values() if v is not None]
            chain.append(residue)
        output[chain_id] = sorted(
            chain, key=lambda r: residue_sort_key(r["resseq"], r["icode"])
        )
    return output


def parse_mmcif_residues(cif_path: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Parse the first mmCIF model with deterministic alternate-location choice."""
    try:
        import gemmi
    except Exception as exc:
        raise ImportError(
            "gemmi is required for .cif/.mmcif input. Install it with "
            "`python -m pip install 'gemmi>=0.6'`."
        ) from exc

    structure = gemmi.read_structure(str(cif_path))
    if len(structure) == 0:
        raise ValueError(f"mmCIF contains no coordinate models: {cif_path}")
    model = structure[0]
    residues: Dict[str, Dict[Tuple[str, str], Dict[str, Any]]] = defaultdict(dict)

    for chain in model:
        chain_id = clean_text(chain.name) or "_"
        for source_residue in chain:
            resname = clean_text(source_residue.name).upper()
            if resname not in AA3_TO_AA1:
                continue
            resseq = str(source_residue.seqid.num)
            icode = normalize_altloc(source_residue.seqid.icode)
            key = (resseq, icode)
            if key not in residues[chain_id]:
                residues[chain_id][key] = {
                    "chain_id": chain_id,
                    "resseq": resseq,
                    "icode": icode,
                    "resname": resname,
                    "aa": AA3_TO_AA1.get(resname, "X"),
                    "atoms": {},
                    "_atom_rank": {},
                    "_heavy_atom_coords": {},
                }
            residue = residues[chain_id][key]
            for atom in source_residue:
                atom_name = clean_text(atom.name)
                if not atom_name:
                    continue
                altloc = normalize_altloc(atom.altloc)
                occupancy = float(atom.occ)
                alt_priority = 2 if altloc == "" else (1 if altloc == "A" else 0)
                rank = (alt_priority, occupancy)
                if (
                    atom_name in residue["_atom_rank"]
                    and rank <= residue["_atom_rank"][atom_name]
                ):
                    continue
                xyz = [
                    float(atom.pos.x),
                    float(atom.pos.y),
                    float(atom.pos.z),
                ]
                residue["_atom_rank"][atom_name] = rank
                residue["atoms"][atom_name] = xyz
                element = clean_text(getattr(atom.element, "name", ""))
                residue["_heavy_atom_coords"][atom_name] = (
                    None if atom_is_hydrogen(atom_name, element) else xyz
                )

    output: Dict[str, List[Dict[str, Any]]] = {}
    for chain_id, chain_map in residues.items():
        chain = []
        for residue in chain_map.values():
            residue.pop("_atom_rank", None)
            heavy = residue.pop("_heavy_atom_coords", {})
            residue["heavy_atoms"] = [v for v in heavy.values() if v is not None]
            chain.append(residue)
        output[chain_id] = sorted(
            chain, key=lambda r: residue_sort_key(r["resseq"], r["icode"])
        )
    return output


def parse_structure_residues(
    structure_path: Path,
) -> Dict[str, List[Dict[str, Any]]]:
    suffix = structure_path.suffix.lower()
    if suffix in {".cif", ".mmcif"}:
        return parse_mmcif_residues(structure_path)
    if suffix in {".pdb", ".ent"}:
        return parse_pdb_residues(structure_path)
    raise ValueError(
        f"unsupported structure format {suffix!r}: {structure_path}; "
        "expected .pdb, .ent, .cif, or .mmcif"
    )


def resolve_structure_path(
    row: pd.Series,
    structure_root: Optional[Path],
    sample_id: str,
) -> Tuple[Path, str]:
    """Resolve a manifest path, with an explicit-root fallback for moved data."""
    raw_values = [
        clean_text(row.get("pdb_path", "")),
        clean_text(row.get("cif_path", "")),
    ]
    seen: set[str] = set()
    candidates: List[Tuple[Path, str]] = []

    def add(path: Path, mode: str) -> None:
        key = str(path)
        if key not in seen:
            seen.add(key)
            candidates.append((path, mode))

    for raw in raw_values:
        if raw:
            add(Path(raw), "manifest_path")
    if structure_root is not None:
        for raw in raw_values:
            if raw:
                add(structure_root / Path(raw).name, "structure_root_basename")
        for suffix in (".cif", ".mmcif", ".pdb", ".ent"):
            add(structure_root / f"{sample_id}{suffix}", "structure_root_sample_id")

    for path, mode in candidates:
        if path.is_file():
            return path.resolve(), mode
    attempted = ", ".join(str(path) for path, _mode in candidates) or "<none>"
    raise FileNotFoundError(
        f"structure file not found for {sample_id}; attempted: {attempted}"
    )


def align_query_to_observed(
    query: str, observed: str
) -> Tuple[Dict[int, int], float, float]:
    """Needleman-Wunsch alignment; return query->observed map, identity, coverage."""
    n, m = len(query), len(observed)
    if n == 0 or m == 0:
        return {}, 0.0, 0.0
    score = np.zeros((n + 1, m + 1), dtype=np.int16)
    trace = np.zeros((n + 1, m + 1), dtype=np.int8)
    score[:, 0] = np.arange(n + 1, dtype=np.int16) * -2
    score[0, :] = np.arange(m + 1, dtype=np.int16) * -2
    trace[1:, 0] = 1
    trace[0, 1:] = 2
    for i in range(1, n + 1):
        qi = query[i - 1]
        for j in range(1, m + 1):
            oj = observed[j - 1]
            match = 2 if qi == oj else (0 if "X" in {qi, oj} else -1)
            candidates = (
                int(score[i - 1, j - 1]) + match,
                int(score[i - 1, j]) - 2,
                int(score[i, j - 1]) - 2,
            )
            move = int(np.argmax(candidates))
            score[i, j] = candidates[move]
            trace[i, j] = move

    mapping: Dict[int, int] = {}
    matches = 0
    aligned_pairs = 0
    i, j = n, m
    while i > 0 or j > 0:
        move = int(trace[i, j])
        if i > 0 and j > 0 and move == 0:
            mapping[i - 1] = j - 1
            aligned_pairs += 1
            if query[i - 1] == observed[j - 1] or "X" in {query[i - 1], observed[j - 1]}:
                matches += 1
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or move == 1):
            i -= 1
        else:
            j -= 1
    identity = matches / max(aligned_pairs, 1)
    coverage = len(mapping) / max(n, 1)
    return mapping, float(identity), float(coverage)


def infer_anarci_domain_start(
    sequence: str, expected_length: int, scheme: str
) -> Tuple[int, str]:
    try:
        from anarci import anarci
    except Exception as exc:
        raise ImportError(
            "ANARCI is required to locate a shorter numbered domain inside the "
            "PDB-observed chain sequence. Install ANARCI or provide "
            "heavy/light_domain_start columns."
        ) from exc
    numbering, _details, _hits = anarci(
        [("query", sequence)],
        scheme=scheme,
        output=False,
        assign_germline=False,
    )
    if not numbering or not numbering[0] or not numbering[0][0]:
        raise ValueError("ANARCI could not locate a variable domain")
    domain = numbering[0][0]
    numbered_sequence = "".join(
        str(aa) for _position, aa in domain[0] if str(aa) != "-"
    )
    if len(numbered_sequence) != expected_length:
        raise ValueError(
            f"ANARCI numbered sequence length {len(numbered_sequence)} does not "
            f"match saved annotation length {expected_length}"
        )
    occurrences = [
        match.start()
        for match in re.finditer(re.escape(numbered_sequence), sequence)
    ]
    if len(occurrences) == 1:
        return occurrences[0], "anarci_exact_subsequence"
    try:
        domain_start = int(domain[1])
    except Exception as exc:
        raise ValueError(
            "ANARCI domain sequence is not a unique exact subsequence and no "
            "domain start was returned"
        ) from exc
    if sequence[domain_start : domain_start + expected_length] != numbered_sequence:
        raise ValueError(
            "ANARCI domain start does not reproduce the saved numbered sequence"
        )
    return domain_start, "anarci_domain_start"


def annotation_bundle(
    row: pd.Series, prefix: str, annotation_span_policy: str
) -> Dict[str, Any]:
    seq = clean_sequence(row.get(f"{prefix}_seq", ""))
    if not seq:
        raise ValueError(f"missing {prefix}_seq")
    fields = {
        "numbering": parse_json_list(
            row.get(f"{prefix}_numbering_positions"), f"{prefix}_numbering_positions"
        ),
        "region": parse_json_list(
            row.get(f"{prefix}_region_labels"), f"{prefix}_region_labels"
        ),
        "cdr": parse_json_list(row.get(f"{prefix}_cdr_mask"), f"{prefix}_cdr_mask"),
        "framework": parse_json_list(
            row.get(f"{prefix}_framework_mask"), f"{prefix}_framework_mask"
        ),
        "design": parse_json_list(
            row.get(f"{prefix}_design_mask"), f"{prefix}_design_mask"
        ),
        "fixed": parse_json_list(
            row.get(f"{prefix}_fixed_mask"), f"{prefix}_fixed_mask"
        ),
    }
    lengths = {name: len(values) for name, values in fields.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"{prefix} annotation lengths disagree: {lengths}")
    n_ann = next(iter(lengths.values()))
    if n_ann == 0 or n_ann > len(seq):
        raise ValueError(
            f"{prefix} annotation length invalid: annotations={n_ann}, sequence={len(seq)}"
        )

    start_field = clean_text(row.get(f"{prefix}_domain_start", ""))
    if start_field:
        domain_start = int(float(start_field))
        mapping_mode = "provided_domain_start"
    elif clean_text(row.get(f"{prefix}_domain_start_1based", "")):
        domain_start = int(float(row[f"{prefix}_domain_start_1based"])) - 1
        mapping_mode = "provided_domain_start_1based"
    elif n_ann == len(seq):
        domain_start = 0
        mapping_mode = "full_length"
    elif annotation_span_policy == "anarci":
        scheme = clean_text(row.get("numbering_scheme", "imgt")).lower() or "imgt"
        domain_start, mapping_mode = infer_anarci_domain_start(
            seq, n_ann, scheme
        )
    elif annotation_span_policy == "prefix":
        domain_start = 0
        mapping_mode = "prefix_assumption"
    else:
        raise ValueError(
            f"{prefix} annotations cover {n_ann}/{len(seq)} residues but no "
            f"domain start is provided; annotation_span_policy={annotation_span_policy}"
        )
    if domain_start < 0 or domain_start + n_ann > len(seq):
        raise ValueError(
            f"{prefix} domain span out of bounds: start={domain_start}, "
            f"n={n_ann}, sequence={len(seq)}"
        )
    return {
        "sequence": seq,
        "domain_start": domain_start,
        "n_annotations": n_ann,
        "mapping_mode": mapping_mode,
        **fields,
    }


def make_node(
    residue: Dict[str, Any],
    node_idx: int,
    role: str,
    region: str,
    numbering: Optional[str],
    cdr: bool,
    framework: bool,
    design: bool,
    fixed: bool,
    sequence_index: Optional[int],
    annotation_index: Optional[int],
) -> Dict[str, Any]:
    atoms = residue.get("atoms", {})
    return {
        "node_idx": node_idx,
        "chain_id": residue["chain_id"],
        "resseq": residue["resseq"],
        "icode": residue["icode"],
        "resname": residue["resname"],
        "aa": residue["aa"],
        "node_role": role,
        "region_label": region,
        "numbering_position": numbering,
        "sequence_index": sequence_index,
        "annotation_index": annotation_index,
        "cdr_mask": int(cdr),
        "framework_mask": int(framework),
        "design_mask": int(design),
        "fixed_mask": int(fixed),
        "coords": {atom: atoms.get(atom) for atom in BB_ATOMS},
    }


def build_antibody_nodes(
    residues: List[Dict[str, Any]],
    bundle: Dict[str, Any],
    role: str,
    start_idx: int,
    min_identity: float,
    min_annotation_coverage: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    observed = "".join(r["aa"] for r in residues)
    mapping, identity, sequence_coverage = align_query_to_observed(
        bundle["sequence"], observed
    )
    if identity < min_identity:
        raise ValueError(
            f"{role} sequence/PDB identity {identity:.4f} < {min_identity:.4f}"
        )

    nodes = []
    mapped_annotation = 0
    aa_disagreements = 0
    full_bb_design = 0
    n_design = 0
    domain_start = int(bundle["domain_start"])
    for ann_idx in range(int(bundle["n_annotations"])):
        seq_idx = domain_start + ann_idx
        if seq_idx not in mapping:
            continue
        residue = residues[mapping[seq_idx]]
        design = bool(int(bundle["design"][ann_idx]))
        if residue.get("atoms", {}).get("CA") is None:
            if design:
                raise ValueError(
                    f"{role} design residue lacks CA at annotation index {ann_idx}"
                )
            continue
        mapped_annotation += 1
        if (
            bundle["sequence"][seq_idx] != residue["aa"]
            and "X" not in {bundle["sequence"][seq_idx], residue["aa"]}
        ):
            aa_disagreements += 1
        if design:
            n_design += 1
            if all(residue.get("atoms", {}).get(atom) is not None for atom in BB_ATOMS):
                full_bb_design += 1
        nodes.append(
            make_node(
                residue=residue,
                node_idx=start_idx + len(nodes),
                role=role,
                region=str(bundle["region"][ann_idx]),
                numbering=str(bundle["numbering"][ann_idx]),
                cdr=bool(int(bundle["cdr"][ann_idx])),
                framework=bool(int(bundle["framework"][ann_idx])),
                design=design,
                fixed=bool(int(bundle["fixed"][ann_idx])),
                sequence_index=seq_idx,
                annotation_index=ann_idx,
            )
        )
    annotation_coverage = mapped_annotation / max(int(bundle["n_annotations"]), 1)
    if annotation_coverage < min_annotation_coverage:
        raise ValueError(
            f"{role} numbered annotation coverage {annotation_coverage:.4f} "
            f"< {min_annotation_coverage:.4f}"
        )
    return nodes, {
        "sequence_identity": identity,
        "sequence_coverage": sequence_coverage,
        "annotation_coverage": annotation_coverage,
        "aa_disagreements": aa_disagreements,
        "n_design": n_design,
        "n_design_full_bb": full_bb_design,
        "design_full_bb_fraction": full_bb_design / max(n_design, 1),
        "annotation_mapping_mode": bundle["mapping_mode"],
    }


def sequential_edges(nodes: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_chain: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for node in nodes:
        by_chain[str(node["chain_id"])].append(node)
    edges = []
    for chain_nodes in by_chain.values():
        chain_nodes = sorted(chain_nodes, key=lambda n: int(n["node_idx"]))
        for left, right in zip(chain_nodes, chain_nodes[1:]):
            for src, dst in ((left, right), (right, left)):
                edges.append(
                    {
                        "src": int(src["node_idx"]),
                        "dst": int(dst["node_idx"]),
                        "edge_type": "sequential",
                        "same_chain": 1,
                    }
                )
    return edges


def ca_spatial_pairs(
    nodes: Sequence[Dict[str, Any]], cutoff: float
) -> Iterable[Tuple[int, int]]:
    valid = [
        (int(node["node_idx"]), node["coords"].get("CA"))
        for node in nodes
        if node["coords"].get("CA") is not None
    ]
    if len(valid) < 2:
        return []
    node_ids = np.asarray([x[0] for x in valid], dtype=np.int64)
    coords = np.asarray([x[1] for x in valid], dtype=np.float32)
    if cKDTree is not None:
        local_pairs = sorted(cKDTree(coords).query_pairs(r=float(cutoff)))
        return [(int(node_ids[i]), int(node_ids[j])) for i, j in local_pairs]
    pairs: List[Tuple[int, int]] = []
    cutoff2 = float(cutoff) ** 2
    for i in range(len(coords) - 1):
        hits = np.where(np.sum((coords[i + 1 :] - coords[i]) ** 2, axis=1) <= cutoff2)[0]
        pairs.extend((int(node_ids[i]), int(node_ids[i + 1 + j])) for j in hits)
    return pairs


def build_geometry_edges(
    nodes: Sequence[Dict[str, Any]], cutoff: float
) -> List[Dict[str, Any]]:
    by_idx = {int(n["node_idx"]): n for n in nodes}
    edges: List[Dict[str, Any]] = []
    for first, second in ca_spatial_pairs(nodes, cutoff):
        a, b = by_idx[first], by_idx[second]
        same_chain = int(str(a["chain_id"]) == str(b["chain_id"]))
        roles = {str(a["node_role"]), str(b["node_role"])}
        cross_interface = (
            "antigen" in roles
            and bool(roles & {"heavy", "light"})
        )
        for src, dst in ((first, second), (second, first)):
            edges.append(
                {
                    "src": src,
                    "dst": dst,
                    "edge_type": "spatial",
                    "same_chain": same_chain,
                }
            )
            if cross_interface:
                edges.append(
                    {
                        "src": src,
                        "dst": dst,
                        "edge_type": "interface",
                        "same_chain": 0,
                    }
                )
    return edges


def deduplicate_edges(edges: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    result = []
    for edge in edges:
        key = (int(edge["src"]), int(edge["dst"]), str(edge["edge_type"]))
        if key not in seen:
            seen.add(key)
            result.append(edge)
    return result


def count_cdr_antigen_ca_contacts(
    nodes: Sequence[Dict[str, Any]], cutoff: float
) -> int:
    cdr = [
        n["coords"]["CA"]
        for n in nodes
        if int(n.get("design_mask", 0)) == 1 and n["coords"].get("CA") is not None
    ]
    antigen = [
        n["coords"]["CA"]
        for n in nodes
        if n.get("node_role") == "antigen" and n["coords"].get("CA") is not None
    ]
    if not cdr or not antigen:
        return 0
    ag = np.asarray(antigen, dtype=np.float32)
    cutoff2 = float(cutoff) ** 2
    return int(
        sum(np.any(np.sum((ag - np.asarray(coord)) ** 2, axis=1) <= cutoff2) for coord in cdr)
    )


def choose_sample_id(row: pd.Series, sample_id_col: Optional[str]) -> str:
    candidates = []
    if sample_id_col:
        candidates.append(row.get(sample_id_col, ""))
    candidates.extend([row.get("sample_id", ""), row.get("entry", "")])
    for value in candidates:
        text = clean_text(value)
        if text:
            return text
    pdb_id = clean_text(row.get("pdb_id", "")).lower()
    heavy = clean_text(row.get("rep_heavy_chain", ""))
    light = clean_text(row.get("rep_light_chain", ""))
    antigen = "-".join(parse_chain_list(row.get("antigen_chains", "")))
    if not pdb_id:
        raise ValueError("cannot derive sample_id: no sample_id/entry/pdb_id")
    return "_".join(x for x in [pdb_id, heavy, light, antigen] if x)


def build_graph(
    row: pd.Series,
    args: argparse.Namespace,
    sample_id: str,
    split: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    pdb_path, path_resolution = resolve_structure_path(
        row, args.structure_root, sample_id
    )
    chains = parse_structure_residues(pdb_path)
    heavy_chain = clean_text(row.get(args.heavy_chain_col, ""))
    light_chain = clean_text(row.get(args.light_chain_col, ""))
    if not heavy_chain or heavy_chain not in chains:
        raise ValueError(f"heavy chain missing from PDB: {heavy_chain!r}")
    if not light_chain or light_chain not in chains:
        raise ValueError(f"light chain missing from PDB: {light_chain!r}")
    if heavy_chain == light_chain:
        raise ValueError("heavy and light chain IDs are identical")
    antigen_chains, antigen_chain_resolution = resolve_antigen_chain_ids(
        row=row,
        antigen_chain_col=args.antigen_chains_col,
        available_chains=list(chains),
        antibody_chains=[heavy_chain, light_chain],
    )
    if not antigen_chains:
        raise ValueError("no mapped antigen chain is present in PDB")

    heavy_bundle = annotation_bundle(row, "heavy", args.annotation_span_policy)
    light_bundle = annotation_bundle(row, "light", args.annotation_span_policy)
    heavy_nodes, heavy_qc = build_antibody_nodes(
        chains[heavy_chain], heavy_bundle, "heavy", 0,
        args.min_chain_identity, args.min_annotation_coverage,
    )
    light_nodes, light_qc = build_antibody_nodes(
        chains[light_chain], light_bundle, "light", len(heavy_nodes),
        args.min_chain_identity, args.min_annotation_coverage,
    )
    nodes = heavy_nodes + light_nodes
    for antigen_chain in antigen_chains:
        for residue in chains[antigen_chain]:
            if residue.get("atoms", {}).get("CA") is None:
                continue
            nodes.append(
                make_node(
                    residue=residue,
                    node_idx=len(nodes),
                    role="antigen",
                    region="ANTIGEN",
                    numbering=None,
                    cdr=False,
                    framework=False,
                    design=False,
                    fixed=True,
                    sequence_index=None,
                    annotation_index=None,
                )
            )
    n_design = sum(int(n["design_mask"]) for n in nodes)
    if n_design == 0:
        raise ValueError("graph contains no designable CDR nodes")
    design_full = sum(
        int(
            int(n["design_mask"]) == 1
            and all(n["coords"].get(atom) is not None for atom in BB_ATOMS)
        )
        for n in nodes
    )
    design_bb_fraction = design_full / n_design
    if design_bb_fraction < args.min_cdr_full_bb_fraction:
        raise ValueError(
            f"CDR full-backbone fraction {design_bb_fraction:.4f} "
            f"< {args.min_cdr_full_bb_fraction:.4f}"
        )
    cdr_ag_contacts = count_cdr_antigen_ca_contacts(
        nodes, cutoff=args.interface_cutoff
    )
    if cdr_ag_contacts < args.min_cdr_antigen_contacts:
        raise ValueError(
            f"CDR-antigen CA contacts {cdr_ag_contacts} "
            f"< {args.min_cdr_antigen_contacts}"
        )

    edges = deduplicate_edges(
        sequential_edges(nodes) + build_geometry_edges(nodes, args.spatial_cutoff)
    )
    source = clean_text(
        row.get("source_database", row.get("source", "sabdab"))
    ).lower() or "sabdab"
    graph = {
        "schema_version": "xabgen_graph_metadata_v3",
        "sample_id": sample_id,
        "pdb_id": clean_text(row.get("pdb_id", "")).lower(),
        "entry": clean_text(row.get("entry", sample_id)),
        "source_database": source,
        "split": split,
        "split_source_column": args.split_col,
        "pdb_path": str(pdb_path),
        "structure_format": (
            "mmcif" if pdb_path.suffix.lower() in {".cif", ".mmcif"} else "pdb"
        ),
        "structure_path_resolution": path_resolution,
        "heavy_chain": heavy_chain,
        "light_chain": light_chain,
        "antigen_chains": antigen_chains,
        "antigen_chain_resolution": antigen_chain_resolution,
        "n_nodes": len(nodes),
        "n_edges": len(edges),
        "nodes": nodes,
        "edges": edges,
        "qc": {
            "heavy": heavy_qc,
            "light": light_qc,
            "n_design": n_design,
            "design_full_bb_fraction": design_bb_fraction,
            "n_cdr_antigen_ca_contacts": cdr_ag_contacts,
        },
    }
    qc_row = {
        "sample_id": sample_id,
        "pdb_id": graph["pdb_id"],
        "source_database": source,
        "split": split,
        "n_nodes": len(nodes),
        "n_edges": len(edges),
        "n_design": n_design,
        "cdr_full_bb_fraction": design_bb_fraction,
        "n_cdr_antigen_ca_contacts": cdr_ag_contacts,
        "heavy_identity": heavy_qc["sequence_identity"],
        "light_identity": light_qc["sequence_identity"],
        "heavy_annotation_coverage": heavy_qc["annotation_coverage"],
        "light_annotation_coverage": light_qc["annotation_coverage"],
        "heavy_annotation_mapping_mode": heavy_qc["annotation_mapping_mode"],
        "light_annotation_mapping_mode": light_qc["annotation_mapping_mode"],
        "antigen_chain_resolution": antigen_chain_resolution,
    }
    return graph, qc_row


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(jsonable(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build graph metadata from a numbered CSV with frozen splits."
    )
    parser.add_argument("--input_csv", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--split_col", default="split")
    parser.add_argument(
        "--structure_root",
        type=Path,
        default=None,
        help=(
            "Directory containing structure files. When a manifest path is "
            "stale, resolve by basename or sample_id under this directory."
        ),
    )
    parser.add_argument("--sample_id_col", default=None)
    parser.add_argument("--heavy_chain_col", default="rep_heavy_chain")
    parser.add_argument("--light_chain_col", default="rep_light_chain")
    parser.add_argument("--antigen_chains_col", default="antigen_chains")
    parser.add_argument("--spatial_cutoff", type=float, default=10.0)
    parser.add_argument("--interface_cutoff", type=float, default=10.0)
    parser.add_argument("--min_chain_identity", type=float, default=0.95)
    parser.add_argument("--min_annotation_coverage", type=float, default=0.95)
    parser.add_argument(
        "--annotation_span_policy",
        choices=["anarci", "prefix", "require_explicit"],
        default="anarci",
        help=(
            "How to locate saved annotations when they cover only part of the "
            "observed chain. 'anarci' is recommended; 'prefix' reproduces the "
            "legacy assumption."
        ),
    )
    parser.add_argument("--min_cdr_full_bb_fraction", type=float, default=1.0)
    parser.add_argument("--min_cdr_antigen_contacts", type=int, default=1)
    parser.add_argument("--max_train_failure_fraction", type=float, default=0.05)
    parser.add_argument(
        "--failure_policy",
        choices=["strict", "quarantine_qc"],
        default="strict",
        help=(
            "strict reproduces the old stop rule. quarantine_qc permits expected "
            "coordinate/alignment QC exclusions in train/val/test, but still "
            "fails on every pipeline/contract error."
        ),
    )
    parser.add_argument(
        "--min_split_retention",
        type=float,
        default=0.50,
        help=(
            "With --failure_policy quarantine_qc, each split must retain at "
            "least this fraction of its frozen members."
        ),
    )
    parser.add_argument(
        "--allow_eval_failures",
        action="store_true",
        help="Not recommended: allow val/test rows to be quarantined.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--inference_only", action="store_true", help="Allow a test-only custom inference dataset; do not require train/val splits.")
    args = parser.parse_args()
    if not 0.0 <= args.min_split_retention <= 1.0:
        parser.error("--min_split_retention must be in [0, 1]")

    if not args.input_csv.is_file():
        raise FileNotFoundError(args.input_csv)
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {args.out_dir}. Use a new RUN_TAG "
            "or pass --overwrite."
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input_csv, dtype=str, keep_default_na=False, low_memory=False)
    if args.split_col not in df.columns:
        raise ValueError(
            f"split column {args.split_col!r} not found. Available={df.columns.tolist()}"
        )
    df["_resolved_split"] = df[args.split_col].map(normalize_split)
    if args.inference_only and set(df["_resolved_split"]) != {"test"}:
        raise ValueError("--inference_only requires every input row to resolve to split=test")
    invalid = df.loc[~df["_resolved_split"].isin(VALID_SPLITS)]
    if not invalid.empty:
        invalid.to_csv(args.out_dir / "invalid_split_rows.csv", index=False)
        raise ValueError(
            f"{len(invalid)} rows have invalid/missing precomputed split values; "
            "see invalid_split_rows.csv"
        )

    sample_ids = [
        choose_sample_id(row, args.sample_id_col) for _, row in df.iterrows()
    ]
    duplicates = pd.Series(sample_ids).value_counts()
    duplicates = duplicates[duplicates > 1]
    if not duplicates.empty:
        duplicates.rename_axis("sample_id").reset_index(name="count").to_csv(
            args.out_dir / "duplicate_sample_ids.csv", index=False
        )
        raise ValueError(
            f"{len(duplicates)} duplicate sample IDs detected; see duplicate_sample_ids.csv"
        )

    graph_path = args.out_dir / "graph_metadata.jsonl"
    qc_rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    split_counts_input = df["_resolved_split"].value_counts().to_dict()
    split_counts_built = {split: 0 for split in sorted(VALID_SPLITS)}
    with graph_path.open("w", encoding="utf-8") as output:
        for row_number, ((_, row), sample_id) in enumerate(
            zip(df.iterrows(), sample_ids), start=2
        ):
            split = str(row["_resolved_split"])
            try:
                graph, qc = build_graph(row, args, sample_id, split)
                output.write(json.dumps(jsonable(graph), ensure_ascii=False) + "\n")
                qc_rows.append(qc)
                split_counts_built[split] += 1
            except Exception as exc:
                failure_category, failure_code = classify_graph_failure(exc)
                failures.append(
                    {
                        "csv_row_number": row_number,
                        "sample_id": sample_id,
                        "pdb_id": clean_text(row.get("pdb_id", "")),
                        "split": split,
                        "pdb_path": clean_text(row.get("pdb_path", "")),
                        "error_type": type(exc).__name__,
                        "failure_category": failure_category,
                        "failure_code": failure_code,
                        "error": str(exc),
                    }
                )

    qc_columns = [
        "sample_id", "pdb_id", "source_database", "split", "n_nodes",
        "n_edges", "n_design", "cdr_full_bb_fraction",
        "n_cdr_antigen_ca_contacts", "heavy_identity", "light_identity",
        "heavy_annotation_coverage", "light_annotation_coverage",
        "heavy_annotation_mapping_mode", "light_annotation_mapping_mode",
        "antigen_chain_resolution",
    ]
    failure_columns = [
        "csv_row_number", "sample_id", "pdb_id", "split", "pdb_path",
        "error_type", "failure_category", "failure_code", "error",
    ]
    qc_df = pd.DataFrame(qc_rows, columns=qc_columns)
    fail_df = pd.DataFrame(failures, columns=failure_columns)
    qc_df.to_csv(args.out_dir / "graph_qc_pass.csv", index=False)
    fail_df.to_csv(args.out_dir / "graph_build_failures.csv", index=False)
    split_df = qc_df[
        ["sample_id", "pdb_id", "source_database", "split"]
    ].copy()
    split_df.to_csv(args.out_dir / "graph_splits.csv", index=False)
    for split in ["train", "val", "test"]:
        ids = split_df.loc[split_df["split"] == split, "sample_id"].astype(str)
        (args.out_dir / f"{split}_ids.txt").write_text(
            "".join(f"{sample_id}\n" for sample_id in ids), encoding="utf-8"
        )

    train_input = int(split_counts_input.get("train", 0))
    train_fail = sum(f["split"] == "train" for f in failures)
    eval_fail = sum(f["split"] in {"val", "test"} for f in failures)
    hard_fail = sum(f["failure_category"] == "hard_error" for f in failures)
    qc_exclusions = sum(
        f["failure_category"] == "qc_exclusion" for f in failures
    )
    failure_category_counts = (
        fail_df["failure_category"].value_counts().to_dict()
        if not fail_df.empty else {}
    )
    failure_code_counts = (
        fail_df["failure_code"].value_counts().to_dict()
        if not fail_df.empty else {}
    )
    expected_splits = {"test"} if args.inference_only else set(VALID_SPLITS)
    split_retention = {
        split: split_counts_built.get(split, 0)
        / max(int(split_counts_input.get(split, 0)), 1)
        for split in sorted(VALID_SPLITS)
    }
    checks = {
        "precomputed_split_only": True,
        "all_output_sample_ids_unique": not qc_df["sample_id"].duplicated().any()
        if not qc_df.empty else False,
        "all_splits_nonempty": all(split_counts_built[s] > 0 for s in expected_splits),
        "eval_failures_zero": eval_fail == 0,
        "train_failure_fraction_within_limit": (
            train_fail / max(train_input, 1) <= args.max_train_failure_fraction
        ),
        "hard_failures_zero": hard_fail == 0,
        "all_splits_meet_minimum_retention": all(
            split_retention[split] >= args.min_split_retention
            for split in expected_splits
        ),
    }
    common_passed = (
        checks["precomputed_split_only"]
        and checks["all_output_sample_ids_unique"]
        and checks["all_splits_nonempty"]
    )
    if args.failure_policy == "strict":
        passed = (
            common_passed
            and (checks["eval_failures_zero"] or args.allow_eval_failures)
            and checks["train_failure_fraction_within_limit"]
        )
    else:
        passed = (
            common_passed
            and checks["hard_failures_zero"]
            and checks["all_splits_meet_minimum_retention"]
        )
    summary = {
        "schema_version": "xabgen_graph_build_summary_v3",
        "input_csv": str(args.input_csv),
        "split_column": args.split_col,
        "n_input_rows": len(df),
        "n_graphs_built": len(qc_rows),
        "n_failures": len(failures),
        "split_counts_input": split_counts_input,
        "split_counts_built": split_counts_built,
        "n_train_failures": train_fail,
        "n_eval_failures": eval_fail,
        "n_hard_failures": hard_fail,
        "n_qc_exclusions": qc_exclusions,
        "failure_category_counts": failure_category_counts,
        "failure_code_counts": failure_code_counts,
        "split_retention": split_retention,
        "failure_policy": args.failure_policy,
        "inference_only": bool(args.inference_only),
        "checks": checks,
        "audit_passed": passed,
        "thresholds": {
            "spatial_cutoff": args.spatial_cutoff,
            "interface_cutoff": args.interface_cutoff,
            "min_chain_identity": args.min_chain_identity,
            "min_annotation_coverage": args.min_annotation_coverage,
            "annotation_span_policy": args.annotation_span_policy,
            "min_cdr_full_bb_fraction": args.min_cdr_full_bb_fraction,
            "min_cdr_antigen_contacts": args.min_cdr_antigen_contacts,
            "max_train_failure_fraction": args.max_train_failure_fraction,
            "min_split_retention": args.min_split_retention,
        },
    }
    write_json(args.out_dir / "graph_build_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
