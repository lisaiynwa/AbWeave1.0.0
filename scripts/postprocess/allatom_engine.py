#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Candidate-level OpenMM post-hoc refinement for XAbGen-D. v9 PDBFixer antigen-preserving adapter.

This version fixes the critical issue where raw_pdb was identical to template PDB:
  - uses candidate-specific backbone_key/design_id to load bb_coords_pred
  - accepts candidate_seq/full_designed_seq and legacy sequence columns
  - replaces design-region N/CA/C/O coordinates in the template PDB
  - mutates design residue names to generated sequence
  - removes original design side-chain atoms so PDBFixer can rebuild side chains
  - fails if n_replaced_backbone_atoms == 0

Recommended CPU-only usage:
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python run_posthoc_refine_openmm_candidate_level_v6.py ... --openmm_platform CPU \
    --openmm_temp_root ./openmm_tmp

Recommended CUDA usage with explicit non-/tmp temp/cache directory:
  TMPDIR=./openmm_tmp OPENMM_TEMP_DIR=./openmm_tmp \
  python run_posthoc_refine_openmm_candidate_level_v6.py ... --openmm_platform CUDA \
    --openmm_temp_root ./openmm_tmp --cuda_precision mixed
"""

import argparse
import ast
import glob
import json
import math
import os
import re
import shutil
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

# OpenMM imports are intentionally inside functions where possible to make failures local.

AA1_TO_3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}
BB_ATOMS = ("N", "CA", "C", "O")
BB_ATOM_TO_INDEX = {"N": 0, "CA": 1, "C": 2, "O": 3}

# Globals initialized per worker.
_G_PRED = None
_G_DS_MAP = None
_G_PDB_INDEX = None
_G_ARGS = None


def safe_str(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and math.isnan(x):
        return ""
    return str(x).strip()


def get_candidate_sequence(row) -> str:
    """Resolve the designed sequence from current or legacy XAbGen CSV schemas."""
    for col in [
        "candidate_seq",       # current custom production pipeline
        "full_designed_seq",   # current user-facing export table
        "pred_seq_top1",       # legacy
        "pred_seq_sampled",    # legacy
        "design_seq",          # legacy/OpenMM
    ]:
        if col in row.index:
            seq = safe_str(row.get(col, "")).replace(" ", "").upper()
            if seq:
                return seq
    return ""


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def configure_process_temp_environment(temp_root: str, output_dir: str = "") -> str:
    """Create a per-process OpenMM/CUDA temp directory and force libraries not to use /tmp.

    OpenMM CUDA may compile kernels at runtime and write dependency/cache files to
    the process temporary directory. With many workers, using /tmp can lead to
    missing /tmp/dep-*.d files or CUDA kernel creation failures. This function
    creates a unique directory for the current process and redirects common temp
    variables there before OpenMM/PDBFixer are imported.
    """
    if not temp_root:
        if output_dir:
            temp_root = str(Path(output_dir) / "openmm_tmp")
        else:
            temp_root = str(Path.cwd() / "openmm_tmp")

    root = Path(temp_root).expanduser().resolve()
    worker_dir = root / f"worker_{os.getpid()}"
    ensure_dir(worker_dir)

    # Generic temp variables used by Python, compilers, and many C/CUDA tools.
    for k in ["TMPDIR", "TEMP", "TMP"]:
        os.environ[k] = str(worker_dir)

    # OpenMM/CUDA-related cache/temp hints. Some are version/toolkit dependent;
    # harmless if ignored by the installed stack.
    os.environ["OPENMM_TEMP_DIR"] = str(worker_dir)
    os.environ["OPENMM_CACHE_DIR"] = str(worker_dir / "openmm_cache")
    os.environ["CUDA_CACHE_PATH"] = str(worker_dir / "cuda_cache")
    ensure_dir(Path(os.environ["OPENMM_CACHE_DIR"]))
    ensure_dir(Path(os.environ["CUDA_CACHE_PATH"]))

    return str(worker_dir)


def cuda_property_variants(temp_dir: str = "", precision: str = "mixed", device_index: str = "") -> List[Dict[str, str]]:
    """Return CUDA platform property dictionaries for different OpenMM versions.

    OpenMM versions differ in whether CUDA properties are named Precision/DeviceIndex
    or CudaPrecision/CudaDeviceIndex, and whether temp dir property is TempDirectory
    or CudaTempDirectory. We try several variants in order.
    """
    precision = safe_str(precision) or "mixed"
    device_index = safe_str(device_index)
    temp_dir = safe_str(temp_dir)

    variants: List[Dict[str, str]] = []

    # Newer-style property names.
    p = {"Precision": precision}
    if device_index:
        p["DeviceIndex"] = device_index
    if temp_dir:
        p["TempDirectory"] = temp_dir
    variants.append(p)

    # Legacy CUDA-prefixed property names.
    p = {"CudaPrecision": precision}
    if device_index:
        p["CudaDeviceIndex"] = device_index
    if temp_dir:
        p["CudaTempDirectory"] = temp_dir
    variants.append(p)

    # Mixed variants for installations that accept one naming scheme but not the other.
    if temp_dir:
        p = {"Precision": precision, "CudaTempDirectory": temp_dir}
        if device_index:
            p["DeviceIndex"] = device_index
        variants.append(p)

        p = {"CudaPrecision": precision, "TempDirectory": temp_dir}
        if device_index:
            p["CudaDeviceIndex"] = device_index
        variants.append(p)

    # Final CUDA fallbacks without explicit temp dir. Environment variables above
    # still point away from /tmp.
    p = {"Precision": precision}
    if device_index:
        p["DeviceIndex"] = device_index
    variants.append(p)

    p = {"CudaPrecision": precision}
    if device_index:
        p["CudaDeviceIndex"] = device_index
    variants.append(p)

    # Deduplicate while preserving order.
    out = []
    seen = set()
    for v in variants:
        key = tuple(sorted(v.items()))
        if key not in seen:
            out.append(v)
            seen.add(key)
    return out


def aa_to_resname(aa: str, unknown_policy: str = "ALA") -> Tuple[str, bool]:
    aa = safe_str(aa).upper()
    if aa in AA1_TO_3:
        return AA1_TO_3[aa], False
    if unknown_policy.lower() == "fail":
        raise ValueError(f"Unknown amino acid token: {aa!r}")
    if unknown_policy.lower() == "gly":
        return "GLY", True
    # default: ALA for X/UNK/masked residue, so OpenMM/PDBFixer can proceed.
    return "ALA", True


def parse_resseq_icode(s: str) -> Tuple[str, str]:
    s = safe_str(s)
    m = re.match(r"^(-?\d+)([A-Za-z]?)$", s)
    if m:
        return m.group(1), m.group(2)
    # fallback: first integer + optional letter
    m = re.search(r"(-?\d+)([A-Za-z]?)", s)
    if m:
        return m.group(1), m.group(2)
    return s, ""


def parse_designed_positions(x) -> List[Tuple[str, str, str]]:
    """Parse designed_positions into [(chain, resseq, icode), ...].

    Supports formats like:
      - JSON/Python list: ['H:26','H:27A']
      - comma/semicolon/space separated: H:26,H:27,L:91
      - dict items: {'chain':'H','resseq':26,'icode':''}
    """
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return []
    obj = x
    if isinstance(x, str):
        s = x.strip()
        if not s or s.lower() in {"nan", "none", "[]"}:
            return []
        try:
            obj = json.loads(s)
        except Exception:
            try:
                obj = ast.literal_eval(s)
            except Exception:
                # Normalize delimiters. Keep tokens like H:26 or H_26.
                obj = re.split(r"[,;\s]+", s)
    if isinstance(obj, dict):
        obj = [obj]
    if not isinstance(obj, (list, tuple)):
        obj = [obj]

    out = []
    for item in obj:
        if isinstance(item, dict):
            chain = safe_str(item.get("chain", item.get("chain_id", item.get("chain_id_pdb", ""))))
            resseq = safe_str(item.get("resseq", item.get("residue_number", item.get("resnum", item.get("residue_id", "")))))
            icode = safe_str(item.get("icode", item.get("insertion_code", "")))
            if chain and resseq:
                rr, ii = parse_resseq_icode(resseq)
                out.append((chain, rr, icode or ii))
            continue
        tok = safe_str(item)
        if not tok:
            continue
        tok = tok.strip("[](){}'\"")
        # Examples: H:26, H:26A, H_26, H/26, H-26, chain=H:res=26
        m = re.match(r"^([A-Za-z0-9])[:_/\-](-?\d+[A-Za-z]?)$", tok)
        if not m:
            # Try longer chain before separator.
            m = re.match(r"^([A-Za-z0-9]+)[:_/\-](-?\d+[A-Za-z]?)$", tok)
        if m:
            chain = m.group(1)
            resseq, icode = parse_resseq_icode(m.group(2))
            out.append((chain, resseq, icode))
            continue
        # Try compact H26/H26A
        m = re.match(r"^([A-Za-z])(-?\d+[A-Za-z]?)$", tok)
        if m:
            chain = m.group(1)
            resseq, icode = parse_resseq_icode(m.group(2))
            out.append((chain, resseq, icode))
    return out


def tensor_to_list(v):
    if torch.is_tensor(v):
        return v.detach().cpu().tolist()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def get_sample_value(sample: dict, names: List[str]):
    for n in names:
        if n in sample:
            return tensor_to_list(sample[n])
    meta = sample.get("meta", {}) if isinstance(sample.get("meta", {}), dict) else {}
    for n in names:
        if n in meta:
            return tensor_to_list(meta[n])
    return None


def decode_chain_values(vals) -> List[str]:
    if vals is None:
        return []
    out = []
    for v in vals:
        if isinstance(v, bytes):
            out.append(v.decode())
        elif isinstance(v, (int, np.integer)):
            # Often chain_role_ids are 0/1/2, but raw chain IDs should be strings.
            out.append(str(int(v)))
        else:
            out.append(safe_str(v))
    return out


def infer_positions_from_sample(sample: dict, design_mask: torch.Tensor) -> List[Tuple[str, str, str]]:
    """Try to infer PDB residue keys from PT sample fields."""
    chain_vals = get_sample_value(sample, [
        "node_chain_id_str", "pdb_chain_ids", "chain_ids", "chain_id", "node_chain_ids", "res_chain_ids", "chain_letters",
    ])
    res_vals = get_sample_value(sample, [
        "node_resseq_str", "pdb_resseq", "resseq", "residue_numbers", "node_residue_numbers", "residue_number", "residue_ids", "node_resseq",
    ])
    icode_vals = get_sample_value(sample, [
        "node_icode_str", "pdb_icodes", "icodes", "insertion_codes", "node_insertion_codes",
    ])
    if chain_vals is None or res_vals is None:
        return []
    chains = decode_chain_values(chain_vals)
    resseqs = [safe_str(x) for x in res_vals]
    icodes = [safe_str(x) for x in icode_vals] if icode_vals is not None else [""] * len(resseqs)
    idx = design_mask.nonzero(as_tuple=False).view(-1).tolist()
    if len(chains) < max(idx) + 1 or len(resseqs) < max(idx) + 1:
        return []
    out = []
    for i in idx:
        rr, ii = parse_resseq_icode(resseqs[i])
        out.append((chains[i], rr, icodes[i] if i < len(icodes) and icodes[i] else ii))
    return out


def pdb_residue_order(pdb_path: Path) -> List[Tuple[str, str, str]]:
    seen = set()
    order = []
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            chain = line[21].strip()
            resseq = line[22:26].strip()
            icode = line[26].strip()
            resn = line[17:20].strip()
            if line.startswith("ATOM") and resn not in {"HOH", "WAT"}:
                key = (chain, resseq, icode)
                if key not in seen:
                    seen.add(key)
                    order.append(key)
    return order

def pdb_ca_order_and_coords(pdb_path: Path) -> Tuple[List[Tuple[str, str, str]], np.ndarray]:
    """Return PDB residue keys and CA coordinates in the order CA atoms appear.

    This is used to build a robust PT-node -> template-PDB residue mapping by
    coordinate nearest-neighbour matching. It avoids relying on PT chain/resSeq
    fields when they use internal numbering or chain-role IDs.
    """
    keys = []
    coords = []
    seen = set()
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            atom = line[12:16].strip()
            if atom != "CA":
                continue
            resn = line[17:20].strip()
            if resn in {"HOH", "WAT"}:
                continue
            key = (line[21].strip(), line[22:26].strip(), line[26].strip())
            if key in seen:
                continue
            try:
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float64)
            except Exception:
                continue
            seen.add(key)
            keys.append(key)
            coords.append(xyz)
    if coords:
        return keys, np.vstack(coords)
    return keys, np.zeros((0, 3), dtype=np.float64)


def get_sample_ca_coords(sample: dict) -> Optional[np.ndarray]:
    """Get per-node CA-like coordinates from the PT sample.

    Preference order: true/full backbone coordinates > stored backbone > input backbone > node positions.
    The coordinate frame should match the template PDB because the PT was built from that template.
    """
    for k in ["bb_coords_true", "bb_coords", "bb_coords_input", "backbone_coords", "atom_coords"]:
        v = sample.get(k, None)
        if torch.is_tensor(v) and v.ndim >= 3 and v.shape[-2] >= 2 and v.shape[-1] == 3:
            return v[:, 1, :].detach().cpu().float().numpy().astype(np.float64)
    for k in ["node_pos_true", "node_pos", "node_pos_input", "pos"]:
        v = sample.get(k, None)
        if torch.is_tensor(v) and v.ndim == 2 and v.shape[-1] == 3:
            return v.detach().cpu().float().numpy().astype(np.float64)
    return None


def map_design_nodes_by_ca_coordinate(sample: dict, template_pdb: Path, design_mask: torch.Tensor, pred_seq: str, max_dist: float = 2.0):
    """Validate native coordinate sources against the same protein template, without fitting or rescaling."""
    idx = design_mask.bool().nonzero(as_tuple=False).view(-1).tolist()
    n = int(design_mask.numel())
    info = {"template": str(template_pdb), "ca_mapping_max_dist": None, "ca_mapping_mean_dist": None,
            "ca_mapping_unmatched": len(idx), "ca_mapping_duplicate_hits": 0, "coordinate_sources": {}}
    def fail(reason):
        info["reason"] = reason
        return None, info
    if not idx or len(pred_seq) != len(idx):
        return fail("design mask and candidate sequence length disagree")
    chains = [safe_str(v) for v in sample.get("node_chain_id_str", [])]
    native = [safe_str(v).upper() for v in sample.get("node_aa_str", [])]
    if len(chains) != n or len(native) != n:
        return fail("missing per-node chain or native amino-acid metadata")
    if any(native[i] not in AA1_TO_3 for i in idx):
        return fail("nonstandard or missing native amino acid at a design node")
    # First model only if there is exactly one MODEL record; reject multi-model ambiguity.
    records = {}
    model_count = 0
    aa3_to_1 = {v:k for k,v in AA1_TO_3.items()}
    aa3_to_1.update({"MSE":"M", "SEC":"U", "SEP":"S", "TPO":"T", "PTR":"Y"})
    with open(template_pdb, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("MODEL "):
                model_count += 1
            if not line.startswith(("ATOM  ", "HETATM")) or len(line) < 54 or line[12:16].strip() != "CA":
                continue
            aa3 = line[17:20].strip().upper()
            if aa3 not in aa3_to_1 or line[16].strip() not in ("", "A"):
                continue
            key = (line[21].strip(), line[22:26].strip(), line[26].strip())
            if key[0] not in chains:
                continue
            try:
                xyz = np.array([float(line[j:j+8]) for j in (30,38,46)], dtype=np.float64)
            except ValueError:
                continue
            if not np.isfinite(xyz).all():
                continue
            if key in records:
                old = records[key]
                if old[2] == line[16].strip() and (old[0] != aa3_to_1[aa3] or not np.allclose(old[1], xyz, atol=0.001, rtol=0)):
                    return fail("conflicting CA records for residue "+repr(key))
                if old[2] == "" or line[16].strip() == "A":
                    continue
            records[key] = (aa3_to_1[aa3], xyz, line[16].strip())
    info["template_CA_count"] = len(records)
    if model_count > 1:
        return fail("multi-model PDB requires explicit single-model template")
    if not records:
        return fail("no recognized protein CA records; verify template content/format (not mmCIF)")
    by_chain = {}
    for k in records:
        by_chain.setdefault(k[0], []).append(k)
    if any(c not in by_chain for c in set(chains)):
        return fail("graph chains missing from template: "+repr(sorted(set(chains)-set(by_chain))))
    chain_data = {c:(keys,np.vstack([records[k][1] for k in keys])) for c,keys in by_chain.items()}
    # Use native graph coordinates, not masked/noisy inference tensors.
    candidates = [("node_pos",False), ("node_pos_true",False), ("bb_coords_true",True), ("bb_coords",True), ("backbone_coords",True)]
    accepted = []
    for name,is_bb in candidates:
        v=sample.get(name)
        if v is None:
            continue
        if not torch.is_tensor(v) or (is_bb and (v.ndim != 3 or v.shape[0]!=n or v.shape[1]<2 or v.shape[2]!=3)) or (not is_bb and tuple(v.shape)!=(n,3)):
            info["coordinate_sources"][name] = {"status":"invalid_shape", "shape":str(getattr(v,"shape",None))}
            continue
        coords=(v[:,1,:] if is_bb else v).detach().cpu().double().numpy()
        valid=np.isfinite(coords).all(axis=1)
        if is_bb:
            # A false CA label is not evidence of an observed native coordinate.
            for mk in ("bb_atom_mask_true","bb_atom_mask","bb_mask") if name=="bb_coords_true" else ("bb_atom_mask","bb_mask"):
                mask=sample.get(mk)
                if torch.is_tensor(mask) and mask.ndim==2 and mask.shape[0]==n and mask.shape[1]>=2:
                    valid &= mask[:,1].detach().cpu().bool().numpy()
                    break
        mapped=[]; dists=[]; used=set(); errors=[]; duplicates=0
        for i in range(n):
            if not valid[i]:
                errors.append((i,"nonfinite or unobserved native CA")); continue
            keys, xyz = chain_data[chains[i]]
            dist=np.linalg.norm(xyz-coords[i],axis=1)
            j=int(np.argmin(dist)); d=float(dist[j]); k=keys[j];dists.append(d)
            if d>float(max_dist):
                errors.append((i,f"nearest same-chain CA distance {d:.3f} A"));continue
            if len(dist)>1 and np.partition(dist,1)[1]-d < 0.001:
                errors.append((i,"ambiguous nearest CA"));continue
            if k in used:
                duplicates+=1;errors.append((i,"duplicate residue assignment"));continue
            if native[i] != records[k][0] and not (i not in idx and native[i]=="X"):
                errors.append((i,f"native residue mismatch: graph={native[i]} PDB={records[k][0]} key={k}"));continue
            used.add(k); mapped.append(k)
        stats={"status":"PASS" if not errors and len(mapped)==n else "FAIL", "matched_nodes":len(mapped), "expected_nodes":n,
               "max_nearest_distance_A":max(dists) if dists else None,"mean_nearest_distance_A":float(np.mean(dists)) if dists else None,
               "duplicate_hits":duplicates,"errors_preview":errors[:10]}
        info["coordinate_sources"][name]=stats
        if stats["status"]=="PASS":
            accepted.append((name,mapped,coords))
    if not accepted:
        return fail("no native coordinate source maps all graph nodes uniquely with matching chain and amino acid; inspect coordinate_sources")
    if any(m!=accepted[0][1] for _,m,_ in accepted[1:]):
        return fail("valid native coordinate sources disagree on residue identity")
    name,mapped,coords=accepted[0]
    # Independently compare stored residue numbering when present; graph numbering can differ from the template.
    rs=sample.get("node_resseq"); ic=sample.get("node_icode")
    if rs is not None and ic is not None and len(rs)==n and len(ic)==n:
        def decode(v):
            v=v.item() if torch.is_tensor(v) else v
            if isinstance(v,(int,np.integer)):
                return "" if v==0 else chr(v) if 32<=v<=126 else str(v)
            return safe_str(v)
        explicit=[(chains[i],str(int(rs[i])),decode(ic[i])) for i in range(n)]
        info["explicit_residue_key_agreement"] = sum(a==b for a,b in zip(explicit,mapped))
        if len(set(explicit))==n and all(k in records and (native[i]==records[k][0] or native[i]=="X") for i,k in enumerate(explicit)) and explicit!=mapped:
            return fail("complete native residue-key mapping disagrees with coordinate mapping")
    ds=[float(np.linalg.norm(coords[i]-records[mapped[i]][1])) for i in idx]
    info.update({"coordinate_source":name,"matched_graph_nodes":n,"ca_mapping_max_dist":max(ds),"ca_mapping_mean_dist":float(np.mean(ds)),"ca_mapping_unmatched":0})
    return [mapped[i] for i in idx],info



def pdb_residue_set(pdb_path: Path) -> set:
    """Return residue keys in a template PDB: (chain, resseq, icode)."""
    return set(pdb_residue_order(pdb_path))


PROTEIN_RESNAMES_QC = {
    "ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
    "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL",
    "MSE","SEC","SEP","TPO","PTR","CSO","CSD","CME","KCX","MLY","M3L","HYP",
}


def resolve_role_chains_from_pt(sample: dict) -> Tuple[str, str, List[str]]:
    """Resolve H/L/antigen chains from the rebuilt normalized PT itself."""
    chain_ids = sample.get("node_chain_id_str")
    roles = sample.get("chain_role_ids")
    if chain_ids is None or roles is None:
        raise KeyError("PT lacks node_chain_id_str/chain_role_ids for complex QC")

    if torch.is_tensor(roles):
        role_values = roles.detach().cpu().view(-1).tolist()
    else:
        role_values = list(roles)
    chain_values = [safe_str(x) for x in list(chain_ids)]
    if len(chain_values) != len(role_values):
        raise ValueError("node_chain_id_str and chain_role_ids lengths differ")

    def uniq(role_id: int) -> List[str]:
        out = []
        seen = set()
        for ch, role in zip(chain_values, role_values):
            if int(role) == role_id and ch and ch not in seen:
                seen.add(ch)
                out.append(ch)
        return out

    heavy = uniq(0)
    light = uniq(1)
    antigen = uniq(2)

    if len(heavy) != 1 or len(light) != 1 or not antigen:
        raise RuntimeError(
            f"Invalid PT chain roles: heavy={heavy}, light={light}, antigen={antigen}"
        )
    return heavy[0], light[0], antigen


def _pdb_atom_element_qc(line: str) -> str:
    e = line[76:78].strip().upper() if len(line) >= 78 else ""
    if e:
        return e
    atom = re.sub(r"^[0-9]+", "", line[12:16].strip().upper())
    return atom[:1]


def _protein_heavy_atoms_qc(
    pdb_path: Path, chain_ids: List[str]
) -> Tuple[Dict[str, np.ndarray], Dict[str, set]]:
    wanted = set(chain_ids)
    coords = {c: [] for c in wanted}
    residues = {c: set() for c in wanted}
    with open(pdb_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith(("ATOM  ", "HETATM")) or len(line) < 54:
                continue
            ch = line[21].strip()
            if ch not in wanted:
                continue
            resn = line[17:20].strip().upper()
            if resn not in PROTEIN_RESNAMES_QC:
                continue
            if line[16].strip() not in {"", "A"}:
                continue
            if _pdb_atom_element_qc(line) == "H":
                continue
            try:
                xyz = [
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                ]
            except Exception:
                continue
            coords[ch].append(xyz)
            residues[ch].add(
                (line[22:26].strip(), line[26].strip(), resn)
            )
    arr = {
        c: (
            np.asarray(v, dtype=np.float64).reshape((-1, 3))
            if v else np.zeros((0, 3), dtype=np.float64)
        )
        for c, v in coords.items()
    }
    return arr, residues


def complex_interface_qc(
    pdb_path: Path,
    heavy_chain: str,
    light_chain: str,
    antigen_chains: List[str],
    cutoff: float = 5.0,
) -> dict:
    """Audit protein-chain retention and H/L-to-all-antigen interface."""
    all_chains = [heavy_chain, light_chain, *antigen_chains]
    coords, residues = _protein_heavy_atoms_qc(pdb_path, all_chains)
    ab = np.concatenate(
        [coords[heavy_chain], coords[light_chain]], axis=0
    )
    ag_parts = [coords[c] for c in antigen_chains if len(coords[c])]
    ag = (
        np.concatenate(ag_parts, axis=0)
        if ag_parts else np.zeros((0, 3), dtype=np.float64)
    )

    min_dist = np.nan
    pairs = 0
    if len(ab) and len(ag):
        min_d2 = float("inf")
        cutoff2 = float(cutoff) ** 2
        for i in range(0, len(ab), 1024):
            x = ab[i:i + 1024]
            d2 = np.sum((x[:, None, :] - ag[None, :, :]) ** 2, axis=-1)
            if d2.size:
                min_d2 = min(min_d2, float(np.min(d2)))
                pairs += int(np.sum(d2 <= cutoff2))
        min_dist = float(np.sqrt(min_d2))

    per_antigen = {
        c: int(len(residues[c])) for c in antigen_chains
    }
    return {
        "H_residues": int(len(residues[heavy_chain])),
        "L_residues": int(len(residues[light_chain])),
        "antigen_residues_total": int(sum(per_antigen.values())),
        "antigen_residues_by_chain": per_antigen,
        "interface_min_dist_A": min_dist,
        "interface_atom_pairs": int(pairs),
    }


def add_complex_qc(result: dict, prefix: str, qc: dict) -> None:
    result[f"{prefix}_H_residues"] = qc["H_residues"]
    result[f"{prefix}_L_residues"] = qc["L_residues"]
    result[f"{prefix}_antigen_residues_total"] = qc["antigen_residues_total"]
    result[f"{prefix}_antigen_residues_by_chain"] = json.dumps(
        qc["antigen_residues_by_chain"], sort_keys=True
    )
    result[f"{prefix}_interface_min_dist_A"] = qc["interface_min_dist_A"]
    result[f"{prefix}_interface_atom_pairs"] = qc["interface_atom_pairs"]


def require_complex_retained(
    qc: dict,
    heavy_chain: str,
    light_chain: str,
    antigen_chains: List[str],
    stage: str,
) -> None:
    if qc["H_residues"] <= 0:
        raise RuntimeError(f"{stage}: heavy chain {heavy_chain!r} is missing")
    if qc["L_residues"] <= 0:
        raise RuntimeError(f"{stage}: light chain {light_chain!r} is missing")
    missing_ag = [
        c for c in antigen_chains
        if int(qc["antigen_residues_by_chain"].get(c, 0)) <= 0
    ]
    if missing_ag:
        raise RuntimeError(
            f"{stage}: antigen chain(s) missing: {missing_ag}; "
            f"counts={qc['antigen_residues_by_chain']}"
        )


def count_positions_present(positions: List[Tuple[str, str, str]], residue_set: set) -> int:
    """Count how many proposed residue positions exist in template PDB.

    Exact match is preferred; if proposed icode is empty, match either empty icode
    or any insertion code with same chain/resSeq.
    """
    n = 0
    for chain, resseq, icode in positions:
        key = (safe_str(chain), safe_str(resseq), safe_str(icode))
        if key in residue_set:
            n += 1
            continue
        if not key[2]:
            # allow icode-insensitive check only when caller did not specify icode
            if any((c == key[0] and r == key[1]) for (c, r, ic) in residue_set):
                n += 1
    return n


def choose_design_mask(sample: dict, pred_seq: str) -> Tuple[torch.Tensor, str]:
    if "node_mask_design" in sample:
        base = sample["node_mask_design"].bool()
    elif "design_mask" in sample:
        base = sample["design_mask"].bool()
    else:
        raise KeyError("No node_mask_design/design_mask in PT sample")
    cdr = sample["cdr_mask"].bool() if "cdr_mask" in sample else torch.zeros_like(base).bool()
    union = base | cdr
    n = len(pred_seq)
    if int(base.sum().item()) == n:
        return base, "node_mask_design"
    if int(union.sum().item()) == n:
        return union, "node_mask_design_or_cdr_mask"
    raise ValueError(
        f"Pred seq length mismatch: len(pred_seq)={n} vs "
        f"node_mask_design={int(base.sum().item())} vs union={int(union.sum().item())}"
    )


def load_dataset_map(dataset_root: str, split: str) -> Dict[str, str]:
    pt_dir = Path(dataset_root) / split
    out = {}
    for f in sorted(pt_dir.glob("*.pt")):
        try:
            x = torch.load(f, map_location="cpu")
            sid = safe_str(x.get("sample_id", f.stem))
            meta = x.get("meta", {}) if isinstance(x.get("meta", {}), dict) else {}
            pdb_id = safe_str(meta.get("pdb_id", sid))
            out[sid] = str(f)
            out[pdb_id] = str(f)
            out[f.stem] = str(f)
        except Exception:
            out[f.stem] = str(f)
    return out


def build_pdb_index(search_roots: List[str]) -> Dict[str, str]:
    idx = {}
    for root in search_roots:
        if not root:
            continue
        rp = Path(root)
        if not rp.exists():
            continue
        for ext in ("*.pdb", "*.PDB", "*.ent", "*.ENT"):
            for f in rp.rglob(ext):
                stem = f.stem.lower()
                keys = {stem}
                # pdb1abc.ent -> 1abc
                if stem.startswith("pdb") and len(stem) >= 7:
                    keys.add(stem[3:7])
                # 1abc_anything.pdb -> 1abc
                if len(stem) >= 4:
                    keys.add(stem[:4])
                for k in keys:
                    idx.setdefault(k.lower(), str(f))
    return idx


def infer_template_pdb_path(pdb_id: str, sample_id: str, raw_pdb_root: Optional[str], pdb_index: Dict[str, str], template_map: Dict[str, str]) -> str:
    for k in [sample_id, pdb_id, pdb_id.lower(), pdb_id.upper()]:
        if k in template_map and Path(template_map[k]).exists():
            return template_map[k]
    keys = [pdb_id.lower(), sample_id.lower()]
    for k in keys:
        if k in pdb_index and Path(pdb_index[k]).exists():
            return pdb_index[k]
    # Fast common patterns.
    candidates = []
    if raw_pdb_root:
        r = Path(raw_pdb_root)
        for pid in [pdb_id, pdb_id.lower(), pdb_id.upper(), sample_id, sample_id.lower(), sample_id.upper()]:
            candidates.extend([
                r / pid / f"{pid}.pdb",
                r / pid.lower() / f"{pid.lower()}.pdb",
                r / f"{pid}.pdb",
                r / f"{pid.upper()}.pdb",
                r / f"pdb{pid.lower()}.ent",
            ])
    for c in candidates:
        if c.exists():
            return str(c)
    raise FileNotFoundError(f"Cannot infer template pdb path for pdb_id={pdb_id}; sample_id={sample_id}")


def load_template_map(path: Optional[str]) -> Dict[str, str]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    df = pd.read_csv(p, dtype=str)
    out = {}
    path_col = None
    for c in ["pdb_path", "template_pdb", "path", "file"]:
        if c in df.columns:
            path_col = c
            break
    if path_col is None:
        return {}
    for _, r in df.iterrows():
        val = safe_str(r[path_col])
        if not val:
            continue
        for c in ["sample_id", "pdb_id", "id"]:
            if c in df.columns and safe_str(r[c]):
                out[safe_str(r[c])] = val
    return out


def load_predictions_subset(backbone_pred_pt: str, needed_keys: Iterable[str], subset_path: Path) -> str:
    """Save only needed candidate backbones to reduce per-worker memory."""
    needed = {safe_str(k) for k in needed_keys if safe_str(k)}
    if subset_path.exists():
        try:
            existing = torch.load(subset_path, map_location="cpu")
            if needed.issubset(set(existing.keys())):
                return str(subset_path)
        except Exception:
            pass
    all_pred = torch.load(backbone_pred_pt, map_location="cpu")
    sub = {}
    missing = []
    for k in needed:
        if k in all_pred:
            sub[k] = all_pred[k]
        else:
            missing.append(k)
    torch.save(sub, subset_path)
    print(f"[INFO] Saved backbone subset: {subset_path} keys={len(sub)} missing={len(missing)}")
    if missing:
        print("[WARN] missing backbone keys preview:", missing[:20])
    return str(subset_path)


def init_worker(args_dict, pred_pt: str, dataset_map: Dict[str, str], pdb_index: Dict[str, str], template_map: Dict[str, str]):
    global _G_PRED, _G_DS_MAP, _G_PDB_INDEX, _G_ARGS, _G_TEMPLATE_MAP
    _G_ARGS = dict(args_dict)

    # Must be configured before OpenMM/PDBFixer are imported inside worker calls.
    worker_temp_dir = configure_process_temp_environment(
        _G_ARGS.get("openmm_temp_root", ""),
        output_dir=_G_ARGS.get("output_dir", ""),
    )
    _G_ARGS["_worker_openmm_temp_dir"] = worker_temp_dir

    _G_PRED = torch.load(pred_pt, map_location="cpu")
    _G_DS_MAP = dataset_map
    _G_PDB_INDEX = pdb_index
    _G_TEMPLATE_MAP = template_map
    # Keep OpenMM CPU thread count per worker low.
    os.environ["OPENMM_CPU_THREADS"] = str(_G_ARGS.get("cpu_threads_per_worker", 1))
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


def get_bb_pred(pred_item: dict) -> torch.Tensor:
    for k in ["bb_coords_pred", "bb_coords", "pred_bb_coords"]:
        if k in pred_item:
            return pred_item[k].detach().cpu().float()
    raise KeyError(f"No bb_coords_pred in pred item; keys={list(pred_item.keys())}")


def write_candidate_raw_pdb(
    template_pdb: Path,
    out_pdb: Path,
    design_positions: List[Tuple[str, str, str]],
    pred_seq: str,
    bb_selected: torch.Tensor,
    unknown_aa_policy: str = "ALA",
) -> Dict[str, int]:
    """Write raw candidate PDB by replacing design residue names and N/CA/C/O coordinates.

    Side-chain atoms in design residues are removed.
    """
    if len(design_positions) != len(pred_seq):
        raise ValueError(f"design_positions length {len(design_positions)} != pred_seq length {len(pred_seq)}")
    if bb_selected.shape[0] != len(pred_seq) or bb_selected.shape[1] < 4:
        raise ValueError(f"bb_selected shape {tuple(bb_selected.shape)} incompatible with pred_seq length {len(pred_seq)}")

    pos_to_i = {tuple(x): i for i, x in enumerate(design_positions)}
    # Also allow icode-insensitive matching if no icode.
    pos_to_i_noicode = {(c, r, ""): i for (c, r, ic), i in pos_to_i.items() if not ic}
    n_replaced = 0
    n_removed_sidechain = 0
    n_mutated_atom_lines = 0
    n_unknown_aa = 0
    seen_design_res = set()
    missing_positions = set(pos_to_i.keys())

    ensure_dir(out_pdb.parent)
    with open(template_pdb) as fin, open(out_pdb, "w") as fout:
        for line in fin:
            if not line.startswith(("ATOM", "HETATM")):
                fout.write(line)
                continue
            chain = line[21].strip()
            resseq = line[22:26].strip()
            icode = line[26].strip()
            atom = line[12:16].strip()
            key = (chain, resseq, icode)
            idx = pos_to_i.get(key, None)
            if idx is None and not icode:
                idx = pos_to_i_noicode.get((chain, resseq, ""), None)
            if idx is None:
                fout.write(line)
                continue

            seen_design_res.add(key)
            missing_positions.discard(key)
            # Mutate residue name.
            res3, is_unknown = aa_to_resname(pred_seq[idx], unknown_aa_policy)
            if is_unknown:
                n_unknown_aa += 1
            if atom not in BB_ATOMS:
                # Remove old sidechain; PDBFixer/OpenMM will rebuild missing atoms.
                n_removed_sidechain += 1
                continue
            xyz = bb_selected[idx, BB_ATOM_TO_INDEX[atom]].numpy().astype(float)
            newline = (
                line[:17] + f"{res3:>3s}" + line[20:30] +
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}" + line[54:]
            )
            fout.write(newline)
            n_replaced += 1
            n_mutated_atom_lines += 1

    return {
        "n_replaced_backbone_atoms": int(n_replaced),
        "n_removed_sidechain_atoms": int(n_removed_sidechain),
        "n_mutated_atom_lines": int(n_mutated_atom_lines),
        "n_unknown_aa": int(n_unknown_aa),
        "n_design_residues_seen_in_pdb": int(len(seen_design_res)),
        "n_design_residues_expected": int(len(design_positions)),
        "n_design_residues_missing_in_pdb": int(max(0, len(design_positions) - len(seen_design_res))),
    }


STANDARD_AA3 = set(AA1_TO_3.values())
COMMON_PROTEIN_MODS = {
    "MSE", "SEC", "PYL", "SEP", "TPO", "PTR",
    "CSO", "CSD", "CME", "KCX", "MLY", "M3L", "HYP",
}


def _residue_is_protein_like(resname: str, atom_names: set) -> bool:
    """Classify a selected-chain residue as protein/polymer for OpenMM prep.

    The important fallback is backbone topology (CA plus N/C), so a protein
    antigen encoded as HETATM or with a modified residue name is not discarded.
    """
    rn = str(resname).strip().upper()
    if rn in STANDARD_AA3 or rn in COMMON_PROTEIN_MODS:
        return True
    return ("CA" in atom_names) and ("N" in atom_names or "C" in atom_names)


def write_selected_protein_complex_pdb(
    input_pdb: Path,
    output_pdb: Path,
    selected_chains: List[str],
) -> dict:
    """Write only selected antibody/antigen protein residues for PDBFixer.

    Why this exists:
      PDBFixer.removeHeterogens() is global. In some deposited complexes a
      perfectly valid protein antigen is represented with HETATM/non-standard
      residue records. Calling removeHeterogens() can therefore delete the
      entire antigen chain.

    This function first identifies protein-like residues on the already selected
    H/L/antigen chains, keeps their coordinates, converts their coordinate
    records to ATOM, and drops waters/ions/glycans/other non-protein heterogens.
    PDBFixer can then rebuild sidechains/hydrogens without a global
    removeHeterogens() call.
    """
    ensure_dir(output_pdb.parent)
    wanted = set(str(c) for c in selected_chains)

    # First pass: collect residue atom names and original order.
    residue_atoms: Dict[Tuple[str, str, str, str], set] = {}
    residue_order: List[Tuple[str, str, str, str]] = []
    with open(input_pdb, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith(("ATOM  ", "HETATM")) or len(line) < 27:
                continue
            chain = line[21].strip()
            if chain not in wanted:
                continue
            resname = line[17:20].strip().upper()
            resseq = line[22:26].strip()
            icode = line[26].strip()
            key = (chain, resseq, icode, resname)
            if key not in residue_atoms:
                residue_atoms[key] = set()
                residue_order.append(key)
            residue_atoms[key].add(line[12:16].strip().upper())

    protein_keys = {
        key for key, atoms in residue_atoms.items()
        if _residue_is_protein_like(key[3], atoms)
    }

    counts_by_chain = {c: 0 for c in selected_chains}
    dropped_by_chain = {c: 0 for c in selected_chains}
    seen_protein_residues = set()

    tmp = output_pdb.with_suffix(output_pdb.suffix + ".tmp")
    with open(input_pdb, encoding="utf-8", errors="replace") as fin, \
         open(tmp, "w", encoding="utf-8") as fout:
        for line in fin:
            if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 27:
                chain = line[21].strip()
                if chain not in wanted:
                    continue
                resname = line[17:20].strip().upper()
                key = (
                    chain,
                    line[22:26].strip(),
                    line[26].strip(),
                    resname,
                )
                if key not in protein_keys:
                    dropped_by_chain[chain] = dropped_by_chain.get(chain, 0) + 1
                    continue

                # Force selected protein/polymer coordinates to ATOM records.
                # This avoids protein antigens being treated as removable
                # heterogens solely because the source PDB used HETATM records.
                if line.startswith("HETATM"):
                    line = "ATOM  " + line[6:]
                fout.write(line)
                seen_protein_residues.add(key)
                continue

            # Keep TER only for selected chains; topology will otherwise be
            # rebuilt by PDBFixer/OpenMM.
            if line.startswith("TER") and len(line) >= 22:
                if line[21].strip() in wanted:
                    fout.write(line)
                continue

        fout.write("END\n")

    os.replace(tmp, output_pdb)

    for chain, _resseq, _icode, _resname in seen_protein_residues:
        counts_by_chain[chain] = counts_by_chain.get(chain, 0) + 1

    missing_selected = [c for c in selected_chains if counts_by_chain.get(c, 0) <= 0]
    if missing_selected:
        raise RuntimeError(
            "selected-protein filter lost chain(s): "
            f"{missing_selected}; residue_counts={counts_by_chain}"
        )

    return {
        "protein_only_pdb": str(output_pdb),
        "protein_only_residue_counts": json.dumps(counts_by_chain, sort_keys=True),
        "protein_only_dropped_coordinate_lines": json.dumps(dropped_by_chain, sort_keys=True),
    }


def fix_pdb_with_pdbfixer(
    input_pdb: Path,
    output_pdb: Path,
    ph: float = 7.0,
    protein_chains: Optional[List[str]] = None,
) -> dict:
    """Prepare selected protein complex with PDBFixer without deleting antigen.

    IMPORTANT: do not call fixer.removeHeterogens() here. Non-protein
    heterogens have already been removed explicitly by
    write_selected_protein_complex_pdb(), while selected protein antigen
    residues are retained even when the source used HETATM records.
    """
    ensure_dir(output_pdb.parent)
    from pdbfixer import PDBFixer
    from openmm.app import PDBFile

    selected = list(protein_chains or [])
    if not selected:
        raise ValueError("protein_chains must contain H/L/antigen chain IDs")

    protein_only_pdb = output_pdb.with_name(
        output_pdb.stem + "_selected_protein_input.pdb"
    )
    prep_info = write_selected_protein_complex_pdb(
        input_pdb=input_pdb,
        output_pdb=protein_only_pdb,
        selected_chains=selected,
    )

    fixer = PDBFixer(filename=str(protein_only_pdb))
    fixer.findMissingResidues()
    # Do not create unobserved terminal/internal loops.
    fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()

    # NO removeHeterogens(): selected-protein filtering above already removed
    # non-protein heterogens. A global removeHeterogens() was the failure point
    # for CEA/DR5 antigen chains in the previous v8 path.

    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(ph)

    with open(output_pdb, "w") as f:
        PDBFile.writeFile(
            fixer.topology,
            fixer.positions,
            f,
            keepIds=True,
        )

    return prep_info


def openmm_minimize(
    input_pdb: Path,
    output_pdb: Path,
    platform_name: str,
    max_iterations: int,
    cpu_threads: int = 1,
    openmm_temp_dir: str = "",
    cuda_precision: str = "mixed",
    cuda_device_index: str = "",
) -> float:
    ensure_dir(output_pdb.parent)

    # Re-assert temp variables in case this function is called from a subprocess
    # that was not initialized through init_worker.
    if openmm_temp_dir:
        for k in ["TMPDIR", "TEMP", "TMP", "OPENMM_TEMP_DIR"]:
            os.environ[k] = str(openmm_temp_dir)
        os.environ.setdefault("OPENMM_CACHE_DIR", str(Path(openmm_temp_dir) / "openmm_cache"))
        os.environ.setdefault("CUDA_CACHE_PATH", str(Path(openmm_temp_dir) / "cuda_cache"))
        ensure_dir(Path(os.environ["OPENMM_CACHE_DIR"]))
        ensure_dir(Path(os.environ["CUDA_CACHE_PATH"]))

    from openmm import Platform, LangevinIntegrator, unit
    from openmm.app import PDBFile, ForceField, Simulation, NoCutoff

    os.environ["OPENMM_CPU_THREADS"] = str(cpu_threads)
    pdb = PDBFile(str(input_pdb))
    ff = ForceField("amber14-all.xml")
    system = ff.createSystem(pdb.topology, nonbondedMethod=NoCutoff, constraints=None)
    integrator = LangevinIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
    platform = Platform.getPlatformByName(platform_name)

    platform_upper = platform_name.upper()
    if platform_upper == "CUDA":
        prop_variants = cuda_property_variants(
            temp_dir=openmm_temp_dir,
            precision=cuda_precision,
            device_index=cuda_device_index,
        )
    elif platform_upper == "CPU":
        # Some CPU builds support a Threads property, some rely on OPENMM_CPU_THREADS.
        prop_variants = [{"Threads": str(cpu_threads)}, {}]
    else:
        prop_variants = [{}]

    sim = None
    creation_errors = []
    for properties in prop_variants:
        try:
            sim = Simulation(pdb.topology, system, integrator, platform, properties)
            break
        except Exception as e:
            creation_errors.append(f"properties={properties}: {repr(e)}")
            sim = None

    if sim is None:
        raise RuntimeError(
            "Failed to create OpenMM Simulation. Tried platform properties:\n"
            + "\n".join(creation_errors)
        )

    sim.context.setPositions(pdb.positions)
    sim.minimizeEnergy(maxIterations=int(max_iterations))
    state = sim.context.getState(getEnergy=True, getPositions=True)
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    with open(output_pdb, "w") as f:
        PDBFile.writeFile(sim.topology, state.getPositions(), f, keepIds=True)

    # Explicitly release CUDA/CPU contexts before the next candidate in this worker.
    try:
        del sim.context
    except Exception:
        pass
    try:
        del sim
    except Exception:
        pass

    return float(energy)


def build_positions_for_candidate(row: pd.Series, sample: dict, template_pdb: Path, design_mask: torch.Tensor, force_template_order: bool = False, force_ca_coordinate: bool = False, ca_mapping_max_dist: float = 2.0) -> Tuple[List[Tuple[str, str, str]], str, dict]:
    """Map design nodes to template-PDB residue keys.

    v6 fix: Do NOT accept PT/CSV residue fields merely because their length matches.
    They must also be present in the actual template PDB. In your data, PT fields may
    contain internal chain-role IDs or renumbered residue IDs that do not exist in the
    template PDB, which caused n_design_residues_seen_in_pdb=0.

    Priority:
      1) CSV designed_positions, only if positions exist in template PDB.
      2) Explicit PT chain/resSeq fields, only if positions exist in template PDB.
      3) PT residue-key string fields, only if positions exist in template PDB.
      4) Fallback: PT node index -> template PDB residue order index.
    """
    pred_seq = get_candidate_sequence(row)
    idx = design_mask.nonzero(as_tuple=False).view(-1).tolist()
    order = pdb_residue_order(template_pdb)
    rset = set(order)

    # 4) Fallback function: use template PDB residue order with design node indices.
    def fallback_template_order(reason: str):
        if order and idx and len(order) > max(idx):
            mapped = [order[i] for i in idx]
            if len(mapped) == len(pred_seq):
                return mapped, f"template_pdb_residue_order_by_node_index__{reason}"
        raise ValueError(
            "Cannot map design nodes to PDB residues by template order. "
            f"len(pred_seq)={len(pred_seq)}, pdb_residue_order={len(order)}, "
            f"max_design_node_index={max(idx) if idx else 'NA'}, n_design_idx={len(idx)}."
        )

    coord_info = {
        "ca_mapping_max_dist": np.nan,
        "ca_mapping_mean_dist": np.nan,
        "ca_mapping_unmatched": np.nan,
        "ca_mapping_duplicate_hits": np.nan,
    }

    # Coordinate mapping is the safest mode when PT chain/resSeq and PDB residue order are unreliable.
    if force_ca_coordinate:
        mapped, coord_info = map_design_nodes_by_ca_coordinate(sample, template_pdb, design_mask, pred_seq, max_dist=ca_mapping_max_dist)
        if mapped is not None:
            return mapped, "pt_ca_coordinate_nearest_template_ca__forced", coord_info
        raise ValueError(
            "Forced CA-coordinate mapping failed. "
            f"len(pred_seq)={len(pred_seq)}, n_design_idx={len(idx)}, info={coord_info}"
        )

    if force_template_order:
        mapped, source = fallback_template_order("forced")
        return mapped, source, coord_info

    # 1) CSV designed_positions if already real PDB residue mapping.
    if "designed_positions" in row.index:
        pos = parse_designed_positions(row.get("designed_positions"))
        if len(pos) == len(pred_seq):
            present = count_positions_present(pos, rset)
            if present == len(pos):
                return pos, "csv_designed_positions", coord_info

    # 2) Explicit PT fields if available and actually present in PDB.
    pos = infer_positions_from_sample(sample, design_mask)
    if len(pos) == len(pred_seq):
        present = count_positions_present(pos, rset)
        if present == len(pos):
            return pos, "pt_chain_resseq_fields", coord_info

    # 3) Ordered per-node residue key fields if available and actually present in PDB.
    vals = get_sample_value(sample, ["pdb_residue_keys", "residue_keys", "node_residue_keys"])
    if vals is not None:
        parsed = []
        for i in idx:
            toks = parse_designed_positions(str(vals[i]))
            if toks:
                parsed.append(toks[0])
        if len(parsed) == len(pred_seq):
            present = count_positions_present(parsed, rset)
            if present == len(parsed):
                return parsed, "pt_residue_key_strings", coord_info

    # 4) Coordinate fallback: match PT node CA coordinates to template PDB CA coordinates.
    mapped, coord_info = map_design_nodes_by_ca_coordinate(sample, template_pdb, design_mask, pred_seq, max_dist=ca_mapping_max_dist)
    if mapped is not None:
        return mapped, "pt_ca_coordinate_nearest_template_ca__validated_fallback", coord_info

    # 5) Last-resort fallback: use template PDB residue order by node index. This may be wrong if
    # graph node order differs from PDB residue order, so prefer coordinate mapping above.
    mapped, source = fallback_template_order("validated_fallback")
    return mapped, source, coord_info

def verify_designed_residue_names(path, positions, seq):
    """Check each mapped design residue after reconstruction without guessing IDs."""
    expected = {tuple(pos): AA1_TO_3[aa] for pos, aa in zip(positions, seq)}
    if len(expected) != len(seq):
        raise RuntimeError("Duplicate design positions")
    observed = {}
    with open(path) as f:
        for line in f:
            if line.startswith(("ATOM  ", "HETATM")):
                key = (line[21].strip(), line[22:26].strip(), line[26].strip())
                if key in expected:
                    observed.setdefault(key, set()).add(line[17:20].strip())
    bad = [key for key, name in expected.items() if observed.get(key) != {name}]
    if bad:
        raise RuntimeError(f"Designed residue identity mismatch in {path}: {bad[:10]}")


def process_one(row_dict: dict) -> dict:
    global _G_PRED, _G_DS_MAP, _G_PDB_INDEX, _G_ARGS, _G_TEMPLATE_MAP
    args = _G_ARGS
    row = pd.Series(row_dict)
    sample_id = safe_str(row.get("sample_id"))
    pdb_id = safe_str(row.get("pdb_id", sample_id)) or sample_id
    design_id = safe_str(row.get("design_id", "")) or f"{sample_id}__cand{safe_str(row.get('candidate_id','0'))}"
    backbone_key = safe_str(row.get("backbone_key", "")) or design_id
    pred_seq = get_candidate_sequence(row)

    out_root = Path(args["output_dir"])
    raw_dir = out_root / "raw_pdb"
    stage1_dir = out_root / "stage1_openmm"
    stage2_dir = out_root / "stage2_openmm"
    for d in [raw_dir, stage1_dir, stage2_dir]:
        ensure_dir(d)

    raw_pdb = raw_dir / f"{design_id}_refined_raw.pdb"
    fixed_pdb = stage1_dir / f"{design_id}_fixed_input.pdb"
    stage1_pdb = stage1_dir / f"{design_id}_stage1.pdb"
    stage2_pdb = stage2_dir / f"{design_id}_stage2.pdb"

    result = {
        "sample_id": sample_id,
        "pdb_id": pdb_id,
        "design_id": design_id,
        "candidate_id": safe_str(row.get("candidate_id", "")),
        "backbone_key": backbone_key,
        "design_seq": pred_seq,
        "pdb_path": None,
        "raw_pdb": str(raw_pdb),
        "fixed_pdb": str(fixed_pdb),
        "stage1_pdb": str(stage1_pdb),
        "openmm_pdb": str(stage2_pdb),
        "openmm_status": "pending",
        "openmm_error": "",
        "openmm_energy": np.nan,
        "stage1_energy": np.nan,
        "n_replaced_backbone_atoms": 0,
        "n_removed_sidechain_atoms": 0,
        "n_unknown_aa": 0,
        "reused_existing": False,
        "openmm_temp_dir": args.get("_worker_openmm_temp_dir", args.get("openmm_temp_root", "")),
    }

    # Do not blindly trust an existing stage2 PDB. For normalized data,
    # validate H/L/all antigen chains before reusing it.
    if args.get("skip_existing", False) and stage2_pdb.is_file() and stage2_pdb.stat().st_size > 0:
        try:
            pt_path_for_qc = _G_DS_MAP.get(sample_id) or _G_DS_MAP.get(pdb_id)
            sample_for_qc = torch.load(pt_path_for_qc, map_location="cpu")
            qc_h, qc_l, qc_ag = resolve_role_chains_from_pt(sample_for_qc)
            existing_qc = complex_interface_qc(
                stage2_pdb, qc_h, qc_l, qc_ag,
                cutoff=float(args.get("interface_qc_cutoff", 5.0)),
            )
            add_complex_qc(result, "final", existing_qc)
            require_complex_retained(
                existing_qc, qc_h, qc_l, qc_ag, "existing stage2"
            )
            if (
                args.get("require_final_interface_contact", False)
                and existing_qc["interface_atom_pairs"]
                < int(args.get("min_interface_atom_pairs", 1))
            ):
                raise RuntimeError(
                    "existing stage2 has no required H/L-antigen interface contact"
                )
            result["heavy_chain"] = qc_h
            result["light_chain"] = qc_l
            result["antigen_chains"] = ";".join(qc_ag)
            result["openmm_status"] = "success"
            result["reused_existing"] = True
            return result
        except Exception:
            # stale/incomplete result -> recompute rather than silently reuse
            result["reused_existing"] = False

    try:
        # sample PT
        pt_path = _G_DS_MAP.get(sample_id) or _G_DS_MAP.get(pdb_id)
        if not pt_path:
            raise FileNotFoundError(f"Cannot find PT sample for sample_id={sample_id}, pdb_id={pdb_id}")
        sample = torch.load(pt_path, map_location="cpu")

        # Release adapter: require an explicit local mapping for each sample.
        # Never prefer stale absolute paths embedded in PT metadata.
        template = _G_TEMPLATE_MAP.get(sample_id, "")
        if not template or not Path(template).is_file():
            raise FileNotFoundError(f"Explicit template mapping absent for {sample_id}")
        template = str(Path(template).resolve())
        result["pdb_path"] = template
        template_pdb = Path(template)

        # Resolve chain roles from the normalized PT. No filename/case guessing.
        heavy_chain, light_chain, antigen_chains = resolve_role_chains_from_pt(sample)
        result["heavy_chain"] = heavy_chain
        result["light_chain"] = light_chain
        result["antigen_chains"] = ";".join(antigen_chains)

        template_qc = complex_interface_qc(
            template_pdb,
            heavy_chain,
            light_chain,
            antigen_chains,
            cutoff=float(args.get("interface_qc_cutoff", 5.0)),
        )
        add_complex_qc(result, "template", template_qc)
        require_complex_retained(
            template_qc, heavy_chain, light_chain, antigen_chains, "template"
        )
        if (
            args.get("require_template_interface_contact", False)
            and template_qc["interface_atom_pairs"]
            < int(args.get("min_interface_atom_pairs", 1))
        ):
            raise RuntimeError(
                "template has no required H/L-antigen interface contact: "
                f"min_dist={template_qc['interface_min_dist_A']}, "
                f"pairs={template_qc['interface_atom_pairs']}"
            )

        # prediction
        if backbone_key not in _G_PRED:
            if design_id in _G_PRED:
                backbone_key = design_id
            elif sample_id in _G_PRED:
                backbone_key = sample_id
            else:
                raise KeyError(f"backbone_key/design_id/sample_id not found in pred pt: {backbone_key}, {design_id}, {sample_id}")
        pred_item = _G_PRED[backbone_key]
        bb = get_bb_pred(pred_item)

        design_mask, mask_source = choose_design_mask(sample, pred_seq)
        idx = design_mask.nonzero(as_tuple=False).view(-1)
        bb_sel = bb[idx]
        positions, position_mapping_source, coord_mapping_info = build_positions_for_candidate(
            row, sample, template_pdb, design_mask,
            force_template_order=bool(args.get("force_template_order_mapping", False)),
            force_ca_coordinate=bool(args.get("force_ca_coordinate_mapping", False)),
            ca_mapping_max_dist=float(args.get("ca_mapping_max_dist", 2.0)),
        )
        result["mask_source"] = mask_source
        result["position_mapping_source"] = position_mapping_source
        if isinstance(coord_mapping_info, dict):
            result.update(coord_mapping_info)
        result["n_design_positions"] = int(len(positions))
        if "template_pdb_residue_order_by_node_index" in position_mapping_source:
            raise RuntimeError("Unverified template-order mapping is not accepted in the release adapter")
        if len(set(positions)) != len(positions) or any(x[0] not in (heavy_chain, light_chain) for x in positions):
            raise RuntimeError("Duplicate design mapping or design positions outside antibody chains")
        expected_chains = [safe_str(sample["node_chain_id_str"][i]) for i in idx.tolist()]
        if [pos[0] for pos in positions] != expected_chains:
            raise RuntimeError("Design mapping does not preserve graph chain identity")

        # Write candidate raw PDB with actual CDR/design backbone replacement.
        rep = write_candidate_raw_pdb(
            template_pdb=template_pdb,
            out_pdb=raw_pdb,
            design_positions=positions,
            pred_seq=pred_seq,
            bb_selected=bb_sel,
            unknown_aa_policy=args.get("unknown_aa_policy", "ALA"),
        )
        result.update(rep)
        if result["n_design_residues_missing_in_pdb"] != 0 or result["n_unknown_aa"] != 0:
            raise RuntimeError("Incomplete design residue replacement")
        verify_designed_residue_names(raw_pdb, positions, pred_seq)
        if result["n_replaced_backbone_atoms"] <= 0:
            raise RuntimeError(
                "No backbone atoms were replaced. This means raw_pdb equals template PDB; "
                "check designed_positions chain/residue mapping."
            )

        raw_qc = complex_interface_qc(
            raw_pdb, heavy_chain, light_chain, antigen_chains,
            cutoff=float(args.get("interface_qc_cutoff", 5.0)),
        )
        add_complex_qc(result, "raw", raw_qc)
        require_complex_retained(
            raw_qc, heavy_chain, light_chain, antigen_chains, "raw candidate"
        )

        if args.get("dry_run", False):
            result["openmm_status"] = "raw_pdb_written"
            return result

        # PDBFixer + OpenMM minimization.
        # Keep only the intended H/L/antigen protein complex, then let PDBFixer
        # rebuild missing sidechain atoms/hydrogens WITHOUT globally deleting
        # HETATM-labelled protein antigens.
        prep_info = fix_pdb_with_pdbfixer(
            raw_pdb,
            fixed_pdb,
            ph=float(args.get("ph", 7.0)),
            protein_chains=[heavy_chain, light_chain, *antigen_chains],
        )
        result.update(prep_info)

        protein_only_path = Path(prep_info["protein_only_pdb"])
        prefixer_qc = complex_interface_qc(
            protein_only_path,
            heavy_chain,
            light_chain,
            antigen_chains,
            cutoff=float(args.get("interface_qc_cutoff", 5.0)),
        )
        add_complex_qc(result, "prefixer", prefixer_qc)
        require_complex_retained(
            prefixer_qc,
            heavy_chain,
            light_chain,
            antigen_chains,
            "selected-protein input to PDBFixer",
        )

        fixed_qc = complex_interface_qc(
            fixed_pdb, heavy_chain, light_chain, antigen_chains,
            cutoff=float(args.get("interface_qc_cutoff", 5.0)),
        )
        add_complex_qc(result, "fixed", fixed_qc)
        require_complex_retained(
            fixed_qc, heavy_chain, light_chain, antigen_chains, "PDBFixer output"
        )

        # Antigen protein residues should be retained. Non-protein
        # waters/ions/glycans were removed before PDBFixer; protein antigen
        # chains must remain.
        template_ag_n = max(int(template_qc["antigen_residues_total"]), 1)
        fixed_ret = float(fixed_qc["antigen_residues_total"]) / template_ag_n
        result["fixed_antigen_residue_retention"] = fixed_ret
        if fixed_ret < float(args.get("min_antigen_residue_retention", 0.90)):
            raise RuntimeError(
                f"PDBFixer antigen protein retention too low: {fixed_ret:.3f}"
            )

        worker_temp_dir = args.get("_worker_openmm_temp_dir", args.get("openmm_temp_root", ""))
        e1 = openmm_minimize(
            fixed_pdb, stage1_pdb,
            platform_name=args["openmm_platform"],
            max_iterations=int(args["stage1_iters"]),
            cpu_threads=int(args.get("cpu_threads_per_worker", 1)),
            openmm_temp_dir=worker_temp_dir,
            cuda_precision=args.get("cuda_precision", "mixed"),
            cuda_device_index=args.get("cuda_device_index", ""),
        )
        e2 = openmm_minimize(
            stage1_pdb, stage2_pdb,
            platform_name=args["openmm_platform"],
            max_iterations=int(args["stage2_iters"]),
            cpu_threads=int(args.get("cpu_threads_per_worker", 1)),
            openmm_temp_dir=worker_temp_dir,
            cuda_precision=args.get("cuda_precision", "mixed"),
            cuda_device_index=args.get("cuda_device_index", ""),
        )
        result["stage1_energy"] = e1
        result["openmm_energy"] = e2

        final_qc = complex_interface_qc(
            stage2_pdb, heavy_chain, light_chain, antigen_chains,
            cutoff=float(args.get("interface_qc_cutoff", 5.0)),
        )
        add_complex_qc(result, "final", final_qc)
        require_complex_retained(
            final_qc, heavy_chain, light_chain, antigen_chains, "final stage2"
        )

        template_ag_n = max(int(template_qc["antigen_residues_total"]), 1)
        final_ret = float(final_qc["antigen_residues_total"]) / template_ag_n
        result["final_antigen_residue_retention"] = final_ret
        if final_ret < float(args.get("min_antigen_residue_retention", 0.90)):
            raise RuntimeError(
                f"final antigen protein retention too low: {final_ret:.3f}"
            )

        if (
            args.get("require_final_interface_contact", False)
            and final_qc["interface_atom_pairs"]
            < int(args.get("min_interface_atom_pairs", 1))
        ):
            raise RuntimeError(
                "final stage2 lost H/L-antigen interface contact: "
                f"min_dist={final_qc['interface_min_dist_A']}, "
                f"pairs={final_qc['interface_atom_pairs']}"
            )

        verify_designed_residue_names(fixed_pdb, positions, pred_seq)
        verify_designed_residue_names(stage2_pdb, positions, pred_seq)
        result["design_sequence_verified"] = True
        result["openmm_status"] = "success"
        return result
    except Exception as e:
        result["openmm_status"] = "failed_pre_openmm"
        result["openmm_error"] = str(e)
        if args.get("debug_traceback", False):
            result["traceback"] = traceback.format_exc()
        return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", required=True)
    ap.add_argument("--sample_csv", required=True)
    ap.add_argument("--backbone_pred_pt", required=True)
    ap.add_argument("--graph_metadata_jsonl", default="")  # kept for CLI compatibility
    ap.add_argument("--template_pdb_map_csv", default="")
    ap.add_argument("--raw_pdb_root", default="")
    ap.add_argument("--pdb_search_roots", default="")
    ap.add_argument("--split", default="test")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--openmm_platform", default="CPU", choices=["CPU", "CUDA", "Reference"])
    ap.add_argument("--openmm_temp_root", default="", help="Root for per-worker temp/cache dirs. Default: <output_dir>/openmm_tmp. Avoids /tmp for OpenMM/CUDA runtime compilation files.")
    ap.add_argument("--cuda_precision", default="mixed", help="CUDA precision property when --openmm_platform CUDA. Usually mixed/single/double.")
    ap.add_argument("--cuda_device_index", default="", help="Optional CUDA device index passed to OpenMM CUDA platform.")
    ap.add_argument("--n_workers", type=int, default=1)
    ap.add_argument("--cpu_threads_per_worker", type=int, default=1)
    ap.add_argument("--stage1_iters", type=int, default=20)
    ap.add_argument("--stage2_iters", type=int, default=40)
    ap.add_argument("--ph", type=float, default=7.0)
    ap.add_argument("--unknown_aa_policy", default="ALA", choices=["ALA", "GLY", "fail"])
    ap.add_argument("--skip_binding_proxy", action="store_true")
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="Only write raw PDB with replaced backbone; skip PDBFixer/OpenMM")
    ap.add_argument("--force_template_order_mapping", action="store_true", help="Ignore CSV/PT chain/resSeq fields and map design node index directly to template PDB residue order")
    ap.add_argument("--force_ca_coordinate_mapping", action="store_true", help="Map design nodes to template PDB residues by nearest CA coordinate; recommended for this dataset")
    ap.add_argument("--ca_mapping_max_dist", type=float, default=2.0, help="Maximum allowed CA distance in Angstrom for coordinate-based node->PDB residue mapping")
    ap.add_argument("--interface_qc_cutoff", type=float, default=5.0)
    ap.add_argument("--min_interface_atom_pairs", type=int, default=1)
    ap.add_argument("--min_antigen_residue_retention", type=float, default=0.90)
    ap.add_argument("--require_template_interface_contact", action="store_true")
    ap.add_argument("--require_final_interface_contact", action="store_true")
    ap.add_argument("--debug_traceback", action="store_true")
    ap.add_argument("--max_rows", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    ensure_dir(out_dir)
    ensure_dir(out_dir / "logs")

    # Do not let OpenMM/CUDA runtime compilation use /tmp by default.
    # Each worker will create a pid-specific subdirectory below this root.
    if not safe_str(args.openmm_temp_root):
        args.openmm_temp_root = str(out_dir / "openmm_tmp")
    ensure_dir(Path(args.openmm_temp_root))
    print(f"[INFO] OpenMM temp root: {args.openmm_temp_root}")

    df = pd.read_csv(args.sample_csv, dtype={"sample_id": str, "pdb_id": str, "design_id": str, "backbone_key": str}, low_memory=False)
    if args.max_rows and args.max_rows > 0:
        df = df.head(args.max_rows).copy()
    # Make sure required columns exist.
    if "design_id" not in df.columns:
        df["design_id"] = df.apply(lambda r: f"{safe_str(r.get('sample_id'))}__cand{safe_str(r.get('candidate_id','0'))}", axis=1)
    if "backbone_key" not in df.columns:
        df["backbone_key"] = df["design_id"]
    seq_cols = ["candidate_seq", "full_designed_seq", "pred_seq_top1", "pred_seq_sampled", "design_seq"]
    if not any(c in df.columns for c in seq_cols):
        raise ValueError(
            "sample_csv must contain one of: " + ", ".join(seq_cols)
        )

    # Avoid reprocessing if skip_existing and summary exists.
    summary_csv = out_dir / "structure_pipeline_summary.csv"
    progress_csv = out_dir / "structure_pipeline_progress.csv"

    # Build maps.
    dataset_map = load_dataset_map(args.dataset_root, args.split)
    search_roots = []
    if args.pdb_search_roots:
        search_roots.extend([x for x in args.pdb_search_roots.split(",") if x.strip()])
    if args.raw_pdb_root:
        search_roots.append(args.raw_pdb_root)
    print(f"[INFO] Building PDB index from {search_roots}")
    pdb_index = build_pdb_index(search_roots)
    print(f"[INFO] PDB index size: {len(pdb_index)}")
    template_map = load_template_map(args.template_pdb_map_csv)
    print(f"[INFO] template map size: {len(template_map)}")

    # Backbone subset to avoid loading all 31k candidates per worker.
    keys = []
    for _, r in df.iterrows():
        keys.append(safe_str(r.get("backbone_key")) or safe_str(r.get("design_id")) or safe_str(r.get("sample_id")))
    subset_pt = out_dir / "backbone_subset_for_openmm.pt"
    pred_pt = load_predictions_subset(args.backbone_pred_pt, keys, subset_pt)

    args_dict = vars(args).copy()
    args_dict["output_dir"] = str(out_dir)

    tasks = df.to_dict(orient="records")
    print(f"[INFO] tasks: {len(tasks)} workers={args.n_workers} platform={args.openmm_platform}")

    results = []
    if args.n_workers <= 1:
        init_worker(args_dict, pred_pt, dataset_map, pdb_index, template_map)
        for i, t in enumerate(tasks, 1):
            res = process_one(t)
            results.append(res)
            print(f"[{res['openmm_status']}] {res['design_id']} sample={res['sample_id']} "
                  f"replaced={res.get('n_replaced_backbone_atoms',0)} E={res.get('openmm_energy')} err={res.get('openmm_error','')}", flush=True)
            if i % 10 == 0:
                pd.DataFrame(results).to_csv(progress_csv, index=False)
    else:
        with ProcessPoolExecutor(
            max_workers=args.n_workers,
            initializer=init_worker,
            initargs=(args_dict, pred_pt, dataset_map, pdb_index, template_map),
        ) as ex:
            futs = [ex.submit(process_one, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                results.append(res)
                print(f"[{res['openmm_status']}] {res['design_id']} sample={res['sample_id']} "
                      f"replaced={res.get('n_replaced_backbone_atoms',0)} E={res.get('openmm_energy')} err={res.get('openmm_error','')}", flush=True)
                if i % 10 == 0:
                    pd.DataFrame(results).to_csv(progress_csv, index=False)

    out = pd.DataFrame(results)
    sort_cols = [c for c in ["sample_id", "design_id"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols).reset_index(drop=True)
    out["openmm_temp_root"] = str(args.openmm_temp_root)
    out.to_csv(summary_csv, index=False)
    # mmgbsa proxy placeholder for compatibility.
    mm_cols = [c for c in ["sample_id", "pdb_id", "design_id", "backbone_key", "openmm_energy", "stage1_energy", "openmm_status"] if c in out.columns]
    out[mm_cols].to_csv(out_dir / "mmgbsa_proxy.csv", index=False)
    print(f"[INFO] Saved: {summary_csv}")
    print(f"[INFO] Saved: {out_dir / 'mmgbsa_proxy.csv'}")
    print("[INFO] openmm_status counts:")
    print(out["openmm_status"].value_counts(dropna=False))
    if "n_replaced_backbone_atoms" in out.columns:
        print("[INFO] n_replaced_backbone_atoms summary:")
        print(out["n_replaced_backbone_atoms"].describe())


if __name__ == "__main__":
    main()