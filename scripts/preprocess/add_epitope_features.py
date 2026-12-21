#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Add all-heavy-atom epitope targets and leakage-aware conditioning features.

The native complex defines an antigen epitope mask (known conditioning for the
epitope-conditioned task) and native residue-residue contact targets.  Geometry
derived from designable CDR residues is never exposed in ``node_epitope_feat``:
all design-node input rows are exactly zero.

Input feature columns (node_epitope_feat, dim=4):
  0. antigen epitope indicator;
  1. antigen-node indicator;
  2. clipped CA distance to the known epitope, scaled to [0,1];
  3. log1p fixed-framework contact count, scaled to [0,1].

Supervision-only fields:
  epitope_mask
  native_contact_mask
  node_epitope_distance
  node_epitope_contact_count
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch

try:
    from scipy.spatial import cKDTree
except Exception:  # pragma: no cover - optional acceleration
    cKDTree = None


ROLE_HEAVY = 0
ROLE_LIGHT = 1
ROLE_ANTIGEN = 2


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def atomic_torch_save(payload: Any, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def collect_pt_files(root: Path) -> List[Tuple[str, Path]]:
    result = []
    for split in ["train", "val", "test"]:
        split_dir = root / split
        if split_dir.is_dir():
            result.extend((split, path) for path in sorted(split_dir.glob("*.pt")))
    return result


def prepare_output_root(input_dir: Path, output_dir: Path, overwrite: bool) -> None:
    if output_dir.resolve() == input_dir.resolve():
        return
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Use --overwrite or a new path."
        )
    for split in ["train", "val", "test"]:
        (output_dir / split).mkdir(parents=True, exist_ok=True)
    for name in [
        "dataset_summary.json", "index.csv",
        "esm2_feature_summary.json", "esm2_feature_index.csv",
    ]:
        source = input_dir / name
        if source.is_file():
            shutil.copy2(source, output_dir / name)


def rewrite_dataset_index(
    input_dir: Path, output_dir: Path, output_rows: Sequence[Mapping[str, Any]]
) -> None:
    source = input_dir / "index.csv"
    destination = output_dir / "index.csv"
    path_by_id = {str(row["sample_id"]): str(row["pt_path"]) for row in output_rows}
    if source.is_file():
        with source.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)
        if "sample_id" not in fieldnames or "pt_path" not in fieldnames:
            raise ValueError("input index.csv lacks sample_id or pt_path")
        for row in rows:
            sample_id = str(row["sample_id"])
            if sample_id not in path_by_id:
                raise ValueError(f"index sample missing from epitope output: {sample_id}")
            row["pt_path"] = path_by_id[sample_id]
    else:
        fieldnames = ["sample_id", "split", "pt_path"]
        rows = [
            {field: row[field] for field in fieldnames}
            for row in output_rows
        ]
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def atom_is_hydrogen(atom_name: str, element: str) -> bool:
    element = str(element).strip().upper()
    if element:
        return element in {"H", "D"}
    return atom_name.lstrip("0123456789").upper().startswith(("H", "D"))


def normalize_altloc(value: Any) -> str:
    text = str(value).strip()
    return "" if text in {"", "\x00", ".", "?"} else text


def parse_pdb_heavy_atoms(
    pdb_path: Path,
) -> Dict[Tuple[str, str, str], List[List[float]]]:
    """Read first-model protein heavy atoms keyed by chain/resseq/icode."""
    selected: Dict[
        Tuple[str, str, str, str], Tuple[Tuple[int, float], List[float]]
    ] = {}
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
            atom = line[12:16].strip()
            altloc = line[16].strip()
            chain = line[21].strip() or "_"
            resseq = line[22:26].strip()
            icode = line[26].strip()
            element = line[76:78].strip() if len(line) >= 78 else ""
            if atom_is_hydrogen(atom, element):
                continue
            try:
                coord = [
                    float(line[30:38]),
                    float(line[38:46]),
                    float(line[46:54]),
                ]
                occupancy = float(line[54:60].strip() or 0.0)
            except Exception:
                continue
            priority = 2 if altloc == "" else (1 if altloc == "A" else 0)
            key = (chain, resseq, icode, atom)
            rank = (priority, occupancy)
            if key not in selected or rank > selected[key][0]:
                selected[key] = (rank, coord)
    residues: Dict[Tuple[str, str, str], List[List[float]]] = defaultdict(list)
    for (chain, resseq, icode, _atom), (_rank, coord) in selected.items():
        residues[(chain, resseq, icode)].append(coord)
    return dict(residues)


def parse_mmcif_heavy_atoms(
    cif_path: Path,
) -> Dict[Tuple[str, str, str], List[List[float]]]:
    """Read first-model heavy atoms from an mmCIF structure."""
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
    selected: Dict[
        Tuple[str, str, str, str], Tuple[Tuple[int, float], List[float]]
    ] = {}
    for chain in structure[0]:
        chain_id = str(chain.name).strip() or "_"
        for residue in chain:
            resseq = str(residue.seqid.num)
            icode = normalize_altloc(residue.seqid.icode)
            for atom in residue:
                atom_name = str(atom.name).strip()
                if not atom_name:
                    continue
                element = str(getattr(atom.element, "name", "")).strip()
                if atom_is_hydrogen(atom_name, element):
                    continue
                altloc = normalize_altloc(atom.altloc)
                occupancy = float(atom.occ)
                priority = 2 if altloc == "" else (1 if altloc == "A" else 0)
                rank = (priority, occupancy)
                key = (chain_id, resseq, icode, atom_name)
                if key in selected and rank <= selected[key][0]:
                    continue
                selected[key] = (
                    rank,
                    [
                        float(atom.pos.x),
                        float(atom.pos.y),
                        float(atom.pos.z),
                    ],
                )
    residues: Dict[Tuple[str, str, str], List[List[float]]] = defaultdict(list)
    for (chain, resseq, icode, _atom), (_rank, coord) in selected.items():
        residues[(chain, resseq, icode)].append(coord)
    return dict(residues)


def parse_structure_heavy_atoms(
    structure_path: Path,
) -> Dict[Tuple[str, str, str], List[List[float]]]:
    suffix = structure_path.suffix.lower()
    if suffix in {".cif", ".mmcif"}:
        return parse_mmcif_heavy_atoms(structure_path)
    if suffix in {".pdb", ".ent"}:
        return parse_pdb_heavy_atoms(structure_path)
    raise ValueError(
        f"unsupported structure format {suffix!r}: {structure_path}; "
        "expected .pdb, .ent, .cif, or .mmcif"
    )


def node_residue_keys(sample: Mapping[str, Any]) -> List[Tuple[str, str, str]]:
    chains = [str(x) for x in sample["node_chain_id_str"]]
    if "node_resseq_str" in sample:
        resseq = [str(x) for x in sample["node_resseq_str"]]
    else:
        resseq = [str(int(x)) for x in torch.as_tensor(sample["node_resseq"]).tolist()]
    if "node_icode_str" in sample:
        icodes = [str(x) for x in sample["node_icode_str"]]
    else:
        icodes = [
            "" if int(x) == 0 else chr(int(x))
            for x in torch.as_tensor(sample["node_icode"]).tolist()
        ]
    if not (len(chains) == len(resseq) == len(icodes)):
        raise ValueError("node residue identifier fields have inconsistent lengths")
    return list(zip(chains, resseq, icodes))


def contact_node_pairs(
    node_atoms: Dict[int, np.ndarray],
    first_nodes: Sequence[int],
    second_nodes: Sequence[int],
    cutoff: float,
) -> Set[Tuple[int, int]]:
    first_coords: List[List[float]] = []
    first_owner: List[int] = []
    second_coords: List[List[float]] = []
    second_owner: List[int] = []
    for node_i in first_nodes:
        for coord in node_atoms.get(int(node_i), np.zeros((0, 3))):
            first_coords.append(coord.tolist())
            first_owner.append(int(node_i))
    for node_i in second_nodes:
        for coord in node_atoms.get(int(node_i), np.zeros((0, 3))):
            second_coords.append(coord.tolist())
            second_owner.append(int(node_i))
    if not first_coords or not second_coords:
        return set()
    first_array = np.asarray(first_coords, dtype=np.float32)
    second_array = np.asarray(second_coords, dtype=np.float32)
    pairs: Set[Tuple[int, int]] = set()
    if cKDTree is not None:
        neighborhoods = cKDTree(first_array).query_ball_tree(
            cKDTree(second_array), r=float(cutoff)
        )
        for atom_i, hits in enumerate(neighborhoods):
            for atom_j in hits:
                pairs.add((first_owner[atom_i], second_owner[atom_j]))
        return pairs
    cutoff2 = float(cutoff) ** 2
    chunk = 1024
    for start in range(0, len(first_array), chunk):
        distances2 = np.sum(
            (
                first_array[start : start + chunk, None, :]
                - second_array[None, :, :]
            )
            ** 2,
            axis=-1,
        )
        first_local, second_local = np.where(distances2 <= cutoff2)
        for i, j in zip(first_local.tolist(), second_local.tolist()):
            pairs.add((first_owner[start + i], second_owner[j]))
    return pairs


def ca_min_distance_to_epitope(
    node_pos: torch.Tensor, epitope_indices: Sequence[int]
) -> torch.Tensor:
    n_nodes = int(node_pos.shape[0])
    if not epitope_indices:
        return torch.full((n_nodes,), float("inf"), dtype=torch.float32)
    epitope_pos = node_pos[torch.tensor(epitope_indices, dtype=torch.long)]
    result = torch.empty((n_nodes,), dtype=torch.float32)
    chunk = 2048
    for start in range(0, n_nodes, chunk):
        result[start : start + chunk] = torch.cdist(
            node_pos[start : start + chunk].float(), epitope_pos.float()
        ).min(dim=1).values
    return result


def build_features(
    sample: Mapping[str, Any],
    cutoff: float,
    distance_clip: float,
    epitope_source: str,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    roles = torch.as_tensor(sample["chain_role_ids"], dtype=torch.long).view(-1)
    design = torch.as_tensor(sample["node_mask_design"], dtype=torch.bool).view(-1)
    node_pos = torch.as_tensor(sample["node_pos"], dtype=torch.float32)
    n_nodes = int(node_pos.shape[0])
    if roles.numel() != n_nodes or design.numel() != n_nodes:
        raise ValueError("role/design tensors are not aligned to node_pos")
    meta = sample.get("meta", {})
    pdb_path = Path(str(meta.get("pdb_path", "")))
    if not pdb_path.is_file():
        raise FileNotFoundError(f"PDB path unavailable for heavy-atom epitope: {pdb_path}")

    residue_atoms = parse_structure_heavy_atoms(pdb_path)
    keys = node_residue_keys(sample)
    node_atoms: Dict[int, np.ndarray] = {}
    for node_i, key in enumerate(keys):
        atoms = residue_atoms.get(key, [])
        if atoms:
            node_atoms[node_i] = np.asarray(atoms, dtype=np.float32)
    mapped_nodes = len(node_atoms)
    mapped_fraction = mapped_nodes / max(n_nodes, 1)
    if mapped_fraction < 0.95:
        raise ValueError(
            f"only {mapped_fraction:.2%} graph residues map to PDB heavy atoms"
        )

    antibody = torch.where((roles == ROLE_HEAVY) | (roles == ROLE_LIGHT))[0].tolist()
    fixed_antibody = [i for i in antibody if not bool(design[i])]
    antigen = torch.where(roles == ROLE_ANTIGEN)[0].tolist()
    if not antibody or not antigen:
        raise ValueError("sample must contain antibody and antigen nodes")

    native_pairs = contact_node_pairs(
        node_atoms, antibody, antigen, cutoff=cutoff
    )
    fixed_pairs = contact_node_pairs(
        node_atoms, fixed_antibody, antigen, cutoff=cutoff
    )
    source_pairs = native_pairs if epitope_source == "all_antibody" else fixed_pairs
    epitope_indices = sorted({antigen_i for _, antigen_i in source_pairs})
    if not epitope_indices:
        raise ValueError(
            f"no antigen epitope residues using source={epitope_source}, cutoff={cutoff}"
        )

    epitope_mask = torch.zeros((n_nodes,), dtype=torch.bool)
    epitope_mask[epitope_indices] = True
    native_contact_count = torch.zeros((n_nodes,), dtype=torch.float32)
    fixed_contact_count = torch.zeros((n_nodes,), dtype=torch.float32)
    for ab_i, ag_i in native_pairs:
        native_contact_count[ab_i] += 1
        native_contact_count[ag_i] += 1
    for ab_i, ag_i in fixed_pairs:
        fixed_contact_count[ab_i] += 1
        fixed_contact_count[ag_i] += 1
    native_contact_mask = native_contact_count > 0

    distance = ca_min_distance_to_epitope(node_pos, epitope_indices)
    distance_scaled = torch.clamp(distance, 0.0, distance_clip) / distance_clip
    fixed_scaled = torch.log1p(fixed_contact_count) / math.log(1.0 + 32.0)
    fixed_scaled = torch.clamp(fixed_scaled, 0.0, 1.0)
    is_antigen = (roles == ROLE_ANTIGEN).float()
    feature = torch.stack(
        [
            epitope_mask.float(),
            is_antigen,
            distance_scaled,
            fixed_scaled,
        ],
        dim=1,
    )
    # Native CDR geometry is never an input feature.
    feature[design] = 0.0
    if design.any() and float(feature[design].abs().max()) != 0.0:
        raise RuntimeError("design-node epitope input rows are not zero")

    fields = {
        "epitope_mask": epitope_mask,
        "native_contact_mask": native_contact_mask,
        "node_epitope_distance": distance[:, None],
        "node_epitope_contact_count": native_contact_count[:, None],
        "node_epitope_feat": feature,
        "node_epitope_feat_masked": feature.clone(),
    }
    audit = {
        "n_nodes": n_nodes,
        "n_pdb_atom_mapped_nodes": mapped_nodes,
        "pdb_atom_mapping_fraction": mapped_fraction,
        "n_native_contact_pairs": len(native_pairs),
        "n_fixed_contact_pairs": len(fixed_pairs),
        "n_epitope_residues": len(epitope_indices),
        "n_design_nodes_zeroed": int(design.sum()),
    }
    return fields, audit


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, type=Path)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--output_dir", type=Path)
    output.add_argument("--in_place", action="store_true")
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument("--distance_clip", type=float, default=20.0)
    parser.add_argument(
        "--epitope_source",
        choices=["all_antibody", "fixed_antibody"],
        default="all_antibody",
        help=(
            "all_antibody treats the native/contact-derived antigen epitope as "
            "known conditioning; fixed_antibody is stricter but may miss CDR-only epitopes."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.cutoff <= 0 or args.distance_clip <= 0:
        raise ValueError("cutoff and distance_clip must be positive")
    output_dir = args.input_dir if args.in_place else args.output_dir
    assert output_dir is not None
    files = collect_pt_files(args.input_dir)
    if not files:
        raise FileNotFoundError(f"no train/val/test .pt files under {args.input_dir}")
    prepare_output_root(args.input_dir, output_dir, args.overwrite)

    rows = []
    failures = []
    for split, input_path in files:
        sample_id = input_path.stem
        try:
            sample = torch_load(input_path)
            sample_id = str(sample["sample_id"])
            fields, audit = build_features(
                sample, args.cutoff, args.distance_clip, args.epitope_source
            )
            sample.update(fields)
            sample.setdefault("meta", {})
            sample["meta"].update(
                {
                    "epitope_geometry": "all_heavy_atom",
                    "epitope_cutoff_angstrom": float(args.cutoff),
                    "epitope_source": args.epitope_source,
                    "epitope_conditioning_policy": (
                        "antigen_epitope_known; design-node_geometry_features_zero"
                    ),
                    "epitope_requires_mask_at_inference": True,
                    "epitope_feat_dim": 4,
                    "epitope_input_design_rows_zero": True,
                }
            )
            output_path = output_dir / split / input_path.name
            atomic_torch_save(sample, output_path)
            rows.append(
                {
                    "sample_id": sample_id,
                    "split": split,
                    "pt_path": str(output_path),
                    **audit,
                }
            )
        except Exception as exc:
            failures.append(
                {
                    "sample_id": sample_id,
                    "split": split,
                    "path": str(input_path),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

    index_fields = [
        "sample_id", "split", "pt_path", "n_nodes",
        "n_pdb_atom_mapped_nodes", "pdb_atom_mapping_fraction",
        "n_native_contact_pairs", "n_fixed_contact_pairs",
        "n_epitope_residues", "n_design_nodes_zeroed",
    ]
    with (output_dir / "epitope_feature_index.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=index_fields)
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "epitope_feature_failures.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fields = ["sample_id", "split", "path", "error_type", "error"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(failures)
    if not failures:
        rewrite_dataset_index(args.input_dir, output_dir, rows)

    summary = {
        "schema_version": "xabgen_epitope_feature_summary_v3",
        "input_dir": str(args.input_dir),
        "output_dir": str(output_dir),
        "geometry": "all_heavy_atom",
        "cutoff_angstrom": args.cutoff,
        "distance_clip_angstrom": args.distance_clip,
        "epitope_source": args.epitope_source,
        "input_feature_columns": [
            "is_antigen_epitope",
            "is_antigen_node",
            "clipped_scaled_ca_distance_to_epitope",
            "scaled_fixed_framework_contact_count",
        ],
        "design_node_input_rows_zero": True,
        "n_input_samples": len(files),
        "n_success": len(rows),
        "n_failed": len(failures),
        "audit_passed": len(rows) == len(files) and not failures,
    }
    (output_dir / "epitope_feature_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["audit_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
