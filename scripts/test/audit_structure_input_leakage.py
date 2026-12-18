#!/usr/bin/env python3
"""Audit XAbGen graph inputs for native-structure leakage.

The audit reproduces the training-time ``prepare_graph_inputs`` call, compares
the realized model inputs with native coordinate labels in each ``.pt`` file,
and checks sequence/PLM/epitope masking plus geometry-edge consistency.

This script is read-only with respect to the dataset.  It writes only a CSV
and JSON report under ``--output-dir``.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import inspect
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch


MASK_TOKEN_ID = 21


def parse_split(value: str) -> Tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--split must be NAME=/path/to/pt_dir")
    name, raw_path = value.split("=", 1)
    name = name.strip()
    path = Path(raw_path).expanduser().resolve()
    if not name:
        raise argparse.ArgumentTypeError("split name is empty")
    if not path.exists():
        raise argparse.ArgumentTypeError(f"split path does not exist: {path}")
    return name, path


def load_prepare_function(module_path: Path):
    spec = importlib.util.spec_from_file_location("xabgen_structure_inputs_audit", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    function = getattr(module, "prepare_graph_inputs", None)
    if function is None:
        raise RuntimeError(f"{module_path} has no prepare_graph_inputs()")
    return function


def torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def unwrap_sample(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        required = {"node_pos", "node_mask_design"}
        if required.issubset(value.keys()):
            return value
        for key in ("sample", "graph", "data"):
            nested = value.get(key)
            if isinstance(nested, Mapping) and required.issubset(nested.keys()):
                return nested
    raise ValueError("loaded object is not a recognized XAbGen graph sample")


def clone_sample(sample: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        key: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value
        for key, value in sample.items()
    }


def finite_float_tensor(value: Any, shape_tail: Sequence[int]) -> Optional[torch.Tensor]:
    if not isinstance(value, torch.Tensor):
        return None
    tensor = value.detach().cpu().float()
    if tensor.ndim < len(shape_tail):
        return None
    if tuple(tensor.shape[-len(shape_tail):]) != tuple(shape_tail):
        return None
    return tensor


def bool_vector(sample: Mapping[str, Any], key: str, n: int) -> torch.Tensor:
    value = sample.get(key)
    if not isinstance(value, torch.Tensor) or value.numel() != n:
        return torch.zeros(n, dtype=torch.bool)
    return value.detach().cpu().bool().view(-1)


def safe_mean(values: Iterable[float]) -> float:
    xs = [float(x) for x in values if math.isfinite(float(x))]
    return float(statistics.fmean(xs)) if xs else float("nan")


def safe_median(values: Iterable[float]) -> float:
    xs = [float(x) for x in values if math.isfinite(float(x))]
    return float(statistics.median(xs)) if xs else float("nan")


def percentile(values: Iterable[float], q: float) -> float:
    xs = sorted(float(x) for x in values if math.isfinite(float(x)))
    if not xs:
        return float("nan")
    if len(xs) == 1:
        return xs[0]
    index = (len(xs) - 1) * q
    lo = int(math.floor(index))
    hi = int(math.ceil(index))
    if lo == hi:
        return xs[lo]
    return xs[lo] * (hi - index) + xs[hi] * (index - lo)


def selected_noise(split_name: str, train_noise: float, eval_noise: float) -> float:
    return float(train_noise if split_name.lower() in {"train", "training"} else eval_noise)


def call_prepare(
    function,
    sample: Dict[str, Any],
    structure_input_mode: str,
    noise_std: float,
    seed: int,
    edge_k: int,
) -> Dict[str, Any]:
    candidates = {
        "mask_plm": True,
        "mask_scalar_dims": None,
        "mask_structure": True,
        "structure_noise_std": float(noise_std),
        "structure_input_mode": structure_input_mode,
        "deterministic_seed": int(seed),
        "edge_rebuild_knn": int(edge_k),
        "expose_design_sequence": False,
    }
    parameters = inspect.signature(function).parameters
    kwargs = {key: value for key, value in candidates.items() if key in parameters}
    random.seed(seed)
    torch.manual_seed(seed)
    prepared = function(sample, **kwargs)
    if not isinstance(prepared, dict):
        raise TypeError("prepare_graph_inputs() did not return a dict")
    return prepared


def vector_rmsd(delta: torch.Tensor) -> float:
    if delta.numel() == 0:
        return float("nan")
    return float(torch.sqrt(delta.float().pow(2).sum(dim=-1).mean()).item())


def edge_audit(
    prepared: Mapping[str, Any],
    mask: torch.Tensor,
    input_ca: torch.Tensor,
    target_ca: torch.Tensor,
) -> Dict[str, float]:
    result = {
        "n_edges_touching_mask": 0,
        "edge_distance_mae_to_input": float("nan"),
        "edge_distance_mae_to_target": float("nan"),
    }
    edge_index = prepared.get("edge_index")
    edge_scalar = prepared.get("edge_scalar")
    if not isinstance(edge_index, torch.Tensor) or not isinstance(edge_scalar, torch.Tensor):
        return result
    edge_index = edge_index.detach().cpu().long()
    edge_scalar = edge_scalar.detach().cpu().float()
    if edge_index.ndim != 2 or edge_index.shape[0] != 2 or edge_scalar.ndim != 2:
        return result
    if edge_index.shape[1] != edge_scalar.shape[0] or edge_scalar.shape[1] < 5:
        return result
    src, dst = edge_index
    valid = (src >= 0) & (dst >= 0) & (src < mask.numel()) & (dst < mask.numel())
    if not bool(valid.any()):
        return result
    src = src[valid]
    dst = dst[valid]
    stored = edge_scalar[valid, 4]
    touches = mask[src] | mask[dst]
    if not bool(touches.any()):
        return result
    src = src[touches]
    dst = dst[touches]
    stored = stored[touches]
    input_distance = torch.norm(input_ca[src] - input_ca[dst], dim=-1)
    target_distance = torch.norm(target_ca[src] - target_ca[dst], dim=-1)
    result["n_edges_touching_mask"] = int(src.numel())
    result["edge_distance_mae_to_input"] = float(torch.mean(torch.abs(stored - input_distance)).item())
    result["edge_distance_mae_to_target"] = float(torch.mean(torch.abs(stored - target_distance)).item())
    return result


def masked_nonzero_fraction(value: Any, mask: torch.Tensor) -> float:
    if not isinstance(value, torch.Tensor) or value.shape[0] != mask.numel() or not bool(mask.any()):
        return float("nan")
    rows = value.detach().cpu()[mask]
    if rows.numel() == 0:
        return float("nan")
    flat = rows.reshape(rows.shape[0], -1)
    return float((flat.abs().sum(dim=-1) > 1e-8).float().mean().item())


def audit_one(
    path: Path,
    split_name: str,
    prepare_function,
    mode: str,
    noise_std: float,
    seed: int,
    edge_k: int,
) -> Dict[str, Any]:
    raw = unwrap_sample(torch_load(path))
    sample = clone_sample(raw)
    preexisting_input = "node_pos_input" in sample or "bb_coords_input" in sample
    prepared = call_prepare(prepare_function, sample, mode, noise_std, seed, edge_k)

    target_ca = finite_float_tensor(sample.get("node_pos"), (3,))
    target_bb = finite_float_tensor(sample.get("bb_coords"), (4, 3))
    if target_ca is None and target_bb is not None:
        target_ca = target_bb[:, 1, :]
    input_ca = finite_float_tensor(prepared.get("node_pos_input"), (3,))
    input_bb = finite_float_tensor(prepared.get("bb_coords_input"), (4, 3))
    if target_ca is None or input_ca is None or target_ca.shape != input_ca.shape:
        raise ValueError("missing or incompatible node_pos/node_pos_input")

    n = int(target_ca.shape[0])
    design = bool_vector(sample, "node_mask_design", n)
    cdr = bool_vector(sample, "cdr_mask", n)
    mask = design | cdr
    if not bool(mask.any()):
        raise ValueError("sample has no design/CDR residues")

    residue_error = torch.norm(input_ca[mask] - target_ca[mask], dim=-1)
    framework = ~mask
    framework_error = torch.norm(input_ca[framework] - target_ca[framework], dim=-1) if bool(framework.any()) else torch.empty(0)

    bb_rmsd = float("nan")
    if target_bb is not None and input_bb is not None and target_bb.shape == input_bb.shape:
        atom_mask = sample.get("bb_atom_mask")
        if isinstance(atom_mask, torch.Tensor) and tuple(atom_mask.shape) == tuple(target_bb.shape[:2]):
            valid_bb = mask[:, None] & atom_mask.detach().cpu().bool()
        else:
            valid_bb = mask[:, None].expand(target_bb.shape[:2])
        if bool(valid_bb.any()):
            bb_rmsd = vector_rmsd((input_bb - target_bb)[valid_bb])

    seq_masked_ok = float("nan")
    seq_in = prepared.get("seq_tokens_masked")
    if isinstance(seq_in, torch.Tensor) and seq_in.numel() == n:
        seq_masked_ok = float((seq_in.detach().cpu().long()[design] == MASK_TOKEN_ID).float().mean().item()) if bool(design.any()) else 1.0

    edge = edge_audit(prepared, mask, input_ca, target_ca)
    sample_id = sample.get("sample_id", sample.get("meta", {}).get("pdb_id", path.stem))
    row: Dict[str, Any] = {
        "split": split_name,
        "file": str(path),
        "sample_id": str(sample_id),
        "n_nodes": n,
        "n_masked_residues": int(mask.sum().item()),
        "preexisting_input_fields": bool(preexisting_input),
        "structure_input_mode": mode,
        "noise_std": float(noise_std),
        "ca_input_target_rmsd": vector_rmsd(input_ca[mask] - target_ca[mask]),
        "ca_input_target_mean_distance": float(residue_error.mean().item()),
        "ca_fraction_exact_1e-6": float((residue_error <= 1e-6).float().mean().item()),
        "ca_fraction_within_0p1A": float((residue_error <= 0.1).float().mean().item()),
        "ca_fraction_within_0p5A": float((residue_error <= 0.5).float().mean().item()),
        "ca_fraction_within_1A": float((residue_error <= 1.0).float().mean().item()),
        "ca_fraction_within_2A": float((residue_error <= 2.0).float().mean().item()),
        "bb_input_target_rmsd": bb_rmsd,
        "framework_ca_rmsd": vector_rmsd(input_ca[framework] - target_ca[framework]) if bool(framework.any()) else float("nan"),
        "framework_fraction_exact_1e-6": float((framework_error <= 1e-6).float().mean().item()) if framework_error.numel() else float("nan"),
        "seq_design_mask_fraction": seq_masked_ok,
        "plm_design_nonzero_fraction": masked_nonzero_fraction(prepared.get("node_plm_emb_masked"), design),
        "epitope_feat_design_nonzero_fraction": masked_nonzero_fraction(prepared.get("node_epitope_feat_masked"), design),
        "native_edge_fields_touching_design": 0,
        "has_node_epitope_distance": "node_epitope_distance" in sample,
        "has_node_epitope_contact_count": "node_epitope_contact_count" in sample,
        **edge,
    }

    native_flags = sample.get("edge_uses_native_geometry")
    native_touches = sample.get("edge_touches_design")
    if isinstance(native_flags, torch.Tensor) and isinstance(native_touches, torch.Tensor):
        if native_flags.numel() == native_touches.numel():
            row["native_edge_fields_touching_design"] = int(
                (native_flags.detach().cpu().bool() & native_touches.detach().cpu().bool()).sum().item()
            )
    return row


def summarize(rows: List[Dict[str, Any]], mode: str) -> Dict[str, Any]:
    summaries: Dict[str, Any] = {}
    for split in sorted({str(row["split"]) for row in rows}):
        subset = [row for row in rows if row["split"] == split]
        ca = [row["ca_input_target_rmsd"] for row in subset]
        within = [row["ca_fraction_within_0p1A"] for row in subset]
        exact = [row["ca_fraction_exact_1e-6"] for row in subset]
        preexisting_fraction = safe_mean(float(row["preexisting_input_fields"]) for row in subset)
        median_ca = safe_median(ca)

        if mode == "template_denoise" and preexisting_fraction < 1.0:
            verdict = "CONFIRMED: model inputs are generated from native target fields"
        elif median_ca <= 0.10:
            verdict = "HIGH RISK: realized CDR input is nearly identical to native target"
        elif median_ca <= 0.50:
            verdict = "WARNING: realized CDR input remains very close to native target"
        else:
            verdict = "No near-native leak detected by coordinate similarity alone; verify provenance"

        summaries[split] = {
            "n_samples": len(subset),
            "preexisting_input_fields_fraction": preexisting_fraction,
            "ca_input_target_rmsd_mean_A": safe_mean(ca),
            "ca_input_target_rmsd_median_A": median_ca,
            "ca_input_target_rmsd_p05_A": percentile(ca, 0.05),
            "ca_input_target_rmsd_p95_A": percentile(ca, 0.95),
            "mean_fraction_CDR_CA_within_0p1A": safe_mean(within),
            "mean_fraction_CDR_CA_exact": safe_mean(exact),
            "bb_input_target_rmsd_mean_A": safe_mean(row["bb_input_target_rmsd"] for row in subset),
            "framework_ca_rmsd_mean_A": safe_mean(row["framework_ca_rmsd"] for row in subset),
            "seq_design_mask_fraction_mean": safe_mean(row["seq_design_mask_fraction"] for row in subset),
            "plm_design_nonzero_fraction_mean": safe_mean(row["plm_design_nonzero_fraction"] for row in subset),
            "epitope_feat_design_nonzero_fraction_mean": safe_mean(row["epitope_feat_design_nonzero_fraction"] for row in subset),
            "edge_distance_mae_to_input_mean_A": safe_mean(row["edge_distance_mae_to_input"] for row in subset),
            "edge_distance_mae_to_target_mean_A": safe_mean(row["edge_distance_mae_to_target"] for row in subset),
            "samples_with_native_edge_fields_touching_design": sum(row["native_edge_fields_touching_design"] > 0 for row in subset),
            "verdict": verdict,
        }
    return summaries


def json_sanitize(value: Any):
    if isinstance(value, dict):
        return {str(k): json_sanitize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_sanitize(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", action="append", type=parse_split, required=True, help="NAME=/path/to/pt_dir; repeat for train/val/test")
    parser.add_argument("--prepare-module", type=Path, required=True, help="Path to the exact structure_inputs_v35.py/v36.py used by training")
    parser.add_argument("--structure-input-mode", choices=["template_denoise", "loop_linear"], default="template_denoise")
    parser.add_argument("--train-noise-std", type=float, default=0.03)
    parser.add_argument("--eval-noise-std", type=float, default=0.0)
    parser.add_argument("--edge-k", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-files-per-split", type=int, default=0, help="0 audits every .pt file")
    parser.add_argument("--output-dir", type=Path, default=Path("structure_input_leakage_audit"))
    args = parser.parse_args()

    prepare_module = args.prepare_module.expanduser().resolve()
    if not prepare_module.exists():
        parser.error(f"prepare module does not exist: {prepare_module}")
    prepare_function = load_prepare_function(prepare_module)

    rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []
    for split_name, root in args.split:
        files = sorted(root.rglob("*.pt")) if root.is_dir() else [root]
        if args.max_files_per_split > 0:
            files = files[: args.max_files_per_split]
        noise_std = selected_noise(split_name, args.train_noise_std, args.eval_noise_std)
        for index, path in enumerate(files):
            try:
                rows.append(
                    audit_one(
                        path=path,
                        split_name=split_name,
                        prepare_function=prepare_function,
                        mode=args.structure_input_mode,
                        noise_std=noise_std,
                        seed=args.seed + index,
                        edge_k=args.edge_k,
                    )
                )
            except Exception as exc:
                failures.append({"split": split_name, "file": str(path), "error": f"{type(exc).__name__}: {exc}"})

    if not rows:
        raise SystemExit(f"No samples were audited. Failures: {failures[:5]}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "per_sample_structure_input_audit.csv"
    json_path = args.output_dir / "structure_input_audit_summary.json"

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "configuration": {
            "prepare_module": str(prepare_module),
            "structure_input_mode": args.structure_input_mode,
            "train_noise_std": args.train_noise_std,
            "eval_noise_std": args.eval_noise_std,
            "edge_k": args.edge_k,
            "seed": args.seed,
        },
        "interpretation": {
            "confirmed_leak_rule": "template_denoise created input fields from samples that only contained native target fields",
            "near_native_high_risk_rule": "median design/CDR CA input-target RMSD <= 0.10 A",
            "important_caveat": "low RMSD is diagnostic only when coordinate provenance is native-derived; an independently selected template must be verified by manifest/provenance",
        },
        "splits": summarize(rows, args.structure_input_mode),
        "n_failures": len(failures),
        "failures": failures,
    }
    json_path.write_text(json.dumps(json_sanitize(report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(json_sanitize(report), ensure_ascii=False, indent=2))
    print(f"[OK] per-sample CSV: {csv_path.resolve()}")
    print(f"[OK] summary JSON: {json_path.resolve()}")


if __name__ == "__main__":
    main()
