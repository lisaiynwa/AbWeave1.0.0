#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Add label-safe, residue-level ESM-2 embeddings to XAbGen .pt samples.

Designable residues are replaced by ESM's mask token *before* the transformer is
run.  Therefore non-design context embeddings cannot attend to native CDR amino
acid identities.  Design-node embedding rows are additionally zeroed before
serialization.

Embeddings are cached by (model, sequence, design-mask pattern), deduplicated
across samples, stored on disk, and assembled back in exact node order.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch


@dataclass(frozen=True)
class ChainPlan:
    key: str
    sequence: str
    mask_positions: Tuple[int, ...]


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # older PyTorch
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


def normalize_bool_tensor(value: Any, length: int) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.bool).view(-1)
    if tensor.numel() != length:
        raise ValueError(f"mask length {tensor.numel()} != node length {length}")
    return tensor


def chain_plans_from_sample(
    sample: Mapping[str, Any], model_name: str
) -> Tuple[List[ChainPlan], List[Tuple[str, int]]]:
    aa = [str(x).strip().upper() or "X" for x in sample["node_aa_str"]]
    chains = [str(x) for x in sample["node_chain_id_str"]]
    if len(aa) != len(chains):
        raise ValueError("node_aa_str and node_chain_id_str lengths disagree")
    design = normalize_bool_tensor(sample["node_mask_design"], len(aa)).tolist()

    ordered_chains: List[str] = []
    seen = set()
    for chain in chains:
        if chain not in seen:
            seen.add(chain)
            ordered_chains.append(chain)
    # Each chain must occupy one contiguous node block.
    for chain in ordered_chains:
        indices = [i for i, value in enumerate(chains) if value == chain]
        if indices != list(range(min(indices), max(indices) + 1)):
            raise ValueError(f"chain {chain!r} is not contiguous in node order")

    plans: List[ChainPlan] = []
    node_plan: List[Tuple[str, int]] = [("", -1)] * len(aa)
    for chain in ordered_chains:
        node_indices = [i for i, value in enumerate(chains) if value == chain]
        sequence = "".join(aa[i] for i in node_indices)
        mask_positions = tuple(
            local_i for local_i, node_i in enumerate(node_indices) if design[node_i]
        )
        key_payload = (
            f"masked-esm-v3\0{model_name}\0{sequence}\0"
            + ",".join(str(i) for i in mask_positions)
        ).encode("utf-8")
        key = hashlib.sha256(key_payload).hexdigest()
        plans.append(ChainPlan(key, sequence, mask_positions))
        for local_i, node_i in enumerate(node_indices):
            node_plan[node_i] = (key, local_i)
    return plans, node_plan


def cache_path(cache_dir: Path, key: str) -> Path:
    return cache_dir / key[:2] / f"{key}.pt"


def cache_is_valid(
    path: Path, plan: ChainPlan, model_name: str, expected_dim: Optional[int] = None
) -> bool:
    if not path.is_file():
        return False
    try:
        payload = torch_load(path)
        embedding = payload["embedding"]
        return (
            payload.get("key") == plan.key
            and payload.get("model_name") == model_name
            and int(payload.get("length", -1)) == len(plan.sequence)
            and tuple(payload.get("mask_positions", [])) == plan.mask_positions
            and embedding.ndim == 2
            and embedding.shape[0] == len(plan.sequence)
            and (expected_dim is None or embedding.shape[1] == expected_dim)
            and torch.isfinite(embedding).all().item()
        )
    except Exception:
        return False


def load_model(model_name: str, device: str):
    try:
        import esm
    except Exception as exc:  # pragma: no cover - server dependency
        raise ImportError(
            "fair-esm is required when an embedding is absent from cache. "
            "Install with `pip install fair-esm`. "
            f"Original error: {exc}"
        ) from exc
    model, alphabet = esm.pretrained.load_model_and_alphabet(model_name)
    model.eval().to(device)
    return model, alphabet, alphabet.get_batch_converter(), int(model.num_layers)


@torch.no_grad()
def embed_short_batch(
    plans: Sequence[ChainPlan],
    model: torch.nn.Module,
    alphabet: Any,
    batch_converter: Any,
    layer: int,
    device: str,
) -> Dict[str, torch.Tensor]:
    items = [(plan.key, plan.sequence) for plan in plans]
    _, _, tokens = batch_converter(items)
    for batch_i, plan in enumerate(plans):
        if plan.mask_positions:
            indices = torch.tensor(plan.mask_positions, dtype=torch.long) + 1
            tokens[batch_i, indices] = int(alphabet.mask_idx)
    tokens = tokens.to(device)
    output = model(tokens, repr_layers=[layer], return_contacts=False)
    reps = output["representations"][layer]
    return {
        plan.key: reps[i, 1 : len(plan.sequence) + 1].detach().cpu()
        for i, plan in enumerate(plans)
    }


def windows(length: int, max_window: int, overlap: int) -> List[Tuple[int, int]]:
    if length <= max_window:
        return [(0, length)]
    step = max_window - overlap
    result = []
    start = 0
    while start < length:
        end = min(start + max_window, length)
        result.append((start, end))
        if end == length:
            break
        start += step
    return result


@torch.no_grad()
def embed_long_plan(
    plan: ChainPlan,
    model: torch.nn.Module,
    alphabet: Any,
    batch_converter: Any,
    layer: int,
    device: str,
    max_window: int,
    overlap: int,
) -> torch.Tensor:
    accumulated: Optional[torch.Tensor] = None
    counts = torch.zeros((len(plan.sequence), 1), dtype=torch.float32)
    mask_set = set(plan.mask_positions)
    for start, end in windows(len(plan.sequence), max_window, overlap):
        subsequence = plan.sequence[start:end]
        local_masks = tuple(i - start for i in mask_set if start <= i < end)
        subplan = ChainPlan(plan.key, subsequence, local_masks)
        rep = embed_short_batch(
            [subplan], model, alphabet, batch_converter, layer, device
        )[plan.key].float()
        if accumulated is None:
            accumulated = torch.zeros(
                (len(plan.sequence), rep.shape[1]), dtype=torch.float32
            )
        accumulated[start:end] += rep
        counts[start:end] += 1.0
    if accumulated is None or (counts == 0).any():
        raise RuntimeError(f"failed to cover long sequence {plan.key}")
    return accumulated / counts


def batching(
    plans: Sequence[ChainPlan], max_tokens_per_batch: int, max_window: int
) -> Iterable[List[ChainPlan]]:
    short = sorted(
        (plan for plan in plans if len(plan.sequence) <= max_window),
        key=lambda plan: len(plan.sequence),
    )
    batch: List[ChainPlan] = []
    max_len = 0
    for plan in short:
        candidate_max = max(max_len, len(plan.sequence) + 2)
        if batch and candidate_max * (len(batch) + 1) > max_tokens_per_batch:
            yield batch
            batch = []
            max_len = 0
        batch.append(plan)
        max_len = max(max_len, len(plan.sequence) + 2)
    if batch:
        yield batch


def save_cached_embedding(
    plan: ChainPlan,
    embedding: torch.Tensor,
    cache_dir: Path,
    model_name: str,
    dtype: torch.dtype,
) -> None:
    embedding = embedding.to(dtype=dtype)
    if plan.mask_positions:
        embedding[list(plan.mask_positions)] = 0
    payload = {
        "schema_version": "xabgen_esm_cache_v3",
        "key": plan.key,
        "model_name": model_name,
        "length": len(plan.sequence),
        "mask_positions": list(plan.mask_positions),
        "embedding": embedding.contiguous(),
    }
    atomic_torch_save(payload, cache_path(cache_dir, plan.key))


def prepare_output_root(input_dir: Path, output_dir: Path, overwrite: bool) -> None:
    if output_dir.resolve() == input_dir.resolve():
        return
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Use --overwrite or a new path."
        )
    for split in ["train", "val", "test"]:
        (output_dir / split).mkdir(parents=True, exist_ok=True)
    for name in ["dataset_summary.json", "index.csv"]:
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
                raise ValueError(f"index sample missing from ESM output: {sample_id}")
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, type=Path)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--output_dir", type=Path)
    output.add_argument("--in_place", action="store_true")
    parser.add_argument("--cache_dir", required=True, type=Path)
    parser.add_argument("--model_name", default="esm2_t33_650M_UR50D")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max_tokens_per_batch", type=int, default=4096)
    parser.add_argument("--max_window", type=int, default=1000)
    parser.add_argument("--window_overlap", type=int, default=128)
    parser.add_argument("--storage_dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.max_window <= 0 or args.max_window > 1022:
        raise ValueError("--max_window must be between 1 and 1022")
    if args.window_overlap < 0 or args.window_overlap >= args.max_window:
        raise ValueError("--window_overlap must be >=0 and < --max_window")
    output_dir = args.input_dir if args.in_place else args.output_dir
    assert output_dir is not None
    files = collect_pt_files(args.input_dir)
    if not files:
        raise FileNotFoundError(f"no train/val/test .pt files under {args.input_dir}")
    prepare_output_root(args.input_dir, output_dir, args.overwrite)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    unique_plans: Dict[str, ChainPlan] = {}
    sample_node_plans: Dict[str, List[Tuple[str, int]]] = {}
    sample_path_by_id: Dict[str, Tuple[str, Path]] = {}
    discovery_failures = []
    for split, path in files:
        try:
            sample = torch_load(path)
            sample_id = str(sample["sample_id"])
            if sample_id in sample_path_by_id:
                raise ValueError(f"duplicate sample_id across PT files: {sample_id}")
            plans, node_plan = chain_plans_from_sample(sample, args.model_name)
            for plan in plans:
                existing = unique_plans.get(plan.key)
                if existing is not None and existing != plan:
                    raise RuntimeError(f"SHA256 plan collision: {plan.key}")
                unique_plans[plan.key] = plan
            sample_node_plans[sample_id] = node_plan
            sample_path_by_id[sample_id] = (split, path)
        except Exception as exc:
            discovery_failures.append(
                {
                    "split": split, "path": str(path),
                    "error_type": type(exc).__name__, "error": str(exc),
                }
            )
    if discovery_failures:
        raise RuntimeError(
            f"{len(discovery_failures)} samples failed ESM plan discovery; "
            f"first={discovery_failures[0]}"
        )

    missing = [
        plan for plan in unique_plans.values()
        if not cache_is_valid(cache_path(args.cache_dir, plan.key), plan, args.model_name)
    ]
    model = alphabet = converter = layer = None
    storage_dtype = torch.float16 if args.storage_dtype == "float16" else torch.float32
    if missing:
        model, alphabet, converter, layer = load_model(args.model_name, args.device)
        completed = 0
        for batch in batching(missing, args.max_tokens_per_batch, args.max_window):
            embeddings = embed_short_batch(
                batch, model, alphabet, converter, layer, args.device
            )
            for plan in batch:
                save_cached_embedding(
                    plan, embeddings[plan.key], args.cache_dir,
                    args.model_name, storage_dtype,
                )
                completed += 1
            print(f"[INFO] Cached {completed}/{len(missing)} missing chain plans")
        for plan in (p for p in missing if len(p.sequence) > args.max_window):
            embedding = embed_long_plan(
                plan, model, alphabet, converter, layer, args.device,
                args.max_window, args.window_overlap,
            )
            save_cached_embedding(
                plan, embedding, args.cache_dir, args.model_name, storage_dtype
            )
            completed += 1
            print(f"[INFO] Cached {completed}/{len(missing)} missing chain plans")

    failures = []
    output_rows = []
    plm_dim: Optional[int] = None
    for sample_id, (split, input_path) in sample_path_by_id.items():
        try:
            sample = torch_load(input_path)
            node_plan = sample_node_plans[sample_id]
            cache_memory: Dict[str, torch.Tensor] = {}
            node_embeddings = []
            for key, local_index in node_plan:
                if key not in cache_memory:
                    plan = unique_plans[key]
                    path = cache_path(args.cache_dir, key)
                    if not cache_is_valid(path, plan, args.model_name, plm_dim):
                        raise ValueError(f"invalid ESM cache entry: {path}")
                    cache_memory[key] = torch_load(path)["embedding"]
                node_embeddings.append(cache_memory[key][local_index])
            embedding = torch.stack(node_embeddings, dim=0).contiguous()
            design = normalize_bool_tensor(sample["node_mask_design"], embedding.shape[0])
            embedding[design] = 0
            if not torch.isfinite(embedding).all():
                raise ValueError("non-finite ESM embedding")
            if bool(design.any()) and float(embedding[design].abs().max().item()) != 0.0:
                raise ValueError("design-node ESM rows are not exactly zero")
            plm_dim = int(embedding.shape[1])
            sample["node_plm_emb"] = embedding
            sample["node_plm_emb_masked"] = embedding.clone()
            sample.setdefault("meta", {})
            sample["meta"].update(
                {
                    "plm_model_name": args.model_name,
                    "plm_dim": plm_dim,
                    "plm_storage_dtype": args.storage_dtype,
                    "plm_input_policy": "design_tokens_masked_before_esm_and_rows_zeroed",
                    "plm_context_was_masked": True,
                    "plm_design_rows_zero": True,
                }
            )
            output_path = output_dir / split / input_path.name
            atomic_torch_save(sample, output_path)
            output_rows.append(
                {
                    "sample_id": sample_id,
                    "split": split,
                    "pt_path": str(output_path),
                    "n_nodes": embedding.shape[0],
                    "plm_dim": embedding.shape[1],
                    "n_design_rows_zeroed": int(design.sum()),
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

    with (output_dir / "esm2_feature_index.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fields = [
            "sample_id", "split", "pt_path", "n_nodes", "plm_dim",
            "n_design_rows_zeroed",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)
    with (output_dir / "esm2_feature_failures.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        fields = ["sample_id", "split", "path", "error_type", "error"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(failures)
    if not failures:
        rewrite_dataset_index(args.input_dir, output_dir, output_rows)

    summary = {
        "schema_version": "xabgen_esm2_feature_summary_v3",
        "input_dir": str(args.input_dir),
        "output_dir": str(output_dir),
        "model_name": args.model_name,
        "storage_dtype": args.storage_dtype,
        "n_input_samples": len(files),
        "n_success": len(output_rows),
        "n_failed": len(failures),
        "n_unique_masked_chain_plans": len(unique_plans),
        "n_cache_entries_created": len(missing),
        "plm_dim": plm_dim,
        "input_policy": "design_tokens_masked_before_esm_and_design_rows_zeroed",
        "audit_passed": len(failures) == 0 and len(output_rows) == len(files),
    }
    (output_dir / "esm2_feature_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["audit_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
