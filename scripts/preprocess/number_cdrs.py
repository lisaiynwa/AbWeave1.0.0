#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Strict ANARCI numbering and FR/CDR annotation for paired SAbDab2 samples.

The input is the paired-Fv manifest produced by
``prepare_sabdab2_protein_dataset.py``.  This script never creates or changes
dataset splits.  It preserves the input ``split`` column, records ANARCI domain
offsets, and fails closed if held-out rows cannot be numbered.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")
VALID_SPLITS = frozenset({"train", "validation", "test"})
OUTPUT_NAMES = (
    "sabdab_numbered_regions_with_split.csv",
    "sabdab_numbered_regions.jsonl",
    "sabdab_numbering_quarantine.csv",
    "sabdab_numbered_regions_summary.json",
    "sabdab_numbering_audit.json",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Number the paired-Fv SAbDab2 manifest without changing its "
            "precomputed train/validation/test split."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input_csv", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--scheme", choices=("imgt", "chothia"), default="imgt")
    parser.add_argument("--split_col", default="split")
    parser.add_argument("--sample_id_col", default="sample_id")
    parser.add_argument("--heavy_seq_col", default="heavy_seq")
    parser.add_argument("--light_seq_col", default="light_seq")
    parser.add_argument("--min_heavy_len", type=int, default=70)
    parser.add_argument("--min_light_len", type=int, default=60)
    parser.add_argument(
        "--allow_x",
        action="store_true",
        help="Allow X in antibody input sequences. Canonical AA20 is safer.",
    )
    parser.add_argument(
        "--max_train_failure_fraction",
        type=float,
        default=0.01,
        help="Maximum tolerated numbering failure fraction in train.",
    )
    parser.add_argument(
        "--allow_eval_failures",
        action="store_true",
        help="Diagnostic only: do not fail when validation/test rows fail.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing outputs in out_dir.",
    )
    parser.add_argument("--progress_every", type=int, default=100)
    parser.add_argument("--inference_only", action="store_true", help="Allow a test-only custom inference manifest; do not require train/validation splits.")
    args = parser.parse_args()
    if not 0.0 <= args.max_train_failure_fraction <= 1.0:
        parser.error("--max_train_failure_fraction must be in [0, 1]")
    if args.min_heavy_len < 1 or args.min_light_len < 1:
        parser.error("minimum sequence lengths must be positive")
    if args.progress_every < 1:
        parser.error("--progress_every must be >= 1")
    return args


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return "" if text.lower() in {"", "nan", "none", "null", "na", "n/a"} else text


def normalize_sequence(value: Any) -> str:
    return re.sub(r"\s+", "", clean_text(value)).upper()


def normalize_split(value: Any) -> str:
    split = clean_text(value).lower()
    aliases = {
        "training": "train",
        "tr": "train",
        "val": "validation",
        "valid": "validation",
        "dev": "validation",
        "testing": "test",
        "te": "test",
    }
    return aliases.get(split, split)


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
    except (TypeError, ValueError):
        pass
    return value


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(jsonable(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_sequence(
    sequence: str,
    minimum_length: int,
    allow_x: bool,
    role: str,
) -> None:
    if len(sequence) < minimum_length:
        raise ValueError(
            f"{role.upper()}_TOO_SHORT:length={len(sequence)},min={minimum_length}"
        )
    allowed = AA20 | ({"X"} if allow_x else set())
    invalid = sorted(set(sequence) - allowed)
    if invalid:
        raise ValueError(
            f"{role.upper()}_NONCANONICAL_RESIDUES:{','.join(invalid)}"
        )


def numbering_position_to_str(
    position: Tuple[int, str],
    chain_role: str,
) -> str:
    number, insertion = position
    prefix = "H" if chain_role == "heavy" else "L"
    insertion = "" if insertion is None else str(insertion).strip()
    return f"{prefix}{int(number)}{insertion}"


def assign_region_imgt(chain_role: str, number: int) -> str:
    prefix = "H" if chain_role == "heavy" else "L"
    if 1 <= number <= 26:
        suffix = "FR1"
    elif 27 <= number <= 38:
        suffix = "CDR1"
    elif 39 <= number <= 55:
        suffix = "FR2"
    elif 56 <= number <= 65:
        suffix = "CDR2"
    elif 66 <= number <= 104:
        suffix = "FR3"
    elif 105 <= number <= 117:
        suffix = "CDR3"
    else:
        suffix = "FR4"
    return prefix + suffix


def assign_region_chothia(chain_role: str, number: int) -> str:
    if chain_role == "heavy":
        bounds = (
            (25, "HFR1"),
            (32, "HCDR1"),
            (52, "HFR2"),
            (56, "HCDR2"),
            (94, "HFR3"),
            (102, "HCDR3"),
        )
        fallback = "HFR4"
    else:
        bounds = (
            (23, "LFR1"),
            (34, "LCDR1"),
            (49, "LFR2"),
            (56, "LCDR2"),
            (88, "LFR3"),
            (97, "LCDR3"),
        )
        fallback = "LFR4"
    for upper, label in bounds:
        if number <= upper:
            return label
    return fallback


def assign_region(chain_role: str, number: int, scheme: str) -> str:
    if scheme == "imgt":
        return assign_region_imgt(chain_role, number)
    return assign_region_chothia(chain_role, number)


def import_anarci():
    try:
        from anarci import anarci
    except Exception as exc:
        raise SystemExit(
            "ANARCI is required. Activate the environment that contains ANARCI "
            "or install it before running this script. "
            f"Original error: {type(exc).__name__}: {exc}"
        ) from exc
    return anarci


def exact_subsequence_start(
    full_sequence: str,
    domain_sequence: str,
    reported_start: Optional[int],
) -> Tuple[int, str]:
    occurrences = [
        match.start()
        for match in re.finditer(re.escape(domain_sequence), full_sequence)
    ]
    if len(occurrences) == 1:
        return occurrences[0], "unique_exact_subsequence"
    if reported_start is not None:
        end = reported_start + len(domain_sequence)
        if (
            0 <= reported_start
            and end <= len(full_sequence)
            and full_sequence[reported_start:end] == domain_sequence
        ):
            return reported_start, "anarci_reported_start"
    if not occurrences:
        raise ValueError("ANARCI_NUMBERED_SEQUENCE_NOT_IN_INPUT")
    raise ValueError(
        "ANARCI_DOMAIN_START_AMBIGUOUS:"
        + ",".join(str(value) for value in occurrences[:20])
    )


def run_anarci_on_sequence(
    anarci_fn: Any,
    sequence: str,
    scheme: str,
    chain_role: str,
    query_name: str,
) -> Dict[str, Any]:
    try:
        numbering, alignment_details, _hit_tables = anarci_fn(
            [(query_name, sequence)],
            scheme=scheme,
            output=False,
            assign_germline=False,
        )
    except Exception as exc:
        raise ValueError(
            f"ANARCI_EXCEPTION:{type(exc).__name__}:{exc}"
        ) from exc

    if not numbering or numbering[0] is None or len(numbering[0]) == 0:
        raise ValueError("ANARCI_NO_DOMAIN")
    domains = numbering[0]
    if len(domains) != 1:
        raise ValueError(f"ANARCI_EXPECTED_ONE_DOMAIN:found={len(domains)}")
    domain = domains[0]
    if not domain or not domain[0]:
        raise ValueError("ANARCI_EMPTY_NUMBERING")

    chain_type = ""
    try:
        chain_type = clean_text(alignment_details[0][0]["chain_type"]).upper()
    except Exception:
        chain_type = ""
    allowed_chain_types = {"H"} if chain_role == "heavy" else {"K", "L"}
    if chain_type not in allowed_chain_types:
        raise ValueError(
            f"ANARCI_WRONG_CHAIN_TYPE:role={chain_role},type={chain_type or 'missing'}"
        )

    positions: List[Tuple[Tuple[int, str], str, str]] = []
    domain_sequence_parts: List[str] = []
    for position, amino_acid in domain[0]:
        amino_acid = clean_text(amino_acid).upper()
        if not amino_acid or amino_acid == "-":
            continue
        number = int(position[0])
        insertion = clean_text(position[1])
        position_tuple = (number, insertion)
        positions.append(
            (
                position_tuple,
                numbering_position_to_str(position_tuple, chain_role),
                amino_acid,
            )
        )
        domain_sequence_parts.append(amino_acid)
    domain_sequence = "".join(domain_sequence_parts)
    if not domain_sequence:
        raise ValueError("ANARCI_EMPTY_NUMBERED_SEQUENCE")

    reported_start: Optional[int]
    try:
        reported_start = int(domain[1])
    except Exception:
        reported_start = None
    domain_start, start_source = exact_subsequence_start(
        sequence, domain_sequence, reported_start
    )
    return {
        "chain_type": chain_type,
        "positions": positions,
        "domain_sequence": domain_sequence,
        "domain_start": domain_start,
        "domain_end_exclusive": domain_start + len(domain_sequence),
        "domain_start_source": start_source,
    }


def build_annotations(
    positions: Sequence[Tuple[Tuple[int, str], str, str]],
    chain_role: str,
    scheme: str,
) -> Dict[str, Any]:
    numbering_positions: List[str] = []
    region_labels: List[str] = []
    for (number, _insertion), position_string, _amino_acid in positions:
        numbering_positions.append(position_string)
        region_labels.append(assign_region(chain_role, int(number), scheme))

    cdr_mask = [int("CDR" in label) for label in region_labels]
    framework_mask = [int("FR" in label) for label in region_labels]
    region_spans: Dict[str, List[int]] = {}
    region_lengths = dict(Counter(region_labels))
    for index, label in enumerate(region_labels, start=1):
        if label not in region_spans:
            region_spans[label] = [index, index]
        else:
            region_spans[label][1] = index

    prefix = "H" if chain_role == "heavy" else "L"
    missing_cdrs = [
        f"{prefix}CDR{number}"
        for number in (1, 2, 3)
        if region_lengths.get(f"{prefix}CDR{number}", 0) == 0
    ]
    if missing_cdrs:
        raise ValueError("MISSING_NUMBERED_CDRS:" + ",".join(missing_cdrs))
    return {
        "numbering_positions": numbering_positions,
        "region_labels": region_labels,
        "region_spans": region_spans,
        "region_lengths": region_lengths,
        "cdr_mask": cdr_mask,
        "framework_mask": framework_mask,
        "design_mask": cdr_mask.copy(),
        "fixed_mask": framework_mask.copy(),
    }


def canonicalize_input_aliases(record: Dict[str, Any]) -> None:
    sample_id = clean_text(record.get("sample_id", record.get("INSTANCE", "")))
    pdb_id = clean_text(record.get("pdb_id", record.get("PDB_ID", ""))).lower()
    source_database = clean_text(
        record.get("source_database", record.get("source", "sabdab2"))
    ).lower() or "sabdab2"
    record["sample_id"] = sample_id
    record["entry"] = clean_text(record.get("entry", sample_id)) or sample_id
    record["pdb_id"] = pdb_id
    record["source"] = clean_text(record.get("source", source_database)) or source_database
    record["source_database"] = source_database
    record["heavy_len"] = len(normalize_sequence(record.get("heavy_seq", "")))
    record["light_len"] = len(normalize_sequence(record.get("light_seq", "")))
    if not clean_text(record.get("antigen_chains", "")):
        record["antigen_chains"] = clean_text(record.get("agchains", ""))
    record["structure_format"] = (
        "mmcif"
        if Path(clean_text(record.get("pdb_path", ""))).suffix.lower() in {".cif", ".mmcif"}
        else "pdb"
    )


def add_chain_annotations(
    record: Dict[str, Any],
    role: str,
    result: Dict[str, Any],
    annotation: Dict[str, Any],
) -> None:
    record[f"{role}_chain_type_from_anarci"] = result["chain_type"]
    record[f"{role}_numbered_sequence"] = result["domain_sequence"]
    record[f"{role}_domain_start"] = int(result["domain_start"])
    record[f"{role}_domain_start_1based"] = int(result["domain_start"]) + 1
    record[f"{role}_domain_end_exclusive"] = int(result["domain_end_exclusive"])
    record[f"{role}_domain_start_source"] = result["domain_start_source"]
    record[f"{role}_numbering_positions"] = json.dumps(
        annotation["numbering_positions"], ensure_ascii=False
    )
    record[f"{role}_region_labels"] = json.dumps(
        annotation["region_labels"], ensure_ascii=False
    )
    record[f"{role}_region_spans"] = json.dumps(
        annotation["region_spans"], ensure_ascii=False
    )
    record[f"{role}_region_lengths"] = json.dumps(
        annotation["region_lengths"], ensure_ascii=False
    )
    for mask_name in (
        "cdr_mask",
        "framework_mask",
        "design_mask",
        "fixed_mask",
    ):
        record[f"{role}_{mask_name}"] = json.dumps(
            annotation[mask_name], ensure_ascii=False
        )
    record[f"{role}_cdr_total_len"] = int(sum(annotation["cdr_mask"]))
    sequence_length = len(normalize_sequence(record[f"{role}_seq"]))
    record[f"{role}_numbered_coverage"] = (
        len(annotation["numbering_positions"]) / max(sequence_length, 1)
    )


def add_scalar_region_lengths(
    record: Dict[str, Any],
    heavy_annotation: Dict[str, Any],
    light_annotation: Dict[str, Any],
) -> None:
    for label in ("HFR1", "HCDR1", "HFR2", "HCDR2", "HFR3", "HCDR3", "HFR4"):
        record[label.lower() + "_len"] = int(
            heavy_annotation["region_lengths"].get(label, 0)
        )
    for label in ("LFR1", "LCDR1", "LFR2", "LCDR2", "LFR3", "LCDR3", "LFR4"):
        record[label.lower() + "_len"] = int(
            light_annotation["region_lengths"].get(label, 0)
        )


def process_record(
    source_record: Dict[str, Any],
    args: argparse.Namespace,
    anarci_fn: Any,
) -> Dict[str, Any]:
    record = dict(source_record)
    canonicalize_input_aliases(record)
    sample_id = clean_text(record.get(args.sample_id_col, record.get("sample_id", "")))
    if not sample_id:
        raise ValueError("MISSING_SAMPLE_ID")
    record["sample_id"] = sample_id
    split = normalize_split(record.get(args.split_col, ""))
    if split not in VALID_SPLITS:
        raise ValueError(f"INVALID_SPLIT:{split or 'missing'}")
    record["split"] = split
    for field in (
        "pdb_path",
        "rep_heavy_chain",
        "rep_light_chain",
        "antigen_chains",
    ):
        if not clean_text(record.get(field, "")):
            raise ValueError(f"MISSING_REQUIRED_VALUE:{field}")

    if "antibody_format" in record:
        antibody_format = clean_text(record.get("antibody_format")).lower()
        if antibody_format != "paired_fv":
            raise ValueError(f"NOT_PAIRED_FV:{antibody_format or 'missing'}")

    heavy_sequence = normalize_sequence(record.get(args.heavy_seq_col, ""))
    light_sequence = normalize_sequence(record.get(args.light_seq_col, ""))
    validate_sequence(
        heavy_sequence, args.min_heavy_len, args.allow_x, "heavy"
    )
    validate_sequence(
        light_sequence, args.min_light_len, args.allow_x, "light"
    )
    record["heavy_seq"] = heavy_sequence
    record["light_seq"] = light_sequence
    record["heavy_len"] = len(heavy_sequence)
    record["light_len"] = len(light_sequence)

    heavy_result = run_anarci_on_sequence(
        anarci_fn,
        heavy_sequence,
        args.scheme,
        "heavy",
        f"heavy:{sample_id}",
    )
    light_result = run_anarci_on_sequence(
        anarci_fn,
        light_sequence,
        args.scheme,
        "light",
        f"light:{sample_id}",
    )
    heavy_annotation = build_annotations(
        heavy_result["positions"], "heavy", args.scheme
    )
    light_annotation = build_annotations(
        light_result["positions"], "light", args.scheme
    )
    add_chain_annotations(record, "heavy", heavy_result, heavy_annotation)
    add_chain_annotations(record, "light", light_result, light_annotation)
    add_scalar_region_lengths(record, heavy_annotation, light_annotation)
    record["numbering_scheme"] = args.scheme
    record["regions_built"] = True
    record["numbering_qc_passed"] = True
    record["design_mask_definition"] = "all_six_cdrs"
    record["fixed_mask_definition"] = "numbered_framework_only"
    return record


def preferred_column_order(dataframe: pd.DataFrame) -> List[str]:
    preferred = [
        "sample_id",
        "entry",
        "pdb_id",
        "PDB_ID",
        "pdb_path",
        "structure_format",
        "source_database",
        "source",
        "split",
        "official_split",
        "component_id",
        "antibody_format",
        "heavy_seq",
        "light_seq",
        "antigen_seq_joined",
        "rep_heavy_chain",
        "rep_light_chain",
        "antigen_chains",
        "numbering_scheme",
        "regions_built",
        "numbering_qc_passed",
        "design_mask_definition",
        "fixed_mask_definition",
        "heavy_chain_type_from_anarci",
        "light_chain_type_from_anarci",
        "heavy_domain_start",
        "light_domain_start",
        "heavy_domain_start_1based",
        "light_domain_start_1based",
        "heavy_numbered_sequence",
        "light_numbered_sequence",
        "heavy_numbering_positions",
        "light_numbering_positions",
        "heavy_region_labels",
        "light_region_labels",
        "heavy_cdr_mask",
        "light_cdr_mask",
        "heavy_framework_mask",
        "light_framework_mask",
        "heavy_design_mask",
        "light_design_mask",
        "heavy_fixed_mask",
        "light_fixed_mask",
    ]
    return [column for column in preferred if column in dataframe.columns] + [
        column for column in dataframe.columns if column not in preferred
    ]


def summarize_lengths(dataframe: pd.DataFrame) -> Dict[str, Optional[float]]:
    result: Dict[str, Optional[float]] = {}
    for column in (
        "hcdr1_len",
        "hcdr2_len",
        "hcdr3_len",
        "lcdr1_len",
        "lcdr2_len",
        "lcdr3_len",
    ):
        result[f"mean_{column}"] = (
            float(dataframe[column].mean())
            if column in dataframe and len(dataframe) > 0
            else None
        )
    return result


def annotations_are_consistent(record: Mapping[str, Any], role: str) -> bool:
    fields = (
        "numbering_positions",
        "region_labels",
        "cdr_mask",
        "framework_mask",
        "design_mask",
        "fixed_mask",
    )
    try:
        lengths = {
            len(json.loads(clean_text(record[f"{role}_{field}"])))
            for field in fields
        }
        numbered_sequence_length = len(
            clean_text(record[f"{role}_numbered_sequence"])
        )
    except Exception:
        return False
    return (
        len(lengths) == 1
        and next(iter(lengths), 0) == numbered_sequence_length
        and numbered_sequence_length > 0
    )


def main() -> int:
    args = parse_args()
    args.input_csv = args.input_csv.resolve()
    args.out_dir = args.out_dir.resolve()
    if not args.input_csv.is_file():
        raise FileNotFoundError(args.input_csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    existing = [
        args.out_dir / name
        for name in OUTPUT_NAMES
        if (args.out_dir / name).exists()
    ]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing outputs. Use --overwrite after "
            f"checking: {[str(path) for path in existing]}"
        )

    dataframe = pd.read_csv(
        args.input_csv,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )
    required = {
        args.sample_id_col,
        args.split_col,
        args.heavy_seq_col,
        args.light_seq_col,
        "pdb_path",
        "rep_heavy_chain",
        "rep_light_chain",
        "antigen_chains",
    }
    missing = sorted(required - set(dataframe.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if dataframe.empty:
        raise ValueError("Input CSV is empty")
    sample_ids = dataframe[args.sample_id_col].map(clean_text)
    if (sample_ids == "").any():
        raise ValueError("Input contains missing sample_id values")
    if sample_ids.duplicated().any():
        examples = sample_ids[sample_ids.duplicated(False)].head(20).tolist()
        raise ValueError(f"Input sample_id is not unique; examples={examples}")

    normalized_splits = dataframe[args.split_col].map(normalize_split)
    invalid_splits = sorted(set(normalized_splits) - set(VALID_SPLITS))
    if invalid_splits:
        raise ValueError(f"Invalid input split values: {invalid_splits}")
    if args.inference_only and set(normalized_splits) != {"test"}:
        raise ValueError("--inference_only requires every row to have split=test")
    input_split_by_id = dict(zip(sample_ids, normalized_splits))
    input_split_counts = normalized_splits.value_counts().sort_index().to_dict()

    anarci_fn = import_anarci()
    output_records: List[Dict[str, Any]] = []
    failure_records: List[Dict[str, Any]] = []
    total = len(dataframe)
    for index, source_record in enumerate(
        dataframe.to_dict(orient="records"), start=1
    ):
        sample_id = clean_text(source_record.get(args.sample_id_col, ""))
        split = normalize_split(source_record.get(args.split_col, ""))
        try:
            output_records.append(process_record(source_record, args, anarci_fn))
        except Exception as exc:
            failure_records.append(
                {
                    "input_row_number": index + 1,
                    "sample_id": sample_id,
                    "split": split,
                    "pdb_id": clean_text(
                        source_record.get("pdb_id", source_record.get("PDB_ID", ""))
                    ).lower(),
                    "pdb_path": clean_text(source_record.get("pdb_path", "")),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
        if index % args.progress_every == 0 or index == total:
            print(
                f"[INFO] Numbered {index:,}/{total:,}; "
                f"passed={len(output_records):,}, failed={len(failure_records):,}",
                flush=True,
            )

    output_df = pd.DataFrame(output_records)
    if output_df.empty:
        raise RuntimeError("No rows passed numbering")
    output_df = output_df[preferred_column_order(output_df)]
    failure_columns = [
        "input_row_number",
        "sample_id",
        "split",
        "pdb_id",
        "pdb_path",
        "error_type",
        "error",
    ]
    failure_df = pd.DataFrame(failure_records, columns=failure_columns)

    output_path = args.out_dir / "sabdab_numbered_regions_with_split.csv"
    output_df.to_csv(output_path, index=False)
    failure_df.to_csv(
        args.out_dir / "sabdab_numbering_quarantine.csv", index=False
    )
    with (args.out_dir / "sabdab_numbered_regions.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for record in output_df.to_dict(orient="records"):
            handle.write(
                json.dumps(jsonable(record), ensure_ascii=False) + "\n"
            )

    output_ids = output_df["sample_id"].astype(str)
    split_unchanged = all(
        normalize_split(split) == input_split_by_id[sample_id]
        for sample_id, split in zip(output_ids, output_df["split"])
    )
    failure_counts = (
        failure_df["split"].value_counts().sort_index().to_dict()
        if not failure_df.empty
        else {}
    )
    n_train_input = int(input_split_counts.get("train", 0))
    n_train_fail = int(failure_counts.get("train", 0))
    train_failure_fraction = n_train_fail / max(n_train_input, 1)
    n_eval_fail = int(
        failure_counts.get("validation", 0) + failure_counts.get("test", 0)
    )
    split_accounting_complete = all(
        int(input_split_counts.get(split, 0))
        == int((output_df["split"] == split).sum())
        + int(failure_counts.get(split, 0))
        for split in VALID_SPLITS
    )
    annotation_consistency = all(
        annotations_are_consistent(record, role)
        for record in output_df.to_dict(orient="records")
        for role in ("heavy", "light")
    )
    checks = {
        "input_sample_ids_unique": not sample_ids.duplicated().any(),
        "output_sample_ids_unique": not output_ids.duplicated().any(),
        "input_splits_valid": not invalid_splits,
        "all_input_splits_nonempty": (
            int(input_split_counts.get("test", 0)) > 0
            if args.inference_only
            else all(int(input_split_counts.get(split, 0)) > 0 for split in VALID_SPLITS)
        ),
        "split_membership_unchanged": split_unchanged,
        "split_accounting_complete": split_accounting_complete,
        "annotation_array_lengths_consistent": annotation_consistency,
        "all_output_rows_numbering_qc_passed": bool(
            output_df["numbering_qc_passed"].map(
                lambda value: clean_text(value).lower() in {"true", "1"}
            ).all()
        ),
        "eval_numbering_failures_zero": (
            n_eval_fail == 0 or args.allow_eval_failures
        ),
        "train_failure_fraction_within_threshold": (
            train_failure_fraction <= args.max_train_failure_fraction
        ),
    }
    audit_passed = all(checks.values())
    audit = {
        "schema_version": "sabdab2_numbering_audit_v2",
        "audit_passed": audit_passed,
        "input_csv": str(args.input_csv),
        "input_sha256": file_sha256(args.input_csv),
        "authoritative_output": str(output_path),
        "split_source_column": args.split_col,
        "scheme": args.scheme,
        "inference_only": bool(args.inference_only),
        "n_input": int(len(dataframe)),
        "n_output": int(len(output_df)),
        "n_failed": int(len(failure_df)),
        "input_split_counts": input_split_counts,
        "output_split_counts": output_df["split"].value_counts().sort_index().to_dict(),
        "failure_split_counts": failure_counts,
        "train_failure_fraction": train_failure_fraction,
        "max_train_failure_fraction": args.max_train_failure_fraction,
        "checks": checks,
    }
    summary = {
        "schema_version": "sabdab2_numbered_regions_v2",
        "audit_passed": audit_passed,
        "n_input": int(len(dataframe)),
        "n_success": int(len(output_df)),
        "n_failed": int(len(failure_df)),
        "n_by_split": output_df["split"].value_counts().sort_index().to_dict(),
        "failure_reasons": dict(
            sorted(Counter(failure_df["error"]).items())
        ) if not failure_df.empty else {},
        **summarize_lengths(output_df),
    }
    write_json(args.out_dir / "sabdab_numbering_audit.json", audit)
    write_json(
        args.out_dir / "sabdab_numbered_regions_summary.json", summary
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[DONE] Authoritative numbered CSV: {output_path}")
    if not audit_passed:
        print(
            "[ERROR] Numbering audit failed; inspect "
            "sabdab_numbering_audit.json and sabdab_numbering_quarantine.csv",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
