#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare a leakage-controlled human paired-antibody split from raw OAS files.

The script is intentionally limited to conventional VH-VL antibodies:
  * metadata Species must be human;
  * heavy locus must be IGH;
  * light locus must be IGK or IGL;
  * both chains must be productive, in-frame, stop-free, and composed of AA20;
  * all six CDRs and both variable domains must be present.

It supports both OAS schemas observed in the input collection:
  * 198 columns (includes additional NP/constant/ANARCI fields);
  * 180 columns (the same core paired-chain fields without 18 optional fields).

The default split unit is the joint paired-cluster signature:
  * (90%-identity VH cluster, 90%-identity VL cluster).

All records with the same joint signature are kept in one split. Donor,
paired-clonotype, VH-only-cluster, and VL-only-cluster overlap are reported as
audit statistics but are not merged into the default connected components.
Making donor/clonotype and approximate sequence clusters simultaneous hard
edges creates a percolating graph in large repertoire data and can collapse
almost the entire candidate pool into one component. The legacy maximally
strict behavior remains available through --split-mode strict_components.

SAbDab2 validation/test paired-Fv CSVs may be supplied. Their VH and VL
sequences are searched directly against OAS, without transitive clustering.
By default, an OAS pair is removed only when its VH and VL both match the same
held-out antibody. Single-chain similarities are retained as audit fields.

Production example (100k, 80/10/10):

  python prepare_oas_human_paired_split_v2.py \
    --oas-root /data/lis/xabgen_v2/dataset/oas_human \
    --out-dir /data/lis/xabgen_v2/dataset/oas_human_paired_v2 \
    --sabdab2-validation-csv \
      /data/lis/xabgen_v2/dataset/sabdab2_protein_v1/splits/validation_paired_fv.csv \
    --sabdab2-test-csv \
      /data/lis/xabgen_v2/dataset/sabdab2_protein_v1/splits/test_paired_fv.csv \
    --target-total 100000 \
    --train-fraction 0.80 \
    --validation-fraction 0.10 \
    --test-fraction 0.10 \
    --cluster-backend mmseqs \
    --cluster-identity 0.90 \
    --cluster-coverage 0.90 \
    --threads 32 \
    --seed 42

Dependencies:
  pandas >= 2.0
  numpy >= 1.24
  MMseqs2 in PATH for --cluster-backend mmseqs

Outputs:
  manifests/oas_human_paired_split.csv
  splits/train.csv
  splits/validation.csv
  splits/test.csv
  quarantine/heldout_overlap.csv
  audits/file_qc.csv
  audits/summary.json
  audits/leakage_audit.json
  clusters/heavy_cluster.tsv
  clusters/light_cluster.tsv
  heldout_search/heavy_matches.tsv
  heldout_search/light_matches.tsv
"""

from __future__ import annotations

import argparse
import ast
import csv
import gzip
import hashlib
import heapq
import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")
SPLITS = ("train", "validation", "test")
SEGMENTS = ("fwr1", "cdr1", "fwr2", "cdr2", "fwr3", "cdr3", "fwr4")


@dataclass(frozen=True)
class HeldoutPair:
    pair_id: str
    heavy_seq: str
    light_seq: str

CORE_COLUMNS = {
    "sequence_id_heavy",
    "sequence_id_light",
    "productive_heavy",
    "productive_light",
    "locus_heavy",
    "locus_light",
}

OPTIONAL_COLUMNS = {
    "stop_codon_heavy",
    "stop_codon_light",
    "vj_in_frame_heavy",
    "vj_in_frame_light",
    "v_frameshift_heavy",
    "v_frameshift_light",
    "complete_vdj_heavy",
    "complete_vdj_light",
    "sequence_alignment_aa_heavy",
    "sequence_alignment_aa_light",
    "v_call_heavy",
    "d_call_heavy",
    "j_call_heavy",
    "v_call_light",
    "j_call_light",
    "Isotype_heavy",
    "Isotype_light",
    "c_region_heavy",
    "c_region_light",
    "ANARCI_status_heavy",
    "ANARCI_status_light",
}

for _chain in ("heavy", "light"):
    for _segment in SEGMENTS:
        OPTIONAL_COLUMNS.add(f"{_segment}_aa_{_chain}")


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "null", "na", "n/a"}:
        return ""
    return text


def normalized_meta(value: Any) -> str:
    return re.sub(r"\s+", " ", clean_text(value)).strip()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def short_hash(value: str, length: int = 16) -> str:
    return sha256_text(value)[:length]


def deterministic_priority(seed: int, key: str) -> int:
    digest = hashlib.blake2b(
        f"{seed}|{key}".encode("utf-8"),
        digest_size=8,
        person=b"OASv2spl",
    ).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def priority_hex(seed: int, key: str) -> str:
    return f"{deterministic_priority(seed, key):016x}"


def json_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")


def parse_metadata_line(raw: str) -> Tuple[Dict[str, Any], str]:
    text = raw.lstrip("\ufeff").rstrip("\r\n")
    candidates: List[Tuple[str, str]] = [("raw_json", text)]

    try:
        parsed_row = next(csv.reader([text]))
        if len(parsed_row) == 1 and parsed_row[0] != text:
            candidates.append(("csv_escaped_json", parsed_row[0]))
    except csv.Error:
        pass

    errors: List[str] = []
    for mode, candidate in candidates:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, str):
                obj = json.loads(obj)
            if isinstance(obj, dict):
                return obj, mode
            errors.append(f"{mode}: decoded {type(obj).__name__}, expected dict")
        except Exception as exc:
            errors.append(f"{mode}: {type(exc).__name__}: {exc}")

    for mode, candidate in candidates:
        try:
            obj = ast.literal_eval(candidate)
            if isinstance(obj, dict):
                return obj, mode + "_python_literal"
        except Exception:
            continue

    raise ValueError(
        "Unable to parse OAS metadata line; "
        + "; ".join(errors)
        + f"; raw_prefix={text[:200]!r}"
    )


def read_metadata_and_header(path: Path) -> Tuple[Dict[str, Any], str, List[str]]:
    with gzip.open(
        path,
        "rt",
        encoding="utf-8-sig",
        errors="strict",
        newline="",
    ) as handle:
        metadata, mode = parse_metadata_line(handle.readline())
        header_line = handle.readline()
    if not header_line:
        raise ValueError("missing CSV header after metadata")
    columns = next(csv.reader([header_line]))
    if not columns or len(columns) != len(set(columns)):
        raise ValueError("empty or duplicate CSV column names")
    return metadata, mode, columns


def normalize_species(value: Any) -> str:
    text = normalized_meta(value).lower().replace("_", " ")
    if text in {"human", "homo sapiens", "h. sapiens"}:
        return "human"
    return text


def bool_series(series: pd.Series) -> pd.Series:
    normalized = series.fillna("").astype(str).str.strip().str.lower()
    true_values = {"true", "t", "1", "yes", "y"}
    false_values = {"false", "f", "0", "no", "n"}
    out = pd.Series(pd.NA, index=series.index, dtype="boolean")
    out.loc[normalized.isin(true_values)] = True
    out.loc[normalized.isin(false_values)] = False
    return out


def optional_bool(
    chunk: pd.DataFrame,
    column: str,
    *,
    missing_default: bool,
) -> pd.Series:
    if column not in chunk.columns:
        return pd.Series(missing_default, index=chunk.index, dtype="boolean")
    return bool_series(chunk[column])


def normalize_locus_series(series: pd.Series, chain: str) -> pd.Series:
    values = (
        series.fillna("")
        .astype(str)
        .str.upper()
        .str.strip()
        .str.replace(r"[^A-Z]", "", regex=True)
    )
    if chain == "heavy":
        return values.replace({"H": "IGH", "IGHV": "IGH"})
    return values.replace(
        {
            "K": "IGK",
            "KAPPA": "IGK",
            "IGKV": "IGK",
            "L": "IGL",
            "LAMBDA": "IGL",
            "IGLV": "IGL",
        }
    )


def clean_aa(value: Any) -> str:
    text = clean_text(value).upper()
    text = re.sub(r"[\s.\-]", "", text)
    return text


def clean_gene(value: Any) -> str:
    text = clean_text(value).upper().split(",")[0].strip()
    return text.split("*")[0]


def get_series(chunk: pd.DataFrame, column: str) -> pd.Series:
    if column in chunk.columns:
        return chunk[column]
    return pd.Series("", index=chunk.index, dtype=object)


def construct_chain_segments(
    chunk: pd.DataFrame,
    chain: str,
) -> Tuple[Dict[str, pd.Series], pd.Series]:
    segments: Dict[str, pd.Series] = {}
    for segment in SEGMENTS:
        column = f"{segment}_aa_{chain}"
        segments[segment] = get_series(chunk, column).map(clean_aa)

    segment_complete = pd.Series(True, index=chunk.index)
    for segment in SEGMENTS:
        segment_complete &= segments[segment].str.len().gt(0)

    reconstructed = pd.Series("", index=chunk.index, dtype=object)
    for segment in SEGMENTS:
        reconstructed = reconstructed + segments[segment]

    fallback_column = f"sequence_alignment_aa_{chain}"
    fallback = get_series(chunk, fallback_column).map(clean_aa)
    sequence = reconstructed.where(segment_complete, fallback)
    return segments, sequence


def all_aa20_series(series: pd.Series) -> pd.Series:
    return series.map(lambda seq: bool(seq) and set(seq).issubset(AA20))


def region_labels_json(segments: Mapping[str, str], chain_prefix: str) -> str:
    labels: List[str] = []
    for segment in SEGMENTS:
        label = f"{chain_prefix}{segment.upper()}"
        labels.extend([label] * len(segments[segment]))
    return json.dumps(labels, separators=(",", ":"))


def cdr_mask_json(segments: Mapping[str, str]) -> str:
    mask: List[int] = []
    for segment in SEGMENTS:
        value = 1 if segment.startswith("cdr") else 0
        mask.extend([value] * len(segments[segment]))
    return json.dumps(mask, separators=(",", ":"))


def metadata_fields(metadata: Mapping[str, Any], source_file: str) -> Dict[str, str]:
    lower = {str(k).strip().lower(): normalized_meta(v) for k, v in metadata.items()}
    run = lower.get("run") or Path(source_file).name.split("_")[0]
    link = lower.get("link", "")
    author = lower.get("author", "")
    subject = lower.get("subject", "")
    study_key = link or author or source_file
    study_id = "study_" + short_hash(study_key, 12)
    subject_missing = subject.lower() in {"", "unknown", "none", "na", "n/a"}
    subject_group = Path(source_file).stem if subject_missing else subject
    donor_group = f"{study_id}|{subject_group}"
    return {
        "run": run,
        "link": link,
        "author": author,
        "subject": subject,
        "study_id": study_id,
        "donor_group": donor_group,
        "disease": lower.get("disease", ""),
        "vaccine": lower.get("vaccine", ""),
        "bsource": lower.get("bsource", ""),
        "btype": lower.get("btype", ""),
        "longitudinal": lower.get("longitudinal", ""),
        "isotype_meta": lower.get("isotype", ""),
    }


@dataclass
class ReservoirItem:
    priority: int
    key: str
    record: Dict[str, Any]


class BoundedUniqueReservoir:
    """Keep the deterministic bottom-k unique keys without retaining all keys."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("reservoir capacity must be positive")
        self.capacity = int(capacity)
        self._heap: List[Tuple[int, str]] = []
        self._selected: Dict[str, ReservoirItem] = {}

    def add(self, key: str, priority: int, record: Dict[str, Any]) -> None:
        if key in self._selected:
            return
        item = ReservoirItem(priority=priority, key=key, record=record)
        if len(self._selected) < self.capacity:
            self._selected[key] = item
            heapq.heappush(self._heap, (-priority, key))
            return

        worst_priority = -self._heap[0][0]
        worst_key = self._heap[0][1]
        if (priority, key) >= (worst_priority, worst_key):
            return

        heapq.heappop(self._heap)
        del self._selected[worst_key]
        self._selected[key] = item
        heapq.heappush(self._heap, (-priority, key))

    def records(self) -> List[Dict[str, Any]]:
        items = sorted(self._selected.values(), key=lambda x: (x.priority, x.key))
        return [item.record for item in items]

    def __len__(self) -> int:
        return len(self._selected)


def add_reason(
    reasons: Counter,
    name: str,
    failure_mask: pd.Series,
) -> None:
    reasons[name] += int(failure_mask.fillna(True).sum())


def process_chunk(
    chunk: pd.DataFrame,
    metadata: Mapping[str, Any],
    source_file: str,
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, Any]], Counter]:
    reasons: Counter = Counter()
    n = len(chunk)
    if n == 0:
        return [], reasons

    h_segments, heavy_seq = construct_chain_segments(chunk, "heavy")
    l_segments, light_seq = construct_chain_segments(chunk, "light")

    productive_h = optional_bool(chunk, "productive_heavy", missing_default=False)
    productive_l = optional_bool(chunk, "productive_light", missing_default=False)
    stop_h = optional_bool(chunk, "stop_codon_heavy", missing_default=False)
    stop_l = optional_bool(chunk, "stop_codon_light", missing_default=False)
    frame_h = optional_bool(chunk, "vj_in_frame_heavy", missing_default=True)
    frame_l = optional_bool(chunk, "vj_in_frame_light", missing_default=True)
    frameshift_h = optional_bool(chunk, "v_frameshift_heavy", missing_default=False)
    frameshift_l = optional_bool(chunk, "v_frameshift_light", missing_default=False)

    locus_h = normalize_locus_series(get_series(chunk, "locus_heavy"), "heavy")
    locus_l = normalize_locus_series(get_series(chunk, "locus_light"), "light")

    cdr_complete = pd.Series(True, index=chunk.index)
    for segment in ("cdr1", "cdr2", "cdr3"):
        cdr_complete &= h_segments[segment].str.len().gt(0)
        cdr_complete &= l_segments[segment].str.len().gt(0)

    productive_ok = productive_h.eq(True) & productive_l.eq(True)
    stop_ok = stop_h.eq(False) & stop_l.eq(False)
    frame_ok = frame_h.eq(True) & frame_l.eq(True)
    frameshift_ok = frameshift_h.eq(False) & frameshift_l.eq(False)
    locus_ok = locus_h.eq("IGH") & locus_l.isin(["IGK", "IGL"])
    aa_ok = all_aa20_series(heavy_seq) & all_aa20_series(light_seq)
    length_ok = (
        heavy_seq.str.len().between(args.min_heavy_length, args.max_heavy_length)
        & light_seq.str.len().between(args.min_light_length, args.max_light_length)
    )
    cdr3_length_ok = (
        h_segments["cdr3"].str.len().between(args.min_hcdr3_length, args.max_hcdr3_length)
        & l_segments["cdr3"].str.len().between(args.min_lcdr3_length, args.max_lcdr3_length)
    )

    add_reason(reasons, "NOT_PRODUCTIVE_PAIR", ~productive_ok)
    add_reason(reasons, "STOP_CODON", ~stop_ok)
    add_reason(reasons, "NOT_VJ_IN_FRAME", ~frame_ok)
    add_reason(reasons, "V_FRAMESHIFT", ~frameshift_ok)
    add_reason(reasons, "INVALID_CHAIN_LOCUS", ~locus_ok)
    add_reason(reasons, "MISSING_ONE_OR_MORE_CDRS", ~cdr_complete)
    add_reason(reasons, "NON_AA20_OR_MISSING_SEQUENCE", ~aa_ok)
    add_reason(reasons, "VARIABLE_DOMAIN_LENGTH_OUT_OF_RANGE", ~length_ok)
    add_reason(reasons, "CDR3_LENGTH_OUT_OF_RANGE", ~cdr3_length_ok)

    keep = (
        productive_ok
        & stop_ok
        & frame_ok
        & frameshift_ok
        & locus_ok
        & cdr_complete
        & aa_ok
        & length_ok
        & cdr3_length_ok
    ).fillna(False)
    indices = chunk.index[keep].tolist()
    if not indices:
        return [], reasons

    meta = metadata_fields(metadata, source_file)
    output: List[Dict[str, Any]] = []
    for idx in indices:
        h_seq = heavy_seq.at[idx]
        l_seq = light_seq.at[idx]
        h_seg = {name: h_segments[name].at[idx] for name in SEGMENTS}
        l_seg = {name: l_segments[name].at[idx] for name in SEGMENTS}
        pair_hash = sha256_text(f"{h_seq}|{l_seq}")
        h_v = clean_gene(get_series(chunk, "v_call_heavy").at[idx])
        h_j = clean_gene(get_series(chunk, "j_call_heavy").at[idx])
        l_v = clean_gene(get_series(chunk, "v_call_light").at[idx])
        l_j = clean_gene(get_series(chunk, "j_call_light").at[idx])
        clonotype_key = "|".join(
            [
                h_v,
                h_j,
                h_seg["cdr3"],
                l_v,
                l_j,
                l_seg["cdr3"],
            ]
        )
        h3_len = len(h_seg["cdr3"])
        if h3_len <= args.hcdr3_short_max:
            h3_bin = "short"
        elif h3_len <= args.hcdr3_medium_max:
            h3_bin = "medium"
        else:
            h3_bin = "long"

        record: Dict[str, Any] = {
            "sample_id": f"oas_{pair_hash[:16]}",
            "source_database": "oas",
            "source_file": source_file,
            **meta,
            "sequence_id_heavy": clean_text(
                get_series(chunk, "sequence_id_heavy").at[idx]
            ),
            "sequence_id_light": clean_text(
                get_series(chunk, "sequence_id_light").at[idx]
            ),
            "locus_heavy": "IGH",
            "locus_light": locus_l.at[idx],
            "v_call_heavy": clean_text(get_series(chunk, "v_call_heavy").at[idx]),
            "d_call_heavy": clean_text(get_series(chunk, "d_call_heavy").at[idx]),
            "j_call_heavy": clean_text(get_series(chunk, "j_call_heavy").at[idx]),
            "v_call_light": clean_text(get_series(chunk, "v_call_light").at[idx]),
            "j_call_light": clean_text(get_series(chunk, "j_call_light").at[idx]),
            "heavy_seq_aa": h_seq,
            "light_seq_aa": l_seq,
            "heavy_seq": h_seq,
            "light_seq": l_seq,
            "heavy_len": len(h_seq),
            "light_len": len(l_seq),
            "hcdr3_len": h3_len,
            "lcdr3_len": len(l_seg["cdr3"]),
            "hcdr3_bin": h3_bin,
            "pair_hash": pair_hash,
            "heavy_hash": sha256_text(h_seq),
            "light_hash": sha256_text(l_seq),
            "clonotype_hash": sha256_text(clonotype_key),
            "sample_priority": priority_hex(args.seed, pair_hash),
        }
        for name in SEGMENTS:
            record[f"h{name}"] = h_seg[name]
            record[f"l{name}"] = l_seg[name]
        record["heavy_region_labels"] = region_labels_json(h_seg, "H")
        record["light_region_labels"] = region_labels_json(l_seg, "L")
        record["heavy_cdr_mask"] = cdr_mask_json(h_seg)
        record["light_cdr_mask"] = cdr_mask_json(l_seg)
        output.append(record)

    reasons["ACCEPTED_QC"] += len(output)
    reasons["ROWS_READ"] += n
    return output, reasons


def scan_oas(
    paths: Sequence[Path],
    args: argparse.Namespace,
    candidate_limit: int,
    per_file_cap: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    global_reservoir = BoundedUniqueReservoir(candidate_limit)
    file_audits: List[Dict[str, Any]] = []
    parse_modes: Counter = Counter()
    column_counts: Counter = Counter()
    total_reasons: Counter = Counter()

    for file_index, path in enumerate(paths, start=1):
        metadata, mode, columns = read_metadata_and_header(path)
        parse_modes[mode] += 1
        column_counts[len(columns)] += 1
        species = normalize_species(metadata.get("Species", metadata.get("species", "")))
        file_reasons: Counter = Counter()
        print(
            f"[SCAN {file_index:04d}/{len(paths):04d}] {path.name} "
            f"columns={len(columns)} species={species or 'MISSING'}",
            flush=True,
        )

        if species != "human":
            file_audits.append(
                {
                    "source_file": path.name,
                    "metadata_parse_mode": mode,
                    "n_columns": len(columns),
                    "species": species,
                    "status": "SKIPPED_NON_HUMAN",
                    "rows_read": 0,
                    "accepted_qc": 0,
                    "selected_per_file": 0,
                }
            )
            continue

        missing_core = sorted(CORE_COLUMNS - set(columns))
        segment_columns = {
            f"{segment}_aa_{chain}"
            for chain in ("heavy", "light")
            for segment in SEGMENTS
        }
        sequence_fallbacks = {
            "sequence_alignment_aa_heavy",
            "sequence_alignment_aa_light",
        }
        if missing_core:
            raise ValueError(f"{path}: missing required columns {missing_core}")
        if not (segment_columns.issubset(columns) or sequence_fallbacks.issubset(columns)):
            raise ValueError(
                f"{path}: requires all FWR/CDR AA segment columns or both "
                "sequence_alignment_aa columns"
            )

        usecols = sorted((CORE_COLUMNS | OPTIONAL_COLUMNS) & set(columns))
        per_file = BoundedUniqueReservoir(per_file_cap)
        row_limit_remaining = args.max_rows_per_file

        reader = pd.read_csv(
            path,
            compression="gzip",
            skiprows=1,
            usecols=usecols,
            dtype=str,
            chunksize=args.chunksize,
            low_memory=False,
            on_bad_lines="warn",
        )
        for chunk in reader:
            if row_limit_remaining > 0:
                chunk = chunk.iloc[:row_limit_remaining].copy()
                row_limit_remaining -= len(chunk)
            records, reasons = process_chunk(
                chunk=chunk,
                metadata=metadata,
                source_file=path.name,
                args=args,
            )
            file_reasons.update(reasons)
            for record in records:
                per_file.add(
                    key=record["pair_hash"],
                    priority=int(record["sample_priority"], 16),
                    record=record,
                )
            if args.max_rows_per_file > 0 and row_limit_remaining <= 0:
                break

        selected = per_file.records()
        for record in selected:
            global_reservoir.add(
                key=record["pair_hash"],
                priority=int(record["sample_priority"], 16),
                record=record,
            )

        total_reasons.update(file_reasons)
        file_audits.append(
            {
                "source_file": path.name,
                "metadata_parse_mode": mode,
                "n_columns": len(columns),
                "species": species,
                "status": "OK",
                "rows_read": int(file_reasons["ROWS_READ"]),
                "accepted_qc": int(file_reasons["ACCEPTED_QC"]),
                "selected_per_file": len(selected),
                **{
                    f"reject_{key.lower()}": int(value)
                    for key, value in sorted(file_reasons.items())
                    if key not in {"ROWS_READ", "ACCEPTED_QC"}
                },
            }
        )

    records = global_reservoir.records()
    candidates = pd.DataFrame(records)
    if candidates.empty:
        raise RuntimeError("No OAS pairs passed QC")
    candidates = candidates.drop_duplicates("pair_hash", keep="first").copy()

    if args.per_donor_cap > 0:
        candidates = (
            candidates.sort_values("sample_priority")
            .groupby("donor_group", sort=False, group_keys=False)
            .head(args.per_donor_cap)
            .reset_index(drop=True)
        )

    scan_summary = {
        "n_files": len(paths),
        "metadata_parse_modes": dict(parse_modes),
        "n_columns_distribution": {str(k): int(v) for k, v in sorted(column_counts.items())},
        "qc_reason_counts_nonexclusive": {
            key: int(value) for key, value in sorted(total_reasons.items())
        },
        "candidate_limit": candidate_limit,
        "per_file_cap": per_file_cap,
        "per_donor_cap": args.per_donor_cap,
        "n_candidates_after_global_dedup_and_caps": int(len(candidates)),
    }
    return candidates, pd.DataFrame(file_audits), scan_summary


def detect_sequence_column(df: pd.DataFrame, candidates: Sequence[str]) -> str:
    for column in candidates:
        if column in df.columns:
            return column
    raise ValueError(
        f"Could not find any sequence column from {list(candidates)}; "
        f"available={df.columns.tolist()}"
    )


def read_sabdab2_heldout_csvs(paths: Sequence[Path]) -> List[HeldoutPair]:
    pairs: List[HeldoutPair] = []
    for path in paths:
        df = pd.read_csv(path, dtype=str, low_memory=False).fillna("")
        if "antibody_format" in df.columns:
            df = df[df["antibody_format"].eq("paired_fv")].copy()
        h_col = detect_sequence_column(df, ["vh_seq", "heavy_seq", "heavy_seq_aa", "Hseq"])
        l_col = detect_sequence_column(df, ["vl_seq", "light_seq", "light_seq_aa", "Lseq"])
        id_col = "sample_id" if "sample_id" in df.columns else df.columns[0]
        for row_index, record in df.iterrows():
            sample_id = clean_text(record.get(id_col)) or short_hash(str(record), 12)
            h_seq = clean_aa(record.get(h_col))
            l_seq = clean_aa(record.get(l_col))
            if (
                h_seq
                and l_seq
                and set(h_seq).issubset(AA20)
                and set(l_seq).issubset(AA20)
            ):
                pair_id = (
                    "heldout_"
                    + short_hash(
                        f"{path.resolve()}|{row_index}|{sample_id}|{h_seq}|{l_seq}",
                        20,
                    )
                )
                pairs.append(HeldoutPair(pair_id, h_seq, l_seq))
    unique: Dict[Tuple[str, str], HeldoutPair] = {}
    for pair in pairs:
        unique.setdefault((pair.heavy_seq, pair.light_seq), pair)
    return list(unique.values())


def parse_fasta(path: Path) -> Iterator[Tuple[str, str]]:
    name = ""
    pieces: List[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name:
                    yield name, clean_aa("".join(pieces))
                name = line[1:].split()[0]
                pieces = []
            else:
                pieces.append(line)
        if name:
            yield name, clean_aa("".join(pieces))


def read_heldout_fasta(path: Path) -> List[HeldoutPair]:
    grouped: Dict[str, Dict[str, str]] = defaultdict(dict)
    for name, sequence in parse_fasta(path):
        upper = name.upper()
        if upper.endswith("|VH"):
            base = name[:-3]
            grouped[base]["heavy"] = sequence
        elif upper.endswith("|VL"):
            base = name[:-3]
            grouped[base]["light"] = sequence
        else:
            raise ValueError(
                f"Cannot infer VH/VL role from FASTA header {name!r}; "
                "use paired headers ending in |VH and |VL, or pass the "
                "paired SAbDab2 CSVs"
            )
    incomplete = sorted(
        base for base, chains in grouped.items()
        if not chains.get("heavy") or not chains.get("light")
    )
    if incomplete:
        raise ValueError(
            f"{len(incomplete)} held-out FASTA antibody IDs lack a VH/VL pair; "
            f"examples={incomplete[:5]}"
        )
    pairs = []
    for base, chains in sorted(grouped.items()):
        h_seq = clean_aa(chains["heavy"])
        l_seq = clean_aa(chains["light"])
        if (
            not h_seq
            or not l_seq
            or not set(h_seq).issubset(AA20)
            or not set(l_seq).issubset(AA20)
        ):
            raise ValueError(f"Invalid held-out AA sequence for FASTA pair {base!r}")
        pairs.append(
            HeldoutPair(
                "heldout_" + short_hash(f"{base}|{h_seq}|{l_seq}", 20),
                h_seq,
                l_seq,
            )
        )
    return pairs


def load_heldout(args: argparse.Namespace) -> List[HeldoutPair]:
    csv_paths = [
        Path(value)
        for value in (args.sabdab2_validation_csv, args.sabdab2_test_csv)
        if value
    ]
    if csv_paths:
        missing = [str(path) for path in csv_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing SAbDab2 held-out CSV(s): {missing}")
        return read_sabdab2_heldout_csvs(csv_paths)
    if args.heldout_antibody_fasta:
        path = Path(args.heldout_antibody_fasta)
        if not path.is_file():
            raise FileNotFoundError(path)
        return read_heldout_fasta(path)
    return []


def write_fasta(path: Path, records: Iterable[Tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for name, sequence in records:
            handle.write(f">{name}\n{sequence}\n")


def exact_cluster(
    records: Sequence[Tuple[str, str]],
    tsv_path: Path,
) -> Dict[str, str]:
    sequence_to_rep: Dict[str, str] = {}
    mapping: Dict[str, str] = {}
    rows: List[Tuple[str, str]] = []
    for name, sequence in records:
        rep = sequence_to_rep.setdefault(sequence, name)
        mapping[name] = rep
        rows.append((rep, name))
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    with tsv_path.open("w", encoding="utf-8") as handle:
        for rep, member in rows:
            handle.write(f"{rep}\t{member}\n")
    return mapping


def run_mmseqs_cluster(
    records: Sequence[Tuple[str, str]],
    name: str,
    cluster_dir: Path,
    args: argparse.Namespace,
) -> Dict[str, str]:
    mmseqs = shutil.which(args.mmseqs_bin)
    if mmseqs is None:
        raise FileNotFoundError(
            f"MMseqs2 executable {args.mmseqs_bin!r} not found. "
            "Install MMseqs2 or use --cluster-backend exact only for debugging."
        )

    fasta_path = cluster_dir / f"{name}.fasta"
    prefix = cluster_dir / name
    tmp_dir = cluster_dir / f"{name}_tmp"
    tsv_path = cluster_dir / f"{name}_cluster.tsv"
    write_fasta(fasta_path, records)

    command = [
        mmseqs,
        "easy-cluster",
        str(fasta_path),
        str(prefix),
        str(tmp_dir),
        "--min-seq-id",
        str(args.cluster_identity),
        "-c",
        str(args.cluster_coverage),
        "--cov-mode",
        "0",
        "--cluster-mode",
        "1",
        "--alignment-mode",
        "3",
        "--threads",
        str(args.threads),
    ]
    print("[MMSEQS]", " ".join(command), flush=True)
    subprocess.run(command, check=True)
    if not tsv_path.is_file():
        raise RuntimeError(f"MMseqs2 did not create expected file: {tsv_path}")

    mapping: Dict[str, str] = {}
    with tsv_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 2:
                mapping[fields[1]] = fields[0]
    missing = [name for name, _ in records if name not in mapping]
    if missing:
        raise RuntimeError(
            f"{len(missing)} sequences missing from {tsv_path}; "
            f"examples={missing[:5]}"
        )
    return mapping


def cluster_chain(
    candidates: pd.DataFrame,
    chain: str,
    cluster_dir: Path,
    args: argparse.Namespace,
) -> pd.Series:
    sequence_column = "heavy_seq" if chain == "heavy" else "light_seq"
    records = [
        (f"oas:{sample_id}", sequence)
        for sample_id, sequence in zip(
            candidates["sample_id"].astype(str),
            candidates[sequence_column].astype(str),
        )
    ]
    if args.cluster_backend == "mmseqs":
        mapping = run_mmseqs_cluster(records, chain, cluster_dir, args)
    else:
        mapping = exact_cluster(records, cluster_dir / f"{chain}_cluster.tsv")

    cluster_ids = pd.Series(
        [mapping[f"oas:{sample_id}"] for sample_id in candidates["sample_id"]],
        index=candidates.index,
        dtype=object,
    )
    return cluster_ids


def direct_exact_matches(
    candidates: pd.DataFrame,
    heldout: Sequence[HeldoutPair],
    chain: str,
    output_path: Path,
) -> List[set[str]]:
    sequence_column = "heavy_seq" if chain == "heavy" else "light_seq"
    heldout_by_sequence: Dict[str, set[str]] = defaultdict(set)
    for pair in heldout:
        sequence = pair.heavy_seq if chain == "heavy" else pair.light_seq
        heldout_by_sequence[sequence].add(pair.pair_id)

    matches: List[set[str]] = []
    rows: List[Tuple[str, str]] = []
    for sample_id, sequence in zip(
        candidates["sample_id"].astype(str),
        candidates[sequence_column].astype(str),
    ):
        pair_ids = set(heldout_by_sequence.get(sequence, set()))
        matches.append(pair_ids)
        for pair_id in sorted(pair_ids):
            rows.append((pair_id, sample_id))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for pair_id, sample_id in rows:
            handle.write(f"{pair_id}\toas:{sample_id}\n")
    return matches


def direct_mmseqs_matches(
    candidates: pd.DataFrame,
    heldout: Sequence[HeldoutPair],
    chain: str,
    search_dir: Path,
    args: argparse.Namespace,
) -> List[set[str]]:
    mmseqs = shutil.which(args.mmseqs_bin)
    if mmseqs is None:
        raise FileNotFoundError(
            f"MMseqs2 executable {args.mmseqs_bin!r} not found. "
            "Install MMseqs2 or use --cluster-backend exact only for debugging."
        )

    search_dir.mkdir(parents=True, exist_ok=True)
    query_path = search_dir / f"{chain}_heldout.fasta"
    target_path = search_dir / f"{chain}_oas.fasta"
    result_path = search_dir / f"{chain}_matches.tsv"
    tmp_dir = search_dir / f"{chain}_tmp"

    query_to_pairs: Dict[str, set[str]] = {}
    query_records: List[Tuple[str, str]] = []
    sequence_to_pairs: Dict[str, set[str]] = defaultdict(set)
    for pair in heldout:
        sequence = pair.heavy_seq if chain == "heavy" else pair.light_seq
        sequence_to_pairs[sequence].add(pair.pair_id)
    for index, (sequence, pair_ids) in enumerate(sorted(sequence_to_pairs.items())):
        query_id = f"q{index:08d}"
        query_to_pairs[query_id] = pair_ids
        query_records.append((query_id, sequence))
    target_records = [
        (f"oas:{sample_id}", sequence)
        for sample_id, sequence in zip(
            candidates["sample_id"].astype(str),
            candidates["heavy_seq" if chain == "heavy" else "light_seq"].astype(str),
        )
    ]
    write_fasta(query_path, query_records)
    write_fasta(target_path, target_records)

    if result_path.exists():
        result_path.unlink()
    command = [
        mmseqs,
        "easy-search",
        str(query_path),
        str(target_path),
        str(result_path),
        str(tmp_dir),
        "--min-seq-id",
        str(args.heldout_identity),
        "-c",
        str(args.heldout_coverage),
        "--cov-mode",
        "0",
        "--alignment-mode",
        "3",
        "--format-output",
        "query,target",
        "--max-seqs",
        str(len(candidates)),
        "--threads",
        str(args.threads),
    ]
    print("[MMSEQS HELDOUT]", " ".join(command), flush=True)
    subprocess.run(command, check=True)

    sample_to_index = {
        str(sample_id): index
        for index, sample_id in enumerate(candidates["sample_id"].astype(str))
    }
    matches: List[set[str]] = [set() for _ in range(len(candidates))]
    if result_path.is_file():
        with result_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 2:
                    continue
                query_id, target_id = fields[:2]
                sample_id = (
                    target_id[4:] if target_id.startswith("oas:") else target_id
                )
                index = sample_to_index.get(sample_id)
                pair_ids = query_to_pairs.get(query_id)
                if index is not None and pair_ids is not None:
                    matches[index].update(pair_ids)
    return matches


def direct_heldout_matches(
    candidates: pd.DataFrame,
    heldout: Sequence[HeldoutPair],
    chain: str,
    search_dir: Path,
    args: argparse.Namespace,
) -> List[set[str]]:
    if not heldout:
        return [set() for _ in range(len(candidates))]
    if args.cluster_backend == "mmseqs":
        return direct_mmseqs_matches(
            candidates, heldout, chain, search_dir, args
        )
    return direct_exact_matches(
        candidates,
        heldout,
        chain,
        search_dir / f"{chain}_matches.tsv",
    )


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def connect_on_key(uf: UnionFind, values: Sequence[str]) -> None:
    first: Dict[str, int] = {}
    for index, raw in enumerate(values):
        value = clean_text(raw)
        if not value:
            continue
        if value in first:
            uf.union(index, first[value])
        else:
            first[value] = index


def build_components(df: pd.DataFrame, split_mode: str) -> pd.DataFrame:
    work = df.reset_index(drop=True).copy()
    uf = UnionFind(len(work))
    work["pair_cluster_id"] = (
        work["heavy_cluster_id"].astype(str)
        + "|"
        + work["light_cluster_id"].astype(str)
    )
    if split_mode == "strict_components":
        # This legacy/maximally strict mode deliberately combines several
        # overlapping equivalence relations. On large OAS repertoires these
        # relations commonly percolate into a giant connected component.
        connect_on_key(uf, work["donor_group"].astype(str).tolist())
        connect_on_key(uf, work["clonotype_hash"].astype(str).tolist())
        connect_on_key(uf, work["heavy_cluster_id"].astype(str).tolist())
        connect_on_key(uf, work["light_cluster_id"].astype(str).tolist())
    elif split_mode == "pair_cluster_components":
        # The joint VH/VL signature is the leakage-safe unit. Do not add donor
        # or clonotype edges here: a donor contains many unrelated clonotypes,
        # while public clonotypes/approximate clusters recur across donors.
        # Combining those edges transitively creates a repertoire-wide giant
        # component even though individual joint pair clusters remain small.
        connect_on_key(uf, work["pair_cluster_id"].tolist())
    else:
        raise ValueError(f"unsupported split_mode={split_mode}")

    members: Dict[int, List[int]] = defaultdict(list)
    for index in range(len(work)):
        members[uf.find(index)].append(index)
    component_by_index: Dict[int, str] = {}
    for indices in members.values():
        member_ids = sorted(work.loc[indices, "sample_id"].astype(str).tolist())
        component_id = "cc_" + short_hash("|".join(member_ids), 16)
        for index in indices:
            component_by_index[index] = component_id
    work["component_id"] = [component_by_index[i] for i in range(len(work))]
    return work


def validate_fractions(args: argparse.Namespace) -> Dict[str, float]:
    fractions = {
        "train": args.train_fraction,
        "validation": args.validation_fraction,
        "test": args.test_fraction,
    }
    if any(value <= 0 for value in fractions.values()):
        raise ValueError("all split fractions must be positive")
    if not math.isclose(sum(fractions.values()), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"split fractions must sum to 1.0, got {fractions}")
    return fractions


def largest_remainder(total: int, weights: Mapping[str, float]) -> Dict[str, int]:
    raw = {key: total * value for key, value in weights.items()}
    result = {key: int(math.floor(value)) for key, value in raw.items()}
    remainder = total - sum(result.values())
    order = sorted(weights, key=lambda key: (-(raw[key] - result[key]), key))
    for key in order[:remainder]:
        result[key] += 1
    return result


def assign_components(
    df: pd.DataFrame,
    fractions: Mapping[str, float],
    seed: int,
) -> Dict[str, str]:
    strata = (
        df["locus_light"].astype(str)
        + "|"
        + df["hcdr3_bin"].astype(str)
    )
    work = df.assign(_stratum=strata)
    component_sizes = work.groupby("component_id").size().to_dict()
    component_strata: Dict[str, Dict[str, int]] = defaultdict(dict)
    for (component, stratum), count in (
        work.groupby(["component_id", "_stratum"]).size().items()
    ):
        component_strata[component][stratum] = int(count)
    global_strata = work["_stratum"].value_counts().to_dict()
    total = len(work)
    target_total = {split: total * fractions[split] for split in SPLITS}
    target_strata = {
        split: {
            stratum: count * fractions[split]
            for stratum, count in global_strata.items()
        }
        for split in SPLITS
    }
    current_total = {split: 0 for split in SPLITS}
    current_strata: Dict[str, Counter] = {split: Counter() for split in SPLITS}

    components = sorted(
        component_sizes,
        key=lambda component: (
            -component_sizes[component],
            priority_hex(seed, component),
        ),
    )
    assignment: Dict[str, str] = {}
    for component in components:
        size = component_sizes[component]
        comp_strata = component_strata[component]
        choices: List[Tuple[float, str]] = []
        for split in SPLITS:
            target = max(target_total[split], 1.0)
            old_size_cost = ((current_total[split] - target) / target) ** 2
            new_size_cost = ((current_total[split] + size - target) / target) ** 2
            delta = new_size_cost - old_size_cost
            overfill = max(
                0.0,
                (current_total[split] + size - target) / target,
            )
            delta += 20.0 * overfill * overfill

            stratum_delta = 0.0
            for stratum, count in comp_strata.items():
                stratum_target = max(target_strata[split][stratum], 1.0)
                old_value = current_strata[split][stratum]
                old_cost = ((old_value - stratum_target) / stratum_target) ** 2
                new_cost = (
                    (old_value + count - stratum_target) / stratum_target
                ) ** 2
                stratum_delta += new_cost - old_cost
            delta += 0.02 * stratum_delta
            tie = deterministic_priority(seed, f"{component}|{split}") / 2**64
            choices.append((delta + 1e-12 * tie, split))

        _, chosen = min(choices)
        assignment[component] = chosen
        current_total[chosen] += size
        current_strata[chosen].update(comp_strata)
    return assignment


def stratified_bottom_k(
    frame: pd.DataFrame,
    target: int,
    global_stratum_weights: Mapping[str, float],
) -> pd.DataFrame:
    if target >= len(frame):
        return frame.copy()
    work = frame.copy()
    work["_stratum"] = (
        work["locus_light"].astype(str)
        + "|"
        + work["hcdr3_bin"].astype(str)
    )
    quotas = largest_remainder(target, global_stratum_weights)
    selected_indices: List[int] = []
    for stratum, quota in quotas.items():
        if quota <= 0:
            continue
        subset = (
            work[work["_stratum"].eq(stratum)]
            .sort_values(["sample_priority", "sample_id"])
            .head(quota)
        )
        selected_indices.extend(subset.index.tolist())

    selected_set = set(selected_indices)
    shortfall = target - len(selected_set)
    if shortfall > 0:
        fill = (
            work[~work.index.isin(selected_set)]
            .sort_values(["sample_priority", "sample_id"])
            .head(shortfall)
        )
        selected_indices.extend(fill.index.tolist())
    result = work.loc[selected_indices].drop(columns="_stratum")
    if len(result) != target:
        raise RuntimeError(
            f"stratified sampling requested {target}, produced {len(result)}"
        )
    return result


def pairwise_intersections(df: pd.DataFrame, key: str) -> Dict[str, int]:
    sets = {
        split: set(
            df.loc[df["split"].eq(split), key]
            .fillna("")
            .astype(str)
            .loc[lambda values: values.ne("")]
        )
        for split in SPLITS
    }
    return {
        "train__validation": len(sets["train"] & sets["validation"]),
        "train__test": len(sets["train"] & sets["test"]),
        "validation__test": len(sets["validation"] & sets["test"]),
    }


def leakage_audit(
    final: pd.DataFrame,
    split_mode: str,
    heldout_enabled: bool,
    heldout_policy: str,
) -> Dict[str, Any]:
    keys = [
        "pair_hash",
        "donor_group",
        "clonotype_hash",
        "component_id",
        "heavy_cluster_id",
        "light_cluster_id",
        "pair_cluster_id",
    ]
    intersections = {
        key: pairwise_intersections(final, key)
        for key in keys
    }
    hard_keys = ["pair_hash", "component_id"]
    if split_mode == "strict_components":
        hard_keys.extend(
            [
                "donor_group",
                "clonotype_hash",
                "heavy_cluster_id",
                "light_cluster_id",
                "pair_cluster_id",
            ]
        )
    elif split_mode == "pair_cluster_components":
        hard_keys.append("pair_cluster_id")
    internal_pass = all(
        count == 0
        for key in hard_keys
        for count in intersections[key].values()
    )
    heldout_rows = int(
        final.get("heldout_policy_overlap", False).astype(bool).sum()
    ) if heldout_enabled else 0
    return {
        "split_mode": split_mode,
        "hard_keys": hard_keys,
        "audit_only_keys": [
            key for key in keys
            if key not in hard_keys
        ],
        "single_chain_purge_enabled": split_mode == "strict_components",
        "pairwise_intersections": intersections,
        "internal_leakage_passed": internal_pass,
        "heldout_decontamination_enabled": heldout_enabled,
        "heldout_policy": heldout_policy,
        "heldout_overlap_rows_remaining": heldout_rows,
        "heldout_leakage_passed": (heldout_rows == 0) if heldout_enabled else None,
        "passed": internal_pass and (heldout_rows == 0),
    }


def split_and_select(
    candidates: pd.DataFrame,
    args: argparse.Namespace,
    fractions: Mapping[str, float],
    diagnostic_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    components = build_components(candidates, args.split_mode)
    if diagnostic_dir is not None:
        candidate_dir = diagnostic_dir.parent / "manifests"
        candidate_dir.mkdir(parents=True, exist_ok=True)

        candidate_path = (
          candidate_dir / "oas_human_paired_candidates.csv.gz"
        )
        components.to_csv(
        candidate_path,
        index=False,
        compression="gzip",
        )
        print(
            f"[CHECKPOINT] Pre-final candidate manifest: "
            f"{candidate_path} ({len(components)} rows)"
        )
    
    component_sizes = components.groupby("component_id").size().sort_values(ascending=False)
    if diagnostic_dir is not None:
        diagnostic_dir.mkdir(parents=True, exist_ok=True)
        component_sizes.rename("n").reset_index().to_csv(
            diagnostic_dir / "component_sizes.csv",
            index=False,
        )
        top_component_ids = component_sizes.head(20).index
        diagnostic_columns = [
            "component_id",
            "sample_id",
            "source_file",
            "donor_group",
            "clonotype_hash",
            "heavy_cluster_id",
            "light_cluster_id",
            "pair_cluster_id",
        ]
        components[
            components["component_id"].isin(top_component_ids)
        ][diagnostic_columns].to_csv(
            diagnostic_dir / "largest_component_members.csv",
            index=False,
        )
    largest_size = int(component_sizes.iloc[0])
    largest_fraction = float(largest_size / len(components))
    if largest_fraction > args.max_component_fraction:
        if args.split_mode == "strict_components":
            guidance = (
                "Use --split-mode pair_cluster_components. Raising the "
                "identity threshold does not reliably fix transitive "
                "donor/clonotype/cluster percolation."
            )
        else:
            guidance = (
                "In pair_cluster_components mode this indicates an unexpectedly "
                "large joint (VH cluster, VL cluster). Inspect "
                "largest_component_members.csv and the MMseqs cluster maps."
            )
        raise RuntimeError(
            "Largest connected component is too large for a reliable split: "
            f"{largest_size}/{len(components)}={largest_fraction:.3f} > "
            f"{args.max_component_fraction:.3f}. Inspect cluster/donor composition. "
            f"First inspect largest_component_members.csv. {guidance}"
        )

    assignment = assign_components(components, fractions, args.seed)
    components["split"] = components["component_id"].map(assignment)
    assigned_counts = components["split"].value_counts().to_dict()

    if args.target_total > 0:
        requested = largest_remainder(args.target_total, fractions)
        insufficient = {
            split: {
                "available": int(assigned_counts.get(split, 0)),
                "requested": requested[split],
            }
            for split in SPLITS
            if int(assigned_counts.get(split, 0)) < requested[split]
        }
        if insufficient:
            raise RuntimeError(
                f"Not enough assigned candidates for exact target splits: {insufficient}. "
                "Increase --candidate-multiplier or inspect giant components."
            )

        stratum_counts = (
            components["locus_light"].astype(str)
            + "|"
            + components["hcdr3_bin"].astype(str)
        ).value_counts()
        global_weights = {
            key: float(value / stratum_counts.sum())
            for key, value in stratum_counts.items()
        }
        selected = []
        for split in SPLITS:
            part = components[components["split"].eq(split)].copy()
            selected.append(
                stratified_bottom_k(part, requested[split], global_weights)
            )
        final = pd.concat(selected, ignore_index=True)
    else:
        requested = {
            split: int(assigned_counts.get(split, 0))
            for split in SPLITS
        }
        final = components.copy()

    final["clone_size_in_split"] = (
        final.groupby(["split", "clonotype_hash"])["sample_id"]
        .transform("size")
        .astype(int)
    )
    # Backward-compatible alias. It is intentionally split-local so a training
    # row never encodes how often the clonotype occurred in validation/test.
    final["clone_size_in_final"] = final["clone_size_in_split"]
    final["clone_weight"] = 1.0 / final["clone_size_in_split"].clip(lower=1)
    final["source_file_size_in_final"] = (
        final.groupby("source_file")["sample_id"].transform("size").astype(int)
    )
    final = final.sort_values(
        ["split", "sample_priority", "sample_id"]
    ).reset_index(drop=True)

    component_summary = {
        "grouping_policy": (
            "joint_pair_cluster_only"
            if args.split_mode == "pair_cluster_components"
            else "donor_clonotype_and_single_chain_clusters"
        ),
        "n_components": int(len(component_sizes)),
        "n_pair_clusters": int(components["pair_cluster_id"].nunique()),
        "largest_pair_cluster_size": int(
            components.groupby("pair_cluster_id").size().max()
        ),
        "largest_component_size": largest_size,
        "largest_component_fraction": largest_fraction,
        "component_size_p50": float(component_sizes.quantile(0.50)),
        "component_size_p90": float(component_sizes.quantile(0.90)),
        "component_size_p99": float(component_sizes.quantile(0.99)),
        "assigned_candidate_counts": {
            split: int(assigned_counts.get(split, 0)) for split in SPLITS
        },
        "requested_final_counts": requested,
    }
    return final, component_summary


def write_outputs(
    final: pd.DataFrame,
    heldout_overlap: pd.DataFrame,
    file_qc: pd.DataFrame,
    summary: Dict[str, Any],
    audit: Dict[str, Any],
    out_dir: Path,
) -> None:
    manifest_dir = out_dir / "manifests"
    split_dir = out_dir / "splits"
    quarantine_dir = out_dir / "quarantine"
    audit_dir = out_dir / "audits"
    fasta_dir = out_dir / "fastas"
    for directory in (
        manifest_dir,
        split_dir,
        quarantine_dir,
        audit_dir,
        fasta_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    final.to_csv(manifest_dir / "oas_human_paired_split.csv", index=False)
    for split in SPLITS:
        part = final[final["split"].eq(split)].copy()
        part.to_csv(split_dir / f"{split}.csv", index=False)
        write_fasta(
            fasta_dir / f"{split}_paired_domains.fasta",
            (
                record
                for row in part.itertuples()
                for record in (
                    (f"{row.sample_id}|VH", row.heavy_seq),
                    (f"{row.sample_id}|VL", row.light_seq),
                )
            ),
        )

    heldout_overlap.to_csv(
        quarantine_dir / "heldout_overlap.csv",
        index=False,
    )
    file_qc.to_csv(audit_dir / "file_qc.csv", index=False)
    json_dump(audit_dir / "summary.json", summary)
    json_dump(audit_dir / "leakage_audit.json", audit)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare leakage-controlled human paired OAS splits.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--oas-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--glob-pattern", default="*.csv.gz")
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--target-total", type=int, default=100_000)
    parser.add_argument("--candidate-multiplier", type=float, default=2.5)
    parser.add_argument(
        "--per-file-cap",
        type=int,
        default=0,
        help="0 chooses an automatic data-unit cap",
    )
    parser.add_argument(
        "--per-donor-cap",
        type=int,
        default=5_000,
        help="0 disables the donor cap",
    )
    parser.add_argument("--max-files", type=int, default=0)
    parser.add_argument("--max-rows-per-file", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-fraction", type=float, default=0.80)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--test-fraction", type=float, default=0.10)

    parser.add_argument("--min-heavy-length", type=int, default=90)
    parser.add_argument("--max-heavy-length", type=int, default=140)
    parser.add_argument("--min-light-length", type=int, default=85)
    parser.add_argument("--max-light-length", type=int, default=130)
    parser.add_argument("--min-hcdr3-length", type=int, default=8)
    parser.add_argument("--max-hcdr3-length", type=int, default=24)
    parser.add_argument("--min-lcdr3-length", type=int, default=3)
    parser.add_argument("--max-lcdr3-length", type=int, default=20)
    parser.add_argument("--hcdr3-short-max", type=int, default=12)
    parser.add_argument("--hcdr3-medium-max", type=int, default=17)

    parser.add_argument(
        "--cluster-backend",
        choices=["mmseqs", "exact"],
        default="mmseqs",
    )
    parser.add_argument("--mmseqs-bin", default="mmseqs")
    parser.add_argument("--cluster-identity", type=float, default=0.90)
    parser.add_argument("--cluster-coverage", type=float, default=0.90)
    parser.add_argument(
        "--heldout-identity",
        type=float,
        default=0.95,
        help="Direct per-chain identity threshold for SAbDab2 decontamination",
    )
    parser.add_argument(
        "--heldout-coverage",
        type=float,
        default=0.90,
        help="Direct bidirectional per-chain coverage for held-out matching",
    )
    parser.add_argument(
        "--heldout-policy",
        choices=["paired_same", "paired_any", "either_chain"],
        default="paired_same",
        help=(
            "paired_same removes only VH+VL matches to the same held-out pair; "
            "paired_any requires both chains but permits different held-out pairs; "
            "either_chain reproduces the overly strict legacy behavior"
        ),
    )
    parser.add_argument("--threads", type=int, default=max(1, os.cpu_count() or 1))
    parser.add_argument(
        "--split-mode",
        choices=["strict_components", "pair_cluster_components"],
        default="pair_cluster_components",
        help=(
            "pair_cluster_components (recommended) keeps each joint "
            "(VH cluster, VL cluster) signature in one split and audits donor, "
            "clonotype, and single-chain overlap; strict_components also makes "
            "all of those relations hard edges and may form a giant component"
        ),
    )
    parser.add_argument("--max-component-fraction", type=float, default=0.25)

    parser.add_argument("--sabdab2-validation-csv")
    parser.add_argument("--sabdab2-test-csv")
    parser.add_argument("--heldout-antibody-fasta")
    return parser


def validate_args(args: argparse.Namespace) -> Dict[str, float]:
    fractions = validate_fractions(args)
    if args.target_total <= 0:
        raise ValueError(
            "--target-total must be positive in this bounded-memory raw OAS workflow"
        )
    if args.candidate_multiplier <= 1.0:
        raise ValueError("--candidate-multiplier must be > 1")
    if not 0.0 < args.cluster_identity <= 1.0:
        raise ValueError("--cluster-identity must be in (0, 1]")
    if not 0.0 < args.cluster_coverage <= 1.0:
        raise ValueError("--cluster-coverage must be in (0, 1]")
    if not 0.0 < args.heldout_identity <= 1.0:
        raise ValueError("--heldout-identity must be in (0, 1]")
    if not 0.0 < args.heldout_coverage <= 1.0:
        raise ValueError("--heldout-coverage must be in (0, 1]")
    if not 0.0 < args.max_component_fraction < 1.0:
        raise ValueError("--max-component-fraction must be in (0, 1)")
    if bool(args.sabdab2_validation_csv) != bool(args.sabdab2_test_csv):
        raise ValueError(
            "pass both --sabdab2-validation-csv and --sabdab2-test-csv"
        )
    if (
        args.heldout_antibody_fasta
        and (args.sabdab2_validation_csv or args.sabdab2_test_csv)
    ):
        raise ValueError(
            "use either paired SAbDab2 CSVs or --heldout-antibody-fasta, not both"
        )
    return fractions


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    fractions = validate_args(args)
    oas_root = Path(args.oas_root).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    if not oas_root.is_dir():
        raise FileNotFoundError(oas_root)

    paths = sorted(oas_root.glob(args.glob_pattern))
    if args.max_files > 0:
        paths = paths[: args.max_files]
    if not paths:
        raise FileNotFoundError(
            f"No files matched {args.glob_pattern!r} under {oas_root}"
        )

    candidate_limit = int(math.ceil(args.target_total * args.candidate_multiplier))
    if args.per_file_cap > 0:
        per_file_cap = args.per_file_cap
    else:
        per_file_cap = max(
            200,
            int(math.ceil(candidate_limit / len(paths) * 2.0)),
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    cluster_dir = out_dir / "clusters"
    cluster_dir.mkdir(parents=True, exist_ok=True)

    candidates, file_qc, scan_summary = scan_oas(
        paths=paths,
        args=args,
        candidate_limit=candidate_limit,
        per_file_cap=per_file_cap,
    )
    checkpoint_audit_dir = out_dir / "audits"
    checkpoint_audit_dir.mkdir(parents=True, exist_ok=True)
    file_qc.to_csv(checkpoint_audit_dir / "file_qc.csv", index=False)
    json_dump(checkpoint_audit_dir / "scan_checkpoint.json", scan_summary)
    if len(candidates) < args.target_total:
        raise RuntimeError(
            f"Only {len(candidates)} unique capped candidates remain, fewer than "
            f"--target-total={args.target_total}. Increase --per-file-cap, "
            "--per-donor-cap, or inspect audits."
        )

    heldout_pairs = load_heldout(args)
    heldout_enabled = bool(heldout_pairs)
    if not heldout_enabled:
        print(
            "[WARNING] No SAbDab2 validation/test blacklist was supplied; "
            "cross-dataset decontamination is disabled.",
            file=sys.stderr,
        )

    candidates["heavy_cluster_id"] = cluster_chain(
        candidates,
        "heavy",
        cluster_dir,
        args,
    )
    candidates["light_cluster_id"] = cluster_chain(
        candidates,
        "light",
        cluster_dir,
        args,
    )

    heldout_search_dir = out_dir / "heldout_search"
    heavy_matches = direct_heldout_matches(
        candidates, heldout_pairs, "heavy", heldout_search_dir, args
    )
    light_matches = direct_heldout_matches(
        candidates, heldout_pairs, "light", heldout_search_dir, args
    )
    candidates["heldout_heavy_match_count"] = [len(value) for value in heavy_matches]
    candidates["heldout_light_match_count"] = [len(value) for value in light_matches]
    candidates["heldout_same_pair_match_count"] = [
        len(heavy & light)
        for heavy, light in zip(heavy_matches, light_matches)
    ]
    candidates["heldout_heavy_overlap"] = (
        candidates["heldout_heavy_match_count"] > 0
    )
    candidates["heldout_light_overlap"] = (
        candidates["heldout_light_match_count"] > 0
    )
    candidates["heldout_paired_same_overlap"] = (
        candidates["heldout_same_pair_match_count"] > 0
    )
    if args.heldout_policy == "paired_same":
        overlap_mask = candidates["heldout_paired_same_overlap"]
    elif args.heldout_policy == "paired_any":
        overlap_mask = (
            candidates["heldout_heavy_overlap"]
            & candidates["heldout_light_overlap"]
        )
    elif args.heldout_policy == "either_chain":
        overlap_mask = (
            candidates["heldout_heavy_overlap"]
            | candidates["heldout_light_overlap"]
        )
    else:
        raise ValueError(f"Unsupported heldout_policy={args.heldout_policy}")
    candidates["heldout_policy_overlap"] = overlap_mask.astype(bool)
    heldout_match_summary = {
        "n_candidates": int(len(candidates)),
        "n_heldout_pairs": int(len(heldout_pairs)),
        "heldout_policy": args.heldout_policy,
        "heldout_identity": args.heldout_identity,
        "heldout_coverage": args.heldout_coverage,
        "n_heavy_match_rows": int(candidates["heldout_heavy_overlap"].sum()),
        "n_light_match_rows": int(candidates["heldout_light_overlap"].sum()),
        "n_both_any_match_rows": int(
            (
                candidates["heldout_heavy_overlap"]
                & candidates["heldout_light_overlap"]
            ).sum()
        ),
        "n_same_pair_match_rows": int(
            candidates["heldout_paired_same_overlap"].sum()
        ),
        "n_policy_overlap_rows": int(overlap_mask.sum()),
        "n_policy_eligible_rows": int((~overlap_mask).sum()),
    }
    json_dump(
        checkpoint_audit_dir / "heldout_match_summary.json",
        heldout_match_summary,
    )
    heldout_overlap = candidates[overlap_mask].copy()
    checkpoint_quarantine_dir = out_dir / "quarantine"
    checkpoint_quarantine_dir.mkdir(parents=True, exist_ok=True)
    heldout_overlap.to_csv(
        checkpoint_quarantine_dir / "heldout_overlap.csv",
        index=False,
    )
    eligible = candidates[~overlap_mask].copy().reset_index(drop=True)
    if len(eligible) < args.target_total:
        keep_rate = len(eligible) / max(len(candidates), 1)
        suggested_multiplier = (
            args.candidate_multiplier
            * args.target_total
            / max(len(eligible), 1)
            * 1.15
        )
        raise RuntimeError(
            f"After held-out decontamination only {len(eligible)} candidates remain, "
            f"fewer than target {args.target_total}. policy={args.heldout_policy}, "
            f"keep_rate={keep_rate:.4f}. If the policy is intentional, retry with "
            f"--candidate-multiplier {suggested_multiplier:.2f}; also inspect "
            "heldout_match_summary.json and donor/file caps."
        )

    final, component_summary = split_and_select(
        candidates=eligible,
        args=args,
        fractions=fractions,
        diagnostic_dir=checkpoint_audit_dir,
    )
    audit = leakage_audit(
        final=final,
        split_mode=args.split_mode,
        heldout_enabled=heldout_enabled,
        heldout_policy=args.heldout_policy,
    )
    if not audit["passed"]:
        raise RuntimeError(f"Leakage audit failed: {audit}")

    split_counts = {
        split: int((final["split"] == split).sum())
        for split in SPLITS
    }
    summary = {
        "schema_version": "oas_human_paired_split_v2.2",
        "source_database": "oas",
        "oas_root": str(oas_root),
        "out_dir": str(out_dir),
        "human_only": True,
        "paired_vh_vl_only": True,
        "vhh_excluded": True,
        "n_input_files": len(paths),
        "n_candidates_before_heldout_filter": int(len(candidates)),
        "n_heldout_overlap_removed": int(len(heldout_overlap)),
        "n_eligible_for_split": int(len(eligible)),
        "n_final": int(len(final)),
        "n_by_split": split_counts,
        "n_by_light_locus_and_split": (
            final.groupby(["split", "locus_light"])
            .size()
            .rename("n")
            .reset_index()
            .to_dict(orient="records")
        ),
        "n_by_hcdr3_bin_and_split": (
            final.groupby(["split", "hcdr3_bin"])
            .size()
            .rename("n")
            .reset_index()
            .to_dict(orient="records")
        ),
        "heldout": {
            "enabled": heldout_enabled,
            "n_paired_antibodies": len(heldout_pairs),
            "policy": args.heldout_policy,
            "identity": args.heldout_identity,
            "coverage": args.heldout_coverage,
            "n_heavy_match_rows": int(candidates["heldout_heavy_overlap"].sum()),
            "n_light_match_rows": int(candidates["heldout_light_overlap"].sum()),
            "n_both_any_match_rows": int(
                (
                    candidates["heldout_heavy_overlap"]
                    & candidates["heldout_light_overlap"]
                ).sum()
            ),
            "n_same_pair_match_rows": int(
                candidates["heldout_paired_same_overlap"].sum()
            ),
        },
        "scan": scan_summary,
        "components": component_summary,
        "parameters": {
            key: value
            for key, value in vars(args).items()
            if key not in {"oas_root", "out_dir"}
        },
        "leakage_audit_passed": bool(audit["passed"]),
    }
    write_outputs(
        final=final,
        heldout_overlap=heldout_overlap,
        file_qc=file_qc,
        summary=summary,
        audit=audit,
        out_dir=out_dir,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[DONE] Outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
