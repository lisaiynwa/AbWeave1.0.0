#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare leakage-controlled Thera-SAbDab Fv-arm splits (strict direct-pair v4).

The production split unit is a connected sequence-family component.  The
following relations are hard edges and therefore can never cross a split:

  1. all eligible arms from the same therapeutic record/name;
  2. normalized therapeutic names and alternative-name aliases;
  3. exact paired VH/VL sequence;
  4. a directly verified paired-Fv edge: the same two records have
     VH identity/coverage >= the requested thresholds AND VL
     identity/coverage >= the requested thresholds.

Independent heavy- or light-chain cluster labels are never concatenated to
define a paired family.  MMseqs2 all-vs-all hits are intersected at the record
pair level before a joint-Fv graph edge is created.  This prevents the
"rectangular" and transitive over-merging produced by independent VH/VL
cluster-label concatenation.

The script:

  * expands conventional and bispecific rows into Fv arms;
  * normalizes missing values and validates AA20/length;
  * optionally requires ANARCI/IMGT validation and extracts HCDR3;
  * derives masked approved/active labels, humanness and format classes;
  * finds direct chain matches with MMseqs2 and intersects VH/VL hits;
  * builds family components;
  * optimizes a component-level 80/10/10 split over labels and covariates;
  * optionally anchors components to OAS/SAbDab split manifests;
  * creates a separate component-level K-fold assignment for auxiliary-head CV;
  * writes fail-closed leakage audits.

Production example:

  python prepare_therasabdab_component_split_v4.py \
    --input-csv \
      /data/lis/xabgen_v2/dataset/therasabdab/TheraSAbDab_SeqStruc_OnlineDownload.csv \
    --out-dir \
      /data/lis/xabgen_v2/dataset/therasabdab/component_split_v4 \
    --cluster-backend mmseqs \
    --anarci-mode required \
    --threads 32 \
    --split-restarts 256 \
    --local-steps 20000 \
    --seed 42

Cross-source example:

  python prepare_therasabdab_component_split_v4.py ... \
    --external-manifest \
      oas=/path/to/oas_human_paired_split.csv \
    --external-manifest \
      sabdab=/path/to/sabdab_paired_manifest_with_split.csv

For a CSV without a split column:

  --external-split-csv sabdab_val:validation=/path/to/validation_paired_fv.csv

Dependencies:

  * Python >= 3.9
  * pandas
  * numpy
  * MMseqs2 in PATH for production clustering
  * ANARCI Python package when --anarci-mode required/optional

The --cluster-backend exact and --anarci-mode off combination is intended only
for testing the pipeline.  It detects exact paired-sequence families only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd


AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")
MAIN_SPLITS = ("train", "validation", "test")

REQUIRED_COLUMNS = {
    "Therapeutic",
    "Format",
    "Highest_Clin_Trial (Feb '25)",
    "Est. Status",
    "HeavySequence",
    "LightSequence",
    "HeavySequence(ifbispec)",
    "LightSequence(ifbispec)",
}

HEAVY_COLUMN_CANDIDATES = (
    "heavy_seq",
    "HeavySequence",
    "sequence_alignment_aa_heavy",
    "sequence_aa_heavy",
    "vh_sequence",
    "VH",
    "heavy",
)

LIGHT_COLUMN_CANDIDATES = (
    "light_seq",
    "LightSequence",
    "sequence_alignment_aa_light",
    "sequence_aa_light",
    "vl_sequence",
    "VL",
    "light",
)

SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "validation": "validation",
    "valid": "validation",
    "val": "validation",
    "dev": "validation",
    "test": "test",
    "testing": "test",
}

HUMANNESS_CODES = {
    "murine": 0,
    "chimeric": 1,
    "humanized": 2,
    "human": 3,
    "other": 4,
    "unknown": -1,
}

FORMAT_CODES = {
    "whole_mab": 0,
    "fragment": 1,
    "bispecific": 2,
    "conjugate_other": 3,
    "unknown": -1,
}


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if text.lower() in {"", "na", "n/a", "nan", "none", "null", "-", "not available"}:
        return ""
    return re.sub(r"\s+", " ", text)


def normalize_sequence(value: Any) -> str:
    text = clean_text(value).upper()
    return re.sub(r"[\s\-\.\*]", "", text)


def normalize_split(value: Any) -> str:
    text = clean_text(value).lower()
    return SPLIT_ALIASES.get(text, "")


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def short_hash(value: str, length: int = 16) -> str:
    return sha256_text(value)[:length]


def slugify(value: str, max_length: int = 48) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return (slug[:max_length].strip("-") or "unknown")


def normalized_name(value: Any) -> str:
    text = clean_text(value).lower()
    text = text.replace("–", "-").replace("—", "-")
    return re.sub(r"[^a-z0-9]+", "", text)


def json_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")


def dataframe_to_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def split_semicolon(value: Any) -> List[str]:
    text = clean_text(value)
    if not text:
        return []
    return [clean_text(part) for part in text.split(";") if clean_text(part)]


def arm_specific_value(value: Any, arm_index: int, n_arms: int) -> str:
    parts = split_semicolon(value)
    if not parts:
        return ""
    if len(parts) >= n_arms:
        return parts[min(arm_index, len(parts) - 1)]
    if len(parts) == 1:
        return parts[0]
    return parts[min(arm_index, len(parts) - 1)]


def parse_aliases(therapeutic: str, alternatives: Any) -> List[str]:
    values = [therapeutic]
    text = clean_text(alternatives)
    if text:
        values.extend(re.split(r"[;|]", text))
    aliases = sorted(
        {
            normalized_name(value)
            for value in values
            if len(normalized_name(value)) >= 4
        }
    )
    return aliases


def first_existing(columns: Iterable[str], candidates: Sequence[str]) -> Optional[str]:
    column_set = set(columns)
    for candidate in candidates:
        if candidate in column_set:
            return candidate
    lower = {str(column).lower(): str(column) for column in columns}
    for candidate in candidates:
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    return None


def parse_year(value: Any) -> Optional[int]:
    text = clean_text(value)
    match = re.search(r"(19|20)\d{2}", text)
    if not match:
        return None
    year = int(match.group(0))
    if 1900 <= year <= 2100:
        return year
    return None


def year_bin(year: Optional[int]) -> str:
    if year is None:
        return "unknown"
    if year < 2000:
        return "pre_2000"
    if year < 2010:
        return "2000_2009"
    if year < 2020:
        return "2010_2019"
    return "2020_plus"


def clinical_stage(value: Any) -> str:
    text = clean_text(value).lower().replace("-", " ")
    if "approved" in text:
        return "approved"
    if "preregistration" in text:
        return "preregistration"
    if "phase iii" in text or "phase 3" in text:
        return "phase_iii"
    if "phase ii" in text or "phase 2" in text:
        return "phase_ii"
    if "phase i" in text or "phase 1" in text:
        return "phase_i"
    if "preclinical" in text:
        return "preclinical"
    return "unknown"


def approved_label(
    highest_trial: Any,
    conditions_approved: Any,
    estimated_status: Any,
) -> Tuple[int, int]:
    trial = clean_text(highest_trial).lower()
    conditions = clean_text(conditions_approved)
    status = clean_text(estimated_status).lower()
    if "approved" in trial or conditions or status == "approved":
        return 1, 1
    known_nonapproved_tokens = (
        "phase",
        "preregistration",
        "preclinical",
    )
    if any(token in trial for token in known_nonapproved_tokens):
        return 0, 1
    return 0, 0


def active_label(value: Any) -> Tuple[int, int]:
    text = clean_text(value).lower()
    if text == "active":
        return 1, 1
    if text == "discontinued":
        return 0, 1
    return 0, 0


def map_humanness(value: Any) -> Tuple[str, int, int]:
    text = clean_text(value).lower()
    if not text:
        label = "unknown"
    elif any(token in text for token in ("humanised", "humanized")):
        label = "humanized"
    elif "chimeric" in text:
        label = "chimeric"
    elif any(
        token in text
        for token in (
            "genetically human",
            "fully human",
            "human antibody",
        )
    ) or text in {"human", "genetically human"}:
        label = "human"
    elif any(token in text for token in ("murine", "mouse", "musmus")):
        label = "murine"
    else:
        label = "other"
    return label, HUMANNESS_CODES[label], int(label != "unknown")


def map_format(value: Any, n_arms: int) -> Tuple[str, int, int]:
    text = clean_text(value).lower()
    if not text:
        label = "unknown"
    elif n_arms > 1 or any(
        token in text
        for token in ("bispecific", "trispecific", "multispecific", "tetraspecific")
    ):
        label = "bispecific"
    elif any(
        token in text
        for token in (
            "adc",
            "radiolabel",
            "conjugate",
            "fusion",
            "immunotoxin",
        )
    ):
        label = "conjugate_other"
    elif any(
        token in text
        for token in ("fab", "scfv", "vhh", "nanobody", "single domain")
    ):
        label = "fragment"
    else:
        label = "whole_mab"
    return label, FORMAT_CODES[label], int(label != "unknown")


def normalize_light_locus(value: Any) -> str:
    text = clean_text(value).lower()
    if "kappa" in text or text in {"k", "igk"}:
        return "kappa"
    if "lambda" in text or text in {"l", "igl"}:
        return "lambda"
    return "unknown"


def normalized_category(value: Any) -> str:
    text = clean_text(value).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text or "unknown"


def primary_company(value: Any) -> str:
    parts = split_semicolon(value)
    return normalized_category(parts[0] if parts else "")


def expand_thera_arms(raw: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(REQUIRED_COLUMNS.difference(raw.columns))
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")

    records: List[Dict[str, Any]] = []
    for source_index, row in raw.reset_index(drop=True).iterrows():
        therapeutic = clean_text(row.get("Therapeutic")) or f"unnamed_{source_index}"
        therapeutic_key = normalized_name(therapeutic) or f"row{source_index}"
        therapeutic_id = (
            "thera_"
            + slugify(therapeutic)
            + "_"
            + short_hash(therapeutic_key, 10)
        )

        arm_sequences = [
            (
                normalize_sequence(row.get("HeavySequence")),
                normalize_sequence(row.get("LightSequence")),
            )
        ]
        second_heavy = normalize_sequence(row.get("HeavySequence(ifbispec)"))
        second_light = normalize_sequence(row.get("LightSequence(ifbispec)"))
        if second_heavy or second_light:
            arm_sequences.append((second_heavy, second_light))
        n_arms = len(arm_sequences)

        approved, approved_mask = approved_label(
            row.get("Highest_Clin_Trial (Feb '25)"),
            row.get("Conditions Approved"),
            row.get("Est. Status"),
        )
        active, active_mask = active_label(row.get("Est. Status"))
        fmt, fmt_code, fmt_mask = map_format(row.get("Format"), n_arms)
        proposed_year = parse_year(row.get("Year Proposed"))
        aliases = parse_aliases(
            therapeutic,
            row.get("Alternative Therapeutic Names"),
        )

        for arm_index, (heavy_seq, light_seq) in enumerate(arm_sequences):
            genetics_arm = arm_specific_value(
                row.get("Genetics (Bispecifics delimited with semicolon)"),
                arm_index,
                n_arms,
            )
            humanness, humanness_code, humanness_mask = map_humanness(
                genetics_arm
            )
            vd_lc_arm = arm_specific_value(row.get("VD LC"), arm_index, n_arms)
            target_arm = arm_specific_value(row.get("Target"), arm_index, n_arms)

            records.append(
                {
                    "source_row_index": int(source_index),
                    "therapeutic_id": therapeutic_id,
                    "therapeutic": therapeutic,
                    "arm_id": f"arm{arm_index + 1}",
                    "sample_id": f"{therapeutic_id}:arm{arm_index + 1}",
                    "declared_n_arms": int(n_arms),
                    "initial_sample_weight": float(1.0 / n_arms),
                    "heavy_seq": heavy_seq,
                    "light_seq": light_seq,
                    "heavy_len": int(len(heavy_seq)),
                    "light_len": int(len(light_seq)),
                    "pair_hash": short_hash(heavy_seq + "|" + light_seq, 24)
                    if heavy_seq and light_seq
                    else "",
                    "therapeutic_aliases": json.dumps(
                        aliases, ensure_ascii=False
                    ),
                    "format_raw": clean_text(row.get("Format")),
                    "format_class": fmt,
                    "format_code": int(fmt_code),
                    "format_mask": int(fmt_mask),
                    "ch1_isotype": arm_specific_value(
                        row.get("CH1 Isotype"), arm_index, n_arms
                    ),
                    "light_locus_raw": vd_lc_arm,
                    "light_locus": normalize_light_locus(vd_lc_arm),
                    "highest_clin_trial": clean_text(
                        row.get("Highest_Clin_Trial (Feb '25)")
                    ),
                    "clinical_stage": clinical_stage(
                        row.get("Highest_Clin_Trial (Feb '25)")
                    ),
                    "estimated_status": clean_text(row.get("Est. Status")),
                    "is_approved": int(approved),
                    "is_approved_mask": int(approved_mask),
                    "is_active": int(active),
                    "is_active_mask": int(active_mask),
                    "genetics_raw": genetics_arm,
                    "humanness_class": humanness,
                    "humanness_code": int(humanness_code),
                    "humanness_mask": int(humanness_mask),
                    "target_raw": target_arm,
                    "target_category": normalized_category(target_arm),
                    "companies": clean_text(row.get("Companies")),
                    "company_category": primary_company(row.get("Companies")),
                    "conditions_approved": clean_text(
                        row.get("Conditions Approved")
                    ),
                    "conditions_active": clean_text(
                        row.get("Conditions Active")
                    ),
                    "conditions_discontinued": clean_text(
                        row.get("Conditions Discontinued")
                    ),
                    "development_tech": clean_text(
                        row.get("Development Tech")
                    ),
                    "genetics_all_arms": clean_text(
                        row.get(
                            "Genetics (Bispecifics delimited with semicolon)"
                        )
                    ),
                    "alternative_therapeutic_names": clean_text(
                        row.get("Alternative Therapeutic Names")
                    ),
                    "year_proposed": proposed_year,
                    "year_proposed_bin": year_bin(proposed_year),
                    "year_recommended": parse_year(
                        row.get("Year Recommended")
                    ),
                    "si100_structure": clean_text(
                        row.get("100% SI Structure")
                    ),
                    "si99_structure": clean_text(row.get("99% SI Structure")),
                    "si95_98_structure": clean_text(
                        row.get("95-98% SI Structure")
                    ),
                    "notes": clean_text(row.get("Notes")),
                }
            )
    arms = pd.DataFrame(records)
    if arms["sample_id"].duplicated().any():
        duplicated = arms.loc[
            arms["sample_id"].duplicated(keep=False),
            ["sample_id", "source_row_index", "therapeutic"],
        ]
        raise ValueError(
            "Duplicate sample_id values after arm expansion. "
            f"Examples={duplicated.head(10).to_dict(orient='records')}"
        )
    return arms


def aa20_qc(
    arms: pd.DataFrame,
    *,
    min_heavy_length: int,
    max_heavy_length: int,
    min_light_length: int,
    max_light_length: int,
) -> pd.DataFrame:
    work = arms.copy()
    reasons: List[str] = []
    basic_eligible: List[bool] = []
    for row in work.itertuples(index=False):
        row_reasons: List[str] = []
        heavy_seq = str(row.heavy_seq)
        light_seq = str(row.light_seq)
        if not heavy_seq:
            row_reasons.append("missing_heavy")
        elif not set(heavy_seq).issubset(AA20):
            invalid = "".join(sorted(set(heavy_seq).difference(AA20)))
            row_reasons.append(f"invalid_heavy_aa:{invalid}")
        elif not min_heavy_length <= len(heavy_seq) <= max_heavy_length:
            row_reasons.append("heavy_length_out_of_range")

        if not light_seq:
            row_reasons.append("missing_light")
        elif not set(light_seq).issubset(AA20):
            invalid = "".join(sorted(set(light_seq).difference(AA20)))
            row_reasons.append(f"invalid_light_aa:{invalid}")
        elif not min_light_length <= len(light_seq) <= max_light_length:
            row_reasons.append("light_length_out_of_range")

        reasons.append(";".join(row_reasons))
        basic_eligible.append(not row_reasons)
    work["basic_qc_pass"] = basic_eligible
    work["basic_qc_reason"] = reasons
    return work


def imgt_number(value: Any) -> Optional[int]:
    if isinstance(value, tuple):
        if value and isinstance(value[0], int):
            return int(value[0])
        if value and isinstance(value[0], tuple) and value[0]:
            try:
                return int(value[0][0])
            except (TypeError, ValueError):
                return None
    match = re.match(r"^-?(\d+)", str(value))
    return int(match.group(1)) if match else None


def normalize_chain_type(value: Any) -> str:
    text = clean_text(value).upper()
    if text.startswith("H"):
        return "H"
    if text.startswith("K"):
        return "K"
    if text.startswith("L"):
        return "L"
    return text[:1]


@dataclass
class NumberingResult:
    success: bool
    chain_type: str
    cdr3: str
    numbered_sequence: str
    coverage: float
    error: str


def parse_anarci_result(
    numbering_entry: Any,
    details_entry: Any,
    raw_sequence: str,
    expected_chain: str,
    minimum_coverage: float,
) -> NumberingResult:
    if numbering_entry is None or len(numbering_entry) == 0:
        return NumberingResult(False, "", "", "", 0.0, "no_domain")
    try:
        domain = numbering_entry[0]
        numbered = domain[0]
        details: Mapping[str, Any] = {}
        if details_entry:
            details = details_entry[0] or {}
        chain_type = normalize_chain_type(
            details.get("chain_type", details.get("query_type", ""))
        )
        amino_acids: List[str] = []
        cdr3: List[str] = []
        for position, amino_acid in numbered:
            aa = str(amino_acid)
            if aa == "-":
                continue
            amino_acids.append(aa)
            number = imgt_number(position)
            if number is not None and 105 <= number <= 117:
                cdr3.append(aa)
        numbered_sequence = "".join(amino_acids)
        coverage = len(numbered_sequence) / max(len(raw_sequence), 1)
        expected_ok = (
            chain_type == "H"
            if expected_chain == "H"
            else chain_type in {"K", "L"}
        )
        if not expected_ok:
            return NumberingResult(
                False,
                chain_type,
                "".join(cdr3),
                numbered_sequence,
                coverage,
                f"unexpected_chain_type:{chain_type or 'unknown'}",
            )
        if coverage < minimum_coverage:
            return NumberingResult(
                False,
                chain_type,
                "".join(cdr3),
                numbered_sequence,
                coverage,
                f"low_numbering_coverage:{coverage:.4f}",
            )
        if expected_chain == "H" and not cdr3:
            return NumberingResult(
                False,
                chain_type,
                "",
                numbered_sequence,
                coverage,
                "missing_imgt_hcdr3",
            )
        return NumberingResult(
            True,
            chain_type,
            "".join(cdr3),
            numbered_sequence,
            coverage,
            "",
        )
    except Exception as exc:
        return NumberingResult(
            False,
            "",
            "",
            "",
            0.0,
            f"parse_failed:{type(exc).__name__}:{exc}",
        )


def run_anarci_batch(
    sequences: Sequence[str],
    *,
    expected_chain: str,
    batch_size: int,
    minimum_coverage: float,
    mode: str,
) -> Dict[str, NumberingResult]:
    unique = sorted(set(sequences))
    if mode == "off":
        return {
            sequence: NumberingResult(
                True, expected_chain, "", sequence, 1.0, "not_run"
            )
            for sequence in unique
        }
    try:
        from anarci import anarci  # type: ignore
    except Exception as exc:
        if mode == "required":
            raise RuntimeError(
                "--anarci-mode required but the ANARCI Python package "
                f"could not be imported: {type(exc).__name__}: {exc}"
            ) from exc
        print(
            "[WARN] ANARCI unavailable; continuing because "
            "--anarci-mode optional.",
            file=sys.stderr,
            flush=True,
        )
        return {
            sequence: NumberingResult(
                False, "", "", "", 0.0, "anarci_import_failed"
            )
            for sequence in unique
        }

    results: Dict[str, NumberingResult] = {}

    def execute(batch: Sequence[str]) -> None:
        queries = [
            (f"query_{short_hash(sequence, 16)}", sequence)
            for sequence in batch
        ]
        try:
            numbering, alignment_details, _ = anarci(
                queries,
                scheme="imgt",
                output=False,
                assign_germline=False,
            )
            for index, sequence in enumerate(batch):
                number_entry = (
                    numbering[index]
                    if numbering is not None and index < len(numbering)
                    else None
                )
                detail_entry = (
                    alignment_details[index]
                    if alignment_details is not None
                    and index < len(alignment_details)
                    else None
                )
                results[sequence] = parse_anarci_result(
                    number_entry,
                    detail_entry,
                    sequence,
                    expected_chain,
                    minimum_coverage,
                )
        except Exception as batch_exc:
            if len(batch) == 1:
                sequence = batch[0]
                results[sequence] = NumberingResult(
                    False,
                    "",
                    "",
                    "",
                    0.0,
                    f"anarci_failed:{type(batch_exc).__name__}:{batch_exc}",
                )
                return
            for sequence in batch:
                execute([sequence])

    for start in range(0, len(unique), batch_size):
        execute(unique[start : start + batch_size])
        print(
            f"[ANARCI] {expected_chain}: "
            f"{min(start + batch_size, len(unique))}/{len(unique)} unique",
            flush=True,
        )
    return results


def add_anarci_annotations(
    arms: pd.DataFrame,
    *,
    mode: str,
    batch_size: int,
    minimum_coverage: float,
) -> pd.DataFrame:
    work = arms.copy()
    candidates = work[work["basic_qc_pass"]]
    heavy_results = run_anarci_batch(
        candidates["heavy_seq"].astype(str).tolist(),
        expected_chain="H",
        batch_size=batch_size,
        minimum_coverage=minimum_coverage,
        mode=mode,
    )
    light_results = run_anarci_batch(
        candidates["light_seq"].astype(str).tolist(),
        expected_chain="L",
        batch_size=batch_size,
        minimum_coverage=minimum_coverage,
        mode=mode,
    )

    def lookup(
        sequence: str,
        mapping: Mapping[str, NumberingResult],
    ) -> NumberingResult:
        return mapping.get(
            sequence,
            NumberingResult(False, "", "", "", 0.0, "basic_qc_failed"),
        )

    heavy = [
        lookup(str(sequence), heavy_results)
        for sequence in work["heavy_seq"]
    ]
    light = [
        lookup(str(sequence), light_results)
        for sequence in work["light_seq"]
    ]
    work["anarci_heavy_success"] = [item.success for item in heavy]
    work["anarci_light_success"] = [item.success for item in light]
    work["anarci_heavy_chain_type"] = [item.chain_type for item in heavy]
    work["anarci_light_chain_type"] = [item.chain_type for item in light]
    work["heavy_seq_imgt"] = [item.numbered_sequence for item in heavy]
    work["light_seq_imgt"] = [item.numbered_sequence for item in light]
    work["hcdr3_imgt"] = [item.cdr3 for item in heavy]
    work["hcdr3_len"] = [len(item.cdr3) for item in heavy]
    work["anarci_heavy_coverage"] = [item.coverage for item in heavy]
    work["anarci_light_coverage"] = [item.coverage for item in light]
    work["anarci_heavy_error"] = [item.error for item in heavy]
    work["anarci_light_error"] = [item.error for item in light]

    if mode == "required":
        work["eligible"] = (
            work["basic_qc_pass"]
            & work["anarci_heavy_success"]
            & work["anarci_light_success"]
        )
    else:
        work["eligible"] = work["basic_qc_pass"]

    eligibility_reason: List[str] = []
    for row in work.itertuples(index=False):
        reasons: List[str] = []
        if row.basic_qc_reason:
            reasons.append(str(row.basic_qc_reason))
        if mode == "required":
            if not row.anarci_heavy_success:
                reasons.append(f"heavy_anarci:{row.anarci_heavy_error}")
            if not row.anarci_light_success:
                reasons.append(f"light_anarci:{row.anarci_light_error}")
        eligibility_reason.append(";".join(reasons))
    work["eligibility_reason"] = eligibility_reason
    return work


def parse_named_path(spec: str) -> Tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(
            f"Expected NAME=PATH, received {spec!r}"
        )
    name, path = spec.split("=", 1)
    name = clean_text(name)
    if not name:
        raise ValueError(f"Missing source name in {spec!r}")
    return name, Path(path)


def parse_named_split_path(spec: str) -> Tuple[str, str, Path]:
    name_split, path = parse_named_path(spec)
    if ":" not in name_split:
        raise ValueError(
            "Expected SOURCE:SPLIT=PATH for --external-split-csv, "
            f"received {spec!r}"
        )
    source, split_raw = name_split.rsplit(":", 1)
    split = normalize_split(split_raw)
    if not split:
        raise ValueError(f"Unsupported split {split_raw!r} in {spec!r}")
    return source, split, path


def read_external_csv(
    path: Path,
    *,
    source: str,
    fixed_split: Optional[str],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)
    heavy_col = first_existing(raw.columns, HEAVY_COLUMN_CANDIDATES)
    light_col = first_existing(raw.columns, LIGHT_COLUMN_CANDIDATES)
    if heavy_col is None or light_col is None:
        raise ValueError(
            f"Cannot detect heavy/light columns in {path}. "
            f"Columns={raw.columns.tolist()}"
        )
    if fixed_split is None and "split" not in raw.columns:
        raise ValueError(
            f"{path} has no split column. Use "
            "--external-split-csv SOURCE:SPLIT=PATH."
        )

    records: List[Dict[str, Any]] = []
    excluded = Counter()
    for row_index, row in raw.iterrows():
        heavy_seq = normalize_sequence(row.get(heavy_col))
        light_seq = normalize_sequence(row.get(light_col))
        split = fixed_split or normalize_split(row.get("split"))
        if not split:
            excluded["invalid_or_missing_split"] += 1
            continue
        if not heavy_seq or not light_seq:
            excluded["incomplete_pair"] += 1
            continue
        if not set(heavy_seq).issubset(AA20) or not set(light_seq).issubset(AA20):
            excluded["non_aa20"] += 1
            continue
        records.append(
            {
                "external_id": (
                    f"external:{slugify(source, 24)}:{row_index}"
                ),
                "source_row_index": int(row_index),
                "external_source": source,
                "external_split": split,
                "heavy_seq": heavy_seq,
                "light_seq": light_seq,
                "pair_hash": short_hash(
                    heavy_seq + "|" + light_seq, 24
                ),
            }
        )
    return pd.DataFrame(records), {
        "source": source,
        "path": str(path),
        "n_raw": int(len(raw)),
        "n_eligible": int(len(records)),
        "excluded": dict(excluded),
        "heavy_column": heavy_col,
        "light_column": light_col,
        "fixed_split": fixed_split,
    }


def load_external_references(
    manifest_specs: Sequence[str],
    split_specs: Sequence[str],
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    frames: List[pd.DataFrame] = []
    summaries: List[Dict[str, Any]] = []
    for spec in manifest_specs:
        source, path = parse_named_path(spec)
        frame, summary = read_external_csv(
            path,
            source=source,
            fixed_split=None,
        )
        frames.append(frame)
        summaries.append(summary)
    for spec in split_specs:
        source, split, path = parse_named_split_path(spec)
        frame, summary = read_external_csv(
            path,
            source=source,
            fixed_split=split,
        )
        frames.append(frame)
        summaries.append(summary)
    if not frames:
        return pd.DataFrame(
            columns=[
                "external_id",
                "source_row_index",
                "external_source",
                "external_split",
                "heavy_seq",
                "light_seq",
                "pair_hash",
            ]
        ), summaries
    return pd.concat(frames, ignore_index=True), summaries


def write_fasta(path: Path, records: Sequence[Tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for name, sequence in records:
            handle.write(f">{name}\n{sequence}\n")


def exact_sequence_clusters(
    sequences: Iterable[str],
    output_tsv: Path,
) -> Dict[str, str]:
    mapping = {
        sequence: "exact_" + short_hash(sequence, 20)
        for sequence in sorted(set(sequences))
    }
    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    with output_tsv.open("w", encoding="utf-8") as handle:
        for sequence in sorted(mapping):
            sequence_id = "seq_" + short_hash(sequence, 24)
            handle.write(
                f"{mapping[sequence]}\t{sequence_id}\t{short_hash(sequence, 24)}\n"
            )
    return mapping


def mmseqs_sequence_clusters(
    sequences: Iterable[str],
    *,
    label: str,
    identity: float,
    coverage: float,
    output_dir: Path,
    mmseqs_bin: str,
    threads: int,
) -> Dict[str, str]:
    executable = shutil.which(mmseqs_bin)
    if executable is None:
        raise FileNotFoundError(
            f"MMseqs2 executable {mmseqs_bin!r} not found in PATH"
        )
    unique_sequences = sorted(set(sequences))
    sequence_by_id = {
        "seq_" + short_hash(sequence, 24): sequence
        for sequence in unique_sequences
    }
    id_by_sequence = {
        sequence: sequence_id
        for sequence_id, sequence in sequence_by_id.items()
    }
    dataset_digest = short_hash(
        "|".join(
            [
                label,
                f"{identity:.8f}",
                f"{coverage:.8f}",
                *sorted(sequence_by_id),
            ]
        ),
        12,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = output_dir / f"{label}_{dataset_digest}.fasta"
    prefix = output_dir / f"{label}_{dataset_digest}"
    expected_tsv = Path(str(prefix) + "_cluster.tsv")
    canonical_tsv = output_dir / f"{label}_cluster.tsv"
    metadata_path = output_dir / f"{label}_cluster_meta.json"

    if not expected_tsv.is_file():
        write_fasta(
            fasta_path,
            sorted(sequence_by_id.items()),
        )
        with tempfile.TemporaryDirectory(
            prefix=f"{label}_tmp_",
            dir=str(output_dir),
        ) as tmp_dir:
            command = [
                executable,
                "easy-cluster",
                str(fasta_path),
                str(prefix),
                tmp_dir,
                "--min-seq-id",
                str(identity),
                "-c",
                str(coverage),
                "--cov-mode",
                "0",
                "--cluster-mode",
                "1",
                "--alignment-mode",
                "3",
                "--threads",
                str(threads),
            ]
            print("[MMSEQS]", " ".join(command), flush=True)
            subprocess.run(command, check=True)
    if not expected_tsv.is_file():
        raise RuntimeError(
            f"MMseqs2 did not create expected file: {expected_tsv}"
        )

    member_to_rep: Dict[str, str] = {}
    with expected_tsv.open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 2:
                member_to_rep[fields[1]] = fields[0]
    missing = sorted(set(sequence_by_id).difference(member_to_rep))
    if missing:
        raise RuntimeError(
            f"{len(missing)} sequence IDs missing from {expected_tsv}; "
            f"examples={missing[:5]}"
        )

    mapping: Dict[str, str] = {}
    rows: List[Tuple[str, str, str]] = []
    for sequence in unique_sequences:
        member = id_by_sequence[sequence]
        rep = member_to_rep[member]
        cluster_id = f"{label}_" + short_hash(rep, 20)
        mapping[sequence] = cluster_id
        rows.append((cluster_id, member, short_hash(sequence, 24)))
    with canonical_tsv.open("w", encoding="utf-8") as handle:
        for cluster_id, member, sequence_hash in rows:
            handle.write(f"{cluster_id}\t{member}\t{sequence_hash}\n")
    json_dump(
        metadata_path,
        {
            "label": label,
            "backend": "mmseqs",
            "identity": identity,
            "coverage": coverage,
            "n_unique_sequences": len(unique_sequences),
            "dataset_digest": dataset_digest,
            "source_tsv": str(expected_tsv),
        },
    )
    return mapping


def cluster_sequences(
    sequences: Iterable[str],
    *,
    label: str,
    identity: float,
    coverage: float,
    output_dir: Path,
    backend: str,
    mmseqs_bin: str,
    threads: int,
) -> Dict[str, str]:
    values = list(sequences)
    if not values:
        return {}
    if backend == "exact":
        return exact_sequence_clusters(
            values,
            output_dir / f"{label}_cluster.tsv",
        )
    return mmseqs_sequence_clusters(
        values,
        label=label,
        identity=identity,
        coverage=coverage,
        output_dir=output_dir,
        mmseqs_bin=mmseqs_bin,
        threads=threads,
    )


def exact_sequence_neighbors(
    sequences: Iterable[str],
) -> Tuple[Dict[str, Set[str]], Dict[str, Any]]:
    unique_sequences = sorted(set(sequences))
    neighbors = {sequence: {sequence} for sequence in unique_sequences}
    return neighbors, {
        "backend": "exact",
        "n_unique_sequences": int(len(unique_sequences)),
        "n_direct_undirected_sequence_edges_including_self": int(
            len(unique_sequences)
        ),
    }


def mmseqs_direct_sequence_neighbors(
    sequences: Iterable[str],
    *,
    label: str,
    identity: float,
    coverage: float,
    output_dir: Path,
    mmseqs_bin: str,
    max_seqs: int,
    threads: int,
) -> Tuple[Dict[str, Set[str]], Dict[str, Any]]:
    """Return directly aligned sequence neighbors, not cluster co-membership.

    MMseqs2 is used only as a fast all-vs-all aligner.  The returned graph is
    symmetrized explicitly.  ``--cov-mode 0`` together with ``-c`` requires
    the requested coverage for both query and target.
    """
    executable = shutil.which(mmseqs_bin)
    if executable is None:
        raise FileNotFoundError(
            f"MMseqs2 executable {mmseqs_bin!r} not found in PATH"
        )
    unique_sequences = sorted(set(sequences))
    sequence_by_id = {
        "seq_" + short_hash(sequence, 24): sequence
        for sequence in unique_sequences
    }
    if len(sequence_by_id) != len(unique_sequences):
        raise RuntimeError(
            "Sequence-ID hash collision detected; increase the hash length"
        )
    dataset_digest = short_hash(
        "|".join(
            [
                "direct",
                label,
                f"{identity:.8f}",
                f"{coverage:.8f}",
                *sorted(sequence_by_id),
            ]
        ),
        12,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = output_dir / f"{label}_direct_{dataset_digest}.fasta"
    result_path = output_dir / f"{label}_direct_{dataset_digest}.m8"
    canonical_path = output_dir / f"{label}_direct_hits.tsv"
    metadata_path = output_dir / f"{label}_direct_hits_meta.json"

    if not result_path.is_file():
        write_fasta(fasta_path, sorted(sequence_by_id.items()))
        with tempfile.TemporaryDirectory(
            prefix=f"{label}_direct_tmp_",
            dir=str(output_dir),
        ) as tmp_dir:
            command = [
                executable,
                "easy-search",
                str(fasta_path),
                str(fasta_path),
                str(result_path),
                tmp_dir,
                "--min-seq-id",
                str(identity),
                "-c",
                str(coverage),
                "--cov-mode",
                "0",
                "--alignment-mode",
                "3",
                "--max-seqs",
                str(max_seqs),
                "--format-output",
                "query,target,fident,qcov,tcov,alnlen,qlen,tlen",
                "--threads",
                str(threads),
            ]
            print("[MMSEQS-DIRECT]", " ".join(command), flush=True)
            subprocess.run(command, check=True)
    if not result_path.is_file():
        raise RuntimeError(
            f"MMseqs2 did not create expected direct-hit file: {result_path}"
        )

    neighbors: Dict[str, Set[str]] = {
        sequence: {sequence} for sequence in unique_sequences
    }
    n_directed_hits = 0
    hit_count_by_query: Counter[str] = Counter()
    with result_path.open("r", encoding="utf-8") as source_handle:
        with canonical_path.open("w", encoding="utf-8") as audit_handle:
            audit_handle.write(
                "query_sequence_hash\ttarget_sequence_hash\n"
            )
            for line_number, line in enumerate(source_handle, start=1):
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 2:
                    raise RuntimeError(
                        f"Malformed MMseqs2 hit at "
                        f"{result_path}:{line_number}"
                    )
                query_id, target_id = fields[:2]
                if (
                    query_id not in sequence_by_id
                    or target_id not in sequence_by_id
                ):
                    raise RuntimeError(
                        "MMseqs2 direct-hit output references an unknown "
                        f"sequence ID at line {line_number}: "
                        f"{query_id}, {target_id}"
                    )
                query_seq = sequence_by_id[query_id]
                target_seq = sequence_by_id[target_id]
                neighbors[query_seq].add(target_seq)
                neighbors[target_seq].add(query_seq)
                audit_handle.write(f"{query_id}\t{target_id}\n")
                n_directed_hits += 1
                hit_count_by_query[query_id] += 1

    capped_queries = sorted(
        query_id
        for query_id, count in hit_count_by_query.items()
        if count >= max_seqs
    )
    if capped_queries:
        raise RuntimeError(
            f"{len(capped_queries)} {label} queries reached "
            f"--mmseqs-max-seqs={max_seqs}; direct-neighbor recall may be "
            "truncated. Increase --mmseqs-max-seqs or inspect the highly "
            f"redundant families. Examples={capped_queries[:10]}"
        )

    neighbor_entries = sum(len(values) for values in neighbors.values())
    n_undirected_edges_including_self = int(
        (neighbor_entries + len(unique_sequences)) // 2
    )

    summary = {
        "backend": "mmseqs",
        "identity": float(identity),
        "bidirectional_coverage": float(coverage),
        "n_unique_sequences": int(len(unique_sequences)),
        "n_directed_mmseqs_hits": int(n_directed_hits),
        "mmseqs_max_seqs": int(max_seqs),
        "n_queries_reaching_result_cap": int(len(capped_queries)),
        "n_direct_undirected_sequence_edges_including_self": int(
            n_undirected_edges_including_self
        ),
        "dataset_digest": dataset_digest,
        "source_hits": str(result_path),
    }
    json_dump(metadata_path, summary)
    return neighbors, summary


def direct_sequence_neighbors(
    sequences: Iterable[str],
    *,
    label: str,
    identity: float,
    coverage: float,
    output_dir: Path,
    backend: str,
    mmseqs_bin: str,
    max_seqs: int,
    threads: int,
) -> Tuple[Dict[str, Set[str]], Dict[str, Any]]:
    values = list(sequences)
    if not values:
        return {}, {
            "backend": backend,
            "n_unique_sequences": 0,
            "n_direct_undirected_sequence_edges_including_self": 0,
        }
    if backend == "exact":
        return exact_sequence_neighbors(values)
    return mmseqs_direct_sequence_neighbors(
        values,
        label=label,
        identity=identity,
        coverage=coverage,
        output_dir=output_dir,
        mmseqs_bin=mmseqs_bin,
        max_seqs=max_seqs,
        threads=threads,
    )


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        if self.size[root_left] < self.size[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        self.size[root_left] += self.size[root_right]


def connect_on_key(
    union_find: UnionFind,
    values: Sequence[str],
) -> None:
    first: Dict[str, int] = {}
    for index, value in enumerate(values):
        key = clean_text(value)
        if not key:
            continue
        if key in first:
            union_find.union(index, first[key])
        else:
            first[key] = index


def build_direct_joint_fv_families(
    records: pd.DataFrame,
    *,
    heavy_neighbors: Mapping[str, Set[str]],
    light_neighbors: Mapping[str, Set[str]],
    audit_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build paired-Fv components from directly verified VH AND VL matches.

    Duplicate paired sequences are collapsed first.  Candidate node pairs are
    recalled from the smaller direct-neighbor side and accepted only when the
    other chain also directly matches.  No independent chain cluster label is
    ever treated as a paired-family edge.
    """
    required = {
        "record_id",
        "record_kind",
        "heavy_seq",
        "light_seq",
        "pair_hash",
    }
    missing = sorted(required.difference(records.columns))
    if missing:
        raise ValueError(
            f"Joint-Fv construction is missing columns: {missing}"
        )
    work = records.reset_index(drop=True).copy()
    if work["record_id"].duplicated().any():
        examples = work.loc[
            work["record_id"].duplicated(keep=False), "record_id"
        ].head(10).tolist()
        raise ValueError(f"Duplicate record_id values: {examples}")

    pair_nodes = (
        work[["pair_hash", "heavy_seq", "light_seq"]]
        .drop_duplicates()
        .sort_values(["pair_hash", "heavy_seq", "light_seq"])
        .reset_index(drop=True)
    )
    if pair_nodes["pair_hash"].duplicated().any():
        raise RuntimeError(
            "pair_hash collision detected between different paired sequences"
        )
    n_nodes = len(pair_nodes)
    union_find = UnionFind(n_nodes)
    node_heavy = pair_nodes["heavy_seq"].astype(str).tolist()
    node_light = pair_nodes["light_seq"].astype(str).tolist()
    heavy_to_nodes: Dict[str, List[int]] = defaultdict(list)
    light_to_nodes: Dict[str, List[int]] = defaultdict(list)
    for node_index, (heavy_seq, light_seq) in enumerate(
        zip(node_heavy, node_light)
    ):
        heavy_to_nodes[heavy_seq].append(node_index)
        light_to_nodes[light_seq].append(node_index)

    direct_joint_edges = 0
    candidate_node_pairs_tested = 0
    for left_index, (heavy_seq, light_seq) in enumerate(
        zip(node_heavy, node_light)
    ):
        matched_heavy = heavy_neighbors.get(heavy_seq, {heavy_seq})
        matched_light = light_neighbors.get(light_seq, {light_seq})
        heavy_cost = sum(
            len(heavy_to_nodes.get(sequence, ()))
            for sequence in matched_heavy
        )
        light_cost = sum(
            len(light_to_nodes.get(sequence, ()))
            for sequence in matched_light
        )
        if heavy_cost <= light_cost:
            candidate_indices = {
                index
                for sequence in matched_heavy
                for index in heavy_to_nodes.get(sequence, ())
                if index > left_index
            }
        else:
            candidate_indices = {
                index
                for sequence in matched_light
                for index in light_to_nodes.get(sequence, ())
                if index > left_index
            }
        for right_index in candidate_indices:
            candidate_node_pairs_tested += 1
            if (
                node_heavy[right_index] in matched_heavy
                and node_light[right_index] in matched_light
            ):
                union_find.union(left_index, right_index)
                direct_joint_edges += 1

    members: Dict[int, List[int]] = defaultdict(list)
    for node_index in range(n_nodes):
        members[union_find.find(node_index)].append(node_index)
    family_by_pair_hash: Dict[str, str] = {}
    family_rows: List[Dict[str, Any]] = []
    for indices in members.values():
        pair_hashes = sorted(
            pair_nodes.loc[indices, "pair_hash"].astype(str).tolist()
        )
        family_id = "joint_fv_" + short_hash("|".join(pair_hashes), 20)
        for pair_hash in pair_hashes:
            family_by_pair_hash[pair_hash] = family_id
        family_rows.append(
            {
                "joint_fv_family_id": family_id,
                "n_unique_paired_sequences": int(len(indices)),
            }
        )
    work["joint_fv_family_id"] = work["pair_hash"].map(family_by_pair_hash)
    if work["joint_fv_family_id"].isna().any():
        raise AssertionError("Some records have no joint-Fv family")
    # Compatibility alias for downstream readers of the v3 output schema.
    work["pair_cluster_id"] = work["joint_fv_family_id"]

    family_table = pd.DataFrame(family_rows).sort_values(
        ["n_unique_paired_sequences", "joint_fv_family_id"],
        ascending=[False, True],
    )
    dataframe_to_csv(
        family_table,
        audit_dir / "joint_fv_family_sizes.csv",
    )
    summary = {
        "n_records": int(len(work)),
        "n_unique_paired_sequences": int(n_nodes),
        "n_direct_joint_fv_edges_between_distinct_pairs": int(
            direct_joint_edges
        ),
        "n_candidate_pair_nodes_tested": int(candidate_node_pairs_tested),
        "n_joint_fv_families": int(len(family_rows)),
        "largest_joint_fv_family_unique_pairs": int(
            family_table["n_unique_paired_sequences"].max()
            if not family_table.empty
            else 0
        ),
    }
    json_dump(audit_dir / "direct_joint_fv_summary.json", summary)
    return work, summary


def resolve_external_reference_conflicts(
    external: pd.DataFrame,
    *,
    action: str,
    conflict_path: Path,
    removed_path: Path,
    sanitized_path: Path,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fail or remove lower-priority rows from true direct-Fv conflicts.

    Priority is test > validation > train.  The source files are never
    modified; every row that must be removed from downstream external training
    is written with its original source and source-row index.
    """
    if external.empty:
        dataframe_to_csv(external.copy(), sanitized_path)
        dataframe_to_csv(external.copy(), removed_path)
        return external.copy(), {
            "n_external_direct_fv_families_before": 0,
            "n_external_direct_fv_families_with_multiple_splits_before": 0,
            "n_external_rows_removed_by_priority": 0,
            "n_external_direct_fv_families_with_multiple_splits_after": 0,
            "external_direct_pair_train_eval_conflicts_after": 0,
            "external_direct_pair_validation_test_conflicts_after": 0,
        }

    split_sets = (
        external.groupby("joint_fv_family_id")["external_split"]
        .agg(lambda values: sorted(set(values.astype(str))))
    )
    conflicting = split_sets[split_sets.map(len).gt(1)]
    conflict_rows: List[Dict[str, Any]] = []
    for family_id, splits in conflicting.items():
        subset = external[
            external["joint_fv_family_id"].eq(family_id)
        ]
        conflict_rows.append(
            {
                "joint_fv_family_id": family_id,
                "external_splits": ";".join(splits),
                "external_sources": ";".join(
                    sorted(set(subset["external_source"].astype(str)))
                ),
                "n_rows": int(len(subset)),
                "n_unique_paired_sequences": int(
                    subset["pair_hash"].nunique()
                ),
            }
        )
    dataframe_to_csv(pd.DataFrame(conflict_rows), conflict_path)
    conflict_member_path = conflict_path.with_name(
        conflict_path.stem + "_members.csv"
    )
    dataframe_to_csv(
        external[
            external["joint_fv_family_id"].isin(
                set(conflicting.index.astype(str))
            )
        ].copy(),
        conflict_member_path,
    )
    if len(conflicting) and action == "fail":
        raise RuntimeError(
            f"{len(conflicting)} directly verified external joint-Fv "
            f"families span multiple splits. Inspect {conflict_path}. "
            "Remove lower-priority external rows or rerun with "
            "--external-reference-conflict-action quarantine-lower-priority."
        )

    priority = {"train": 1, "validation": 2, "test": 3}
    remove_mask = pd.Series(False, index=external.index)
    preferred_split_by_family: Dict[str, str] = {}
    if action == "quarantine-lower-priority":
        for family_id, splits in conflicting.items():
            preferred = max(splits, key=lambda split: priority[split])
            preferred_split_by_family[str(family_id)] = preferred
            remove_mask |= (
                external["joint_fv_family_id"].eq(family_id)
                & ~external["external_split"].eq(preferred)
            )
    removed = external[remove_mask].copy()
    if not removed.empty:
        removed["retained_family_split"] = removed[
            "joint_fv_family_id"
        ].map(preferred_split_by_family)
        removed["required_action"] = (
            "remove_from_original_external_split_before_model_training"
        )
    kept = external[~remove_mask].copy()
    dataframe_to_csv(removed, removed_path)
    dataframe_to_csv(kept, sanitized_path)

    after_sets = (
        kept.groupby("joint_fv_family_id")["external_split"]
        .agg(lambda values: set(values.astype(str)))
    )
    after_conflicts = after_sets[after_sets.map(len).gt(1)]
    train_eval = sum(
        "train" in splits
        and bool({"validation", "test"}.intersection(splits))
        for splits in after_conflicts
    )
    validation_test = sum(
        {"validation", "test"}.issubset(splits)
        for splits in after_conflicts
    )
    summary = {
        "n_external_direct_fv_families_before": int(
            external["joint_fv_family_id"].nunique()
        ),
        "n_external_direct_fv_families_with_multiple_splits_before": int(
            len(conflicting)
        ),
        "n_external_rows_removed_by_priority": int(len(removed)),
        "n_external_direct_fv_families_after": int(
            kept["joint_fv_family_id"].nunique()
        ),
        "n_external_direct_fv_families_with_multiple_splits_after": int(
            len(after_conflicts)
        ),
        "external_direct_pair_train_eval_conflicts_after": int(train_eval),
        "external_direct_pair_validation_test_conflicts_after": int(
            validation_test
        ),
        "external_reference_conflict_action": action,
        "external_conflict_members_csv": str(conflict_member_path),
        "external_rows_to_remove_csv": str(removed_path),
        "sanitized_external_manifest_csv": str(sanitized_path),
    }
    return kept, summary


def build_family_components(
    arms: pd.DataFrame,
    *,
    use_hcdr3_family_edge: bool,
) -> pd.DataFrame:
    work = arms.reset_index(drop=True).copy()
    union_find = UnionFind(len(work))

    connect_on_key(
        union_find,
        work["therapeutic_id"].astype(str).tolist(),
    )
    connect_on_key(
        union_find,
        work["pair_hash"].astype(str).tolist(),
    )
    connect_on_key(
        union_find,
        work["joint_fv_family_id"].astype(str).tolist(),
    )

    first_alias: Dict[str, int] = {}
    for index, raw_aliases in enumerate(work["therapeutic_aliases"]):
        try:
            aliases = json.loads(str(raw_aliases))
        except Exception:
            aliases = []
        for alias in aliases:
            key = normalized_name(alias)
            if len(key) < 4:
                continue
            if key in first_alias:
                union_find.union(index, first_alias[key])
            else:
                first_alias[key] = index

    # Kept as a blank compatibility column.  The former VH95-cluster +
    # identical-HCDR3 rule was a VH-only transitive edge and could merge
    # unrelated light chains.  v4 intentionally does not create that edge.
    work["heavy95_hcdr3_family"] = ""

    members: Dict[int, List[int]] = defaultdict(list)
    for index in range(len(work)):
        members[union_find.find(index)].append(index)
    component_by_index: Dict[int, str] = {}
    for indices in members.values():
        sample_ids = sorted(
            work.loc[indices, "sample_id"].astype(str).tolist()
        )
        component_id = "thera_cc_" + short_hash("|".join(sample_ids), 16)
        for index in indices:
            component_by_index[index] = component_id
    work["thera_component_id"] = [
        component_by_index[index] for index in range(len(work))
    ]
    return work


def add_external_constraints(
    arms: pd.DataFrame,
    external: pd.DataFrame,
    *,
    conflict_action: str,
    conflict_path: Path,
    quarantined_arms_path: Optional[Path] = None,
    external_reference_summary: Optional[Mapping[str, Any]] = None,
) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, Any]]:
    work = arms.copy()
    reference_summary = dict(external_reference_summary or {})
    if external.empty:
        work["external_matching_splits"] = ""
        work["external_matching_sources"] = ""
        if quarantined_arms_path is not None:
            dataframe_to_csv(work.iloc[0:0].copy(), quarantined_arms_path)
        return work, {}, {
            **reference_summary,
            "n_external_rows": 0,
            "n_external_joint_fv_families": 0,
            "n_external_joint_fv_families_with_multiple_splits": 0,
            "n_thera_components_linked_to_external": 0,
            "n_thera_components_with_conflicting_external_splits": 0,
            "n_unresolved_thera_external_split_conflicts": 0,
            "n_quarantined_arms_for_external_conflict": 0,
        }

    split_by_joint_family: Dict[str, Set[str]] = defaultdict(set)
    source_by_joint_family: Dict[str, Set[str]] = defaultdict(set)
    for row in external.itertuples(index=False):
        split_by_joint_family[str(row.joint_fv_family_id)].add(
            str(row.external_split)
        )
        source_by_joint_family[str(row.joint_fv_family_id)].add(
            str(row.external_source)
        )

    component_splits: Dict[str, Set[str]] = defaultdict(set)
    component_sources: Dict[str, Set[str]] = defaultdict(set)
    row_splits: List[str] = []
    row_sources: List[str] = []
    for row in work.itertuples(index=False):
        splits = split_by_joint_family.get(
            str(row.joint_fv_family_id), set()
        )
        sources = source_by_joint_family.get(
            str(row.joint_fv_family_id), set()
        )
        row_splits.append(";".join(sorted(splits)))
        row_sources.append(";".join(sorted(sources)))
        component_splits[str(row.thera_component_id)].update(splits)
        component_sources[str(row.thera_component_id)].update(sources)
    work["external_matching_splits"] = row_splits
    work["external_matching_sources"] = row_sources

    conflicts = {
        component: splits
        for component, splits in component_splits.items()
        if len(splits) > 1
    }
    conflict_rows: List[Dict[str, Any]] = []
    for component, splits in sorted(conflicts.items()):
        subset = work[work["thera_component_id"].eq(component)]
        conflict_rows.append(
            {
                "thera_component_id": component,
                "external_splits": ";".join(sorted(splits)),
                "external_sources": ";".join(
                    sorted(component_sources.get(component, set()))
                ),
                "n_arms": int(len(subset)),
                "therapeutics": ";".join(
                    sorted(subset["therapeutic"].astype(str).unique())
                ),
            }
        )
    dataframe_to_csv(pd.DataFrame(conflict_rows), conflict_path)
    if conflicts and conflict_action == "fail":
        raise RuntimeError(
            f"{len(conflicts)} Thera components connect to multiple external "
            f"splits. Inspect {conflict_path}. Resolve the global split or "
            "rerun with --external-conflict-action quarantine."
        )

    quarantined_components = set(conflicts) if conflict_action == "quarantine" else set()
    if quarantined_components:
        quarantined_arms = work[
            work["thera_component_id"].isin(quarantined_components)
        ].copy()
        if quarantined_arms_path is not None:
            dataframe_to_csv(quarantined_arms, quarantined_arms_path)
        work = work[
            ~work["thera_component_id"].isin(quarantined_components)
        ].copy()
    elif quarantined_arms_path is not None:
        dataframe_to_csv(work.iloc[0:0].copy(), quarantined_arms_path)

    fixed: Dict[str, str] = {}
    for component, splits in component_splits.items():
        if component in quarantined_components or not splits:
            continue
        fixed[component] = next(iter(splits))

    n_external_ambiguous = sum(
        len(splits) > 1 for splits in split_by_joint_family.values()
    )
    summary = {
        **reference_summary,
        "n_external_rows": int(len(external)),
        "n_external_joint_fv_families": int(
            external["joint_fv_family_id"].nunique()
        ),
        "n_external_joint_fv_families_with_multiple_splits": int(
            n_external_ambiguous
        ),
        "n_thera_components_linked_to_external": int(len(fixed)),
        "n_thera_components_with_conflicting_external_splits": int(
            len(conflicts)
        ),
        "n_unresolved_thera_external_split_conflicts": int(
            0 if conflict_action == "quarantine" else len(conflicts)
        ),
        "n_quarantined_arms_for_external_conflict": int(
            arms["thera_component_id"].isin(quarantined_components).sum()
        ),
    }
    return work, fixed, summary


def recalculate_sample_weights(arms: pd.DataFrame) -> pd.DataFrame:
    work = arms.copy()
    counts = work.groupby("therapeutic_id")["sample_id"].transform("size")
    work["eligible_n_arms"] = counts.astype(int)
    work["sample_weight"] = 1.0 / counts.clip(lower=1).astype(float)
    return work


def choose_top_categories(
    arms: pd.DataFrame,
    column: str,
    maximum: int,
    minimum_total: float,
) -> List[str]:
    weighted = (
        arms.groupby(column, dropna=False)["sample_weight"]
        .sum()
        .sort_values(ascending=False)
    )
    categories = [
        str(category)
        for category, total in weighted.items()
        if str(category) != "unknown" and float(total) >= minimum_total
    ]
    return categories[:maximum]


def make_balance_rows(
    arms: pd.DataFrame,
    *,
    maximum_target_features: int,
    maximum_company_features: int,
    minimum_category_total: float,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    top_targets = choose_top_categories(
        arms,
        "target_category",
        maximum_target_features,
        minimum_category_total,
    )
    top_companies = choose_top_categories(
        arms,
        "company_category",
        maximum_company_features,
        minimum_category_total,
    )

    rows: List[Dict[str, float]] = []
    for row in arms.itertuples(index=False):
        weight = float(row.sample_weight)
        features: Dict[str, float] = {
            "arms": 1.0,
            "therapeutic_equivalent": weight,
            f"format:{row.format_class}": weight,
            f"humanness:{row.humanness_class}": weight,
            f"light_locus:{row.light_locus}": weight,
            f"clinical_stage:{row.clinical_stage}": weight,
            f"year:{row.year_proposed_bin}": weight,
        }
        if row.is_approved_mask:
            features[
                "approved:positive" if row.is_approved else "approved:negative"
            ] = weight
        if row.is_active_mask:
            features[
                "active:positive" if row.is_active else "active:negative"
            ] = weight
        if row.target_category in top_targets:
            features[f"target:{row.target_category}"] = weight
        if row.company_category in top_companies:
            features[f"company:{row.company_category}"] = weight
        rows.append(features)

    all_features = sorted(
        {feature for row in rows for feature in row}
    )
    matrix = pd.DataFrame(
        [
            {feature: row.get(feature, 0.0) for feature in all_features}
            for row in rows
        ],
        index=arms.index,
    )
    matrix.insert(0, "thera_component_id", arms["thera_component_id"])
    component = matrix.groupby("thera_component_id", sort=True).sum()
    component["components"] = 1.0

    feature_weights: Dict[str, float] = {}
    for feature in component.columns:
        if feature == "arms":
            feature_weights[feature] = 6.0
        elif feature == "therapeutic_equivalent":
            feature_weights[feature] = 6.0
        elif feature == "components":
            feature_weights[feature] = 2.5
        elif feature.startswith(("approved:", "active:")):
            feature_weights[feature] = 2.0
        elif feature.startswith(("humanness:", "format:", "light_locus:")):
            feature_weights[feature] = 1.0
        elif feature.startswith(("clinical_stage:", "year:")):
            feature_weights[feature] = 0.35
        elif feature.startswith(("target:", "company:")):
            feature_weights[feature] = 0.08
        else:
            feature_weights[feature] = 0.25
    return component, feature_weights


def validate_fractions(
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
) -> Dict[str, float]:
    fractions = {
        "train": train_fraction,
        "validation": validation_fraction,
        "test": test_fraction,
    }
    if any(value <= 0.0 for value in fractions.values()):
        raise ValueError("All split fractions must be positive")
    if not math.isclose(
        sum(fractions.values()), 1.0, rel_tol=0.0, abs_tol=1e-9
    ):
        raise ValueError(
            f"Split fractions must sum to 1.0, received {fractions}"
        )
    return fractions


def assignment_counts(
    assignment: np.ndarray,
    component_values: np.ndarray,
    n_splits: int,
) -> np.ndarray:
    counts = np.zeros(
        (n_splits, component_values.shape[1]), dtype=np.float64
    )
    for component_index, split_index in enumerate(assignment):
        if split_index >= 0:
            counts[split_index] += component_values[component_index]
    return counts


def objective_from_counts(
    counts: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    *,
    component_feature_index: int,
    minimum_components: int,
    minimum_eval_label_count: float,
    feature_names: Sequence[str],
    split_names: Sequence[str],
) -> float:
    denominators = np.maximum(targets, 1.0)
    residual = (counts - targets) / denominators
    score = float(np.sum((residual * residual) * weights[None, :]))

    for split_index, split_name in enumerate(split_names):
        n_components = counts[split_index, component_feature_index]
        if n_components < minimum_components:
            score += 5000.0 * (minimum_components - n_components) ** 2
        if split_name in {"validation", "test"}:
            for feature in (
                "approved:positive",
                "approved:negative",
                "active:positive",
                "active:negative",
            ):
                if feature not in feature_names:
                    continue
                feature_index = feature_names.index(feature)
                observed = counts[split_index, feature_index]
                if observed < minimum_eval_label_count:
                    score += (
                        500.0
                        * (minimum_eval_label_count - observed) ** 2
                    )
    return score


def optimize_component_assignment(
    component_features: pd.DataFrame,
    feature_weights: Mapping[str, float],
    split_fractions: Mapping[str, float],
    *,
    fixed_assignment: Optional[Mapping[str, str]],
    restarts: int,
    local_steps: int,
    seed: int,
    minimum_components: int,
    minimum_eval_label_count: float,
) -> Tuple[Dict[str, str], float]:
    components = component_features.index.astype(str).tolist()
    feature_names = component_features.columns.astype(str).tolist()
    split_names = list(split_fractions)
    split_to_index = {
        split_name: index for index, split_name in enumerate(split_names)
    }
    values = component_features.to_numpy(dtype=np.float64, copy=True)
    weights = np.asarray(
        [feature_weights[name] for name in feature_names],
        dtype=np.float64,
    )
    fractions = np.asarray(
        [split_fractions[name] for name in split_names],
        dtype=np.float64,
    )
    totals = values.sum(axis=0)
    targets = fractions[:, None] * totals[None, :]
    component_feature_index = feature_names.index("components")
    fixed_assignment = dict(fixed_assignment or {})

    invalid_fixed = {
        component: split
        for component, split in fixed_assignment.items()
        if split not in split_to_index
    }
    if invalid_fixed:
        raise ValueError(
            f"Fixed assignments reference unsupported splits: {invalid_fixed}"
        )
    component_to_index = {
        component: index for index, component in enumerate(components)
    }
    unknown_fixed = sorted(
        set(fixed_assignment).difference(component_to_index)
    )
    if unknown_fixed:
        raise ValueError(
            f"Fixed assignments reference unknown components: "
            f"{unknown_fixed[:10]}"
        )

    fixed_indices = {
        component_to_index[component]: split_to_index[split]
        for component, split in fixed_assignment.items()
    }
    movable = [
        index for index in range(len(components)) if index not in fixed_indices
    ]
    rng_master = np.random.default_rng(seed)
    best_assignment: Optional[np.ndarray] = None
    best_score = float("inf")

    arm_feature_index = (
        feature_names.index("arms")
        if "arms" in feature_names
        else component_feature_index
    )

    for restart in range(restarts):
        rng = np.random.default_rng(
            int(rng_master.integers(0, np.iinfo(np.int64).max))
        )
        assignment = np.full(len(components), -1, dtype=np.int64)
        counts = np.zeros_like(targets)
        for component_index, split_index in fixed_indices.items():
            assignment[component_index] = split_index
            counts[split_index] += values[component_index]

        order = sorted(
            movable,
            key=lambda index: (
                -values[index, arm_feature_index],
                float(rng.random()),
            ),
        )
        for component_index in order:
            choices: List[Tuple[float, float, int]] = []
            for split_index in range(len(split_names)):
                proposal = counts.copy()
                proposal[split_index] += values[component_index]
                score = objective_from_counts(
                    proposal,
                    targets,
                    weights,
                    component_feature_index=component_feature_index,
                    minimum_components=minimum_components,
                    minimum_eval_label_count=minimum_eval_label_count,
                    feature_names=feature_names,
                    split_names=split_names,
                )
                choices.append((score, float(rng.random()), split_index))
            _, _, chosen = min(choices)
            assignment[component_index] = chosen
            counts[chosen] += values[component_index]

        score = objective_from_counts(
            counts,
            targets,
            weights,
            component_feature_index=component_feature_index,
            minimum_components=minimum_components,
            minimum_eval_label_count=minimum_eval_label_count,
            feature_names=feature_names,
            split_names=split_names,
        )
        if score < best_score:
            best_score = score
            best_assignment = assignment.copy()

    if best_assignment is None:
        raise RuntimeError("Split optimization produced no assignment")

    assignment = best_assignment.copy()
    counts = assignment_counts(assignment, values, len(split_names))
    rng = np.random.default_rng(seed + 1000003)
    movable_array = np.asarray(movable, dtype=np.int64)
    for _ in range(local_steps):
        if len(movable_array) == 0:
            break
        if len(movable_array) >= 2 and rng.random() < 0.35:
            left, right = rng.choice(movable_array, size=2, replace=False)
            left = int(left)
            right = int(right)
            split_left = int(assignment[left])
            split_right = int(assignment[right])
            if split_left == split_right:
                continue
            proposal = counts.copy()
            proposal[split_left] -= values[left]
            proposal[split_right] -= values[right]
            proposal[split_left] += values[right]
            proposal[split_right] += values[left]
            proposed_score = objective_from_counts(
                proposal,
                targets,
                weights,
                component_feature_index=component_feature_index,
                minimum_components=minimum_components,
                minimum_eval_label_count=minimum_eval_label_count,
                feature_names=feature_names,
                split_names=split_names,
            )
            if proposed_score + 1e-12 < best_score:
                assignment[left], assignment[right] = (
                    assignment[right],
                    assignment[left],
                )
                counts = proposal
                best_score = proposed_score
        else:
            component_index = int(rng.choice(movable_array))
            old_split = int(assignment[component_index])
            candidate_splits = [
                index
                for index in range(len(split_names))
                if index != old_split
            ]
            new_split = int(rng.choice(candidate_splits))
            proposal = counts.copy()
            proposal[old_split] -= values[component_index]
            proposal[new_split] += values[component_index]
            proposed_score = objective_from_counts(
                proposal,
                targets,
                weights,
                component_feature_index=component_feature_index,
                minimum_components=minimum_components,
                minimum_eval_label_count=minimum_eval_label_count,
                feature_names=feature_names,
                split_names=split_names,
            )
            if proposed_score + 1e-12 < best_score:
                assignment[component_index] = new_split
                counts = proposal
                best_score = proposed_score

    result = {
        component: split_names[int(assignment[index])]
        for index, component in enumerate(components)
    }
    for component, expected_split in fixed_assignment.items():
        if result.get(component) != expected_split:
            raise AssertionError(
                f"Fixed component {component} moved from {expected_split} "
                f"to {result.get(component)}"
            )
    return result, float(best_score)


def overlap_values(df: pd.DataFrame, key: str, split_key: str) -> List[str]:
    if key not in df.columns or split_key not in df.columns:
        return []
    subset = df[[key, split_key]].copy()
    subset[key] = subset[key].fillna("").astype(str)
    subset = subset[subset[key].ne("")]
    counts = subset.groupby(key)[split_key].nunique()
    return sorted(counts[counts > 1].index.astype(str).tolist())


def build_split_statistics(
    arms: pd.DataFrame,
    split_column: str,
    split_names: Sequence[str],
) -> pd.DataFrame:
    records: List[Dict[str, Any]] = []

    def add(metric: str, category: str, series: pd.Series) -> None:
        row: Dict[str, Any] = {"metric": metric, "category": category}
        for split in split_names:
            row[split] = float(series.get(split, 0.0))
        row["total"] = float(sum(row[split] for split in split_names))
        records.append(row)

    add(
        "count",
        "arms",
        arms.groupby(split_column).size(),
    )
    add(
        "count",
        "therapeutics",
        arms.groupby(split_column)["therapeutic_id"].nunique(),
    )
    add(
        "count",
        "components",
        arms.groupby(split_column)["thera_component_id"].nunique(),
    )
    for column in (
        "format_class",
        "humanness_class",
        "light_locus",
        "clinical_stage",
        "year_proposed_bin",
    ):
        for category, subset in arms.groupby(column, dropna=False):
            add(
                column,
                str(category),
                subset.groupby(split_column)["sample_weight"].sum(),
            )
    for label in ("is_approved", "is_active"):
        mask = f"{label}_mask"
        known = arms[arms[mask].eq(1)]
        for value, category in ((1, "positive"), (0, "negative")):
            subset = known[known[label].eq(value)]
            add(
                label,
                category,
                subset.groupby(split_column)["sample_weight"].sum(),
            )
    return pd.DataFrame(records)


def audit_main_split(
    arms: pd.DataFrame,
    external: pd.DataFrame,
    external_summary: Mapping[str, Any],
) -> Dict[str, Any]:
    checks: Dict[str, List[str]] = {}
    hard_keys = {
        "therapeutic": "therapeutic_id",
        "component": "thera_component_id",
        "direct_joint_fv_family": "joint_fv_family_id",
        "exact_paired_sequence": "pair_hash",
        "alias_family": "alias_family_key",
    }
    for label, key in hard_keys.items():
        if key == "alias_family_key":
            alias_records: List[Dict[str, str]] = []
            for row in arms.itertuples(index=False):
                try:
                    aliases = json.loads(str(row.therapeutic_aliases))
                except Exception:
                    aliases = []
                for alias in aliases:
                    alias_records.append(
                        {"alias_family_key": alias, "split": row.split}
                    )
            alias_df = pd.DataFrame(alias_records)
            values = (
                overlap_values(alias_df, key, "split")
                if not alias_df.empty
                else []
            )
        else:
            values = overlap_values(arms, key, "split")
        checks[label] = values

    bispecific = arms[arms["declared_n_arms"].gt(1)]
    bispecific_violations = overlap_values(
        bispecific, "therapeutic_id", "split"
    )
    exact_heavy_overlap = overlap_values(arms, "heavy_seq", "split")
    exact_light_overlap = overlap_values(arms, "light_seq", "split")

    external_mismatches: List[str] = []
    if not external.empty:
        for row in arms.itertuples(index=False):
            matching = {
                normalize_split(value)
                for value in str(row.external_matching_splits).split(";")
                if normalize_split(value)
            }
            if matching and str(row.split) not in matching:
                external_mismatches.append(str(row.sample_id))

    hard_overlap_counts = {
        f"{label}_cross_split_overlap": len(values)
        for label, values in checks.items()
    }
    hard_pass = (
        all(value == 0 for value in hard_overlap_counts.values())
        and len(bispecific_violations) == 0
        and len(external_mismatches) == 0
        and int(
            external_summary.get(
                "n_unresolved_thera_external_split_conflicts", 0
            )
        )
        == 0
        and int(
            external_summary.get(
                "n_external_direct_fv_families_with_multiple_splits_after",
                0,
            )
        )
        == 0
        and int(
            external_summary.get(
                "external_direct_pair_train_eval_conflicts_after", 0
            )
        )
        == 0
        and int(
            external_summary.get(
                "external_direct_pair_validation_test_conflicts_after", 0
            )
        )
        == 0
    )
    audit = {
        "schema_version": "therasabdab_component_split_v4.0",
        "passed": bool(hard_pass),
        **hard_overlap_counts,
        "bispecific_arm_split_violations": len(bispecific_violations),
        "external_assignment_mismatches": len(external_mismatches),
        "cross_source_train_test_conflicts": int(
            len(external_mismatches)
            + external_summary.get(
                "external_direct_pair_train_eval_conflicts_after", 0
            )
        ),
        "external_constraints": dict(external_summary),
        "informational_single_chain_exact_overlap": {
            "heavy_sequence_cross_split": len(exact_heavy_overlap),
            "light_sequence_cross_split": len(exact_light_overlap),
            "note": (
                "Single-chain overlaps are reported but are not hard edges. "
                "The hard family unit is paired VH/VL, except for the explicit "
                "95%-VH plus identical-HCDR3 family rule."
            ),
        },
        "examples": {
            **{
                f"{label}_overlap": values[:20]
                for label, values in checks.items()
                if values
            },
            "bispecific_violations": bispecific_violations[:20],
            "external_assignment_mismatches": external_mismatches[:20],
        },
    }
    return audit


def summarize_qc(all_arms: pd.DataFrame) -> Dict[str, Any]:
    reason_counter: Counter[str] = Counter()
    for reason_text in all_arms.loc[
        ~all_arms["eligible"], "eligibility_reason"
    ].astype(str):
        for reason in reason_text.split(";"):
            if reason:
                reason_counter[reason] += 1
    return {
        "n_source_rows": int(all_arms["source_row_index"].nunique()),
        "n_expanded_arms": int(len(all_arms)),
        "n_eligible_arms_before_external_constraints": int(
            all_arms["eligible"].sum()
        ),
        "n_ineligible_arms": int((~all_arms["eligible"]).sum()),
        "n_therapeutics_with_second_arm": int(
            all_arms.loc[
                all_arms["declared_n_arms"].gt(1),
                "therapeutic_id",
            ].nunique()
        ),
        "ineligibility_reasons": dict(reason_counter.most_common()),
    }


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare strict direct-paired-Fv component splits from "
            "Thera-SAbDab."
        )
    )
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--cluster-backend",
        choices=("mmseqs", "exact"),
        default="mmseqs",
    )
    parser.add_argument("--mmseqs-bin", default="mmseqs")
    parser.add_argument(
        "--mmseqs-max-seqs",
        type=int,
        default=10000,
        help=(
            "Maximum MMseqs2 prefilter/alignment candidates per query. "
            "The run fails closed if any accepted query reaches this cap."
        ),
    )
    parser.add_argument("--cluster-identity", type=float, default=0.90)
    parser.add_argument("--cluster-coverage", type=float, default=0.90)
    parser.add_argument(
        "--heavy-family-identity",
        type=float,
        default=0.95,
        help=(
            "Deprecated v3 compatibility option; v4 does not create a "
            "VH-only family edge."
        ),
    )
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument(
        "--anarci-mode",
        choices=("required", "optional", "off"),
        default="required",
    )
    parser.add_argument("--anarci-batch-size", type=int, default=128)
    parser.add_argument("--minimum-anarci-coverage", type=float, default=0.80)
    parser.add_argument("--min-heavy-length", type=int, default=80)
    parser.add_argument("--max-heavy-length", type=int, default=180)
    parser.add_argument("--min-light-length", type=int, default=70)
    parser.add_argument("--max-light-length", type=int, default=160)
    parser.add_argument(
        "--disable-hcdr3-family-edge",
        action="store_true",
        help=(
            "Deprecated v3 compatibility switch. v4 always disables the "
            "VH-only HCDR3 family edge and requires a directly matched VL."
        ),
    )
    parser.add_argument("--train-fraction", type=float, default=0.80)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--split-restarts", type=int, default=256)
    parser.add_argument("--local-steps", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--minimum-components-per-split", type=int, default=3)
    parser.add_argument("--minimum-eval-label-count", type=float, default=2.0)
    parser.add_argument(
        "--max-component-fraction",
        type=float,
        default=0.05,
        help=(
            "Fail if the largest sequence-family component exceeds this "
            "fraction of eligible arms."
        ),
    )
    parser.add_argument("--maximum-target-features", type=int, default=20)
    parser.add_argument("--maximum-company-features", type=int, default=12)
    parser.add_argument("--minimum-category-total", type=float, default=5.0)
    parser.add_argument("--n-cv-folds", type=int, default=5)
    parser.add_argument(
        "--external-manifest",
        action="append",
        default=[],
        metavar="SOURCE=PATH",
        help=(
            "External paired-Fv CSV with a split column. Repeat for OAS, "
            "SAbDab or other sources."
        ),
    )
    parser.add_argument(
        "--external-split-csv",
        action="append",
        default=[],
        metavar="SOURCE:SPLIT=PATH",
        help=(
            "External paired-Fv CSV whose split is supplied in the argument."
        ),
    )
    parser.add_argument(
        "--external-reference-conflict-action",
        choices=("fail", "quarantine-lower-priority"),
        default="fail",
        help=(
            "How to handle directly verified joint-Fv families already "
            "spanning external splits. quarantine-lower-priority retains "
            "test over validation over train and writes every removed source "
            "row to quarantine/external_reference_rows_to_remove.csv."
        ),
    )
    parser.add_argument(
        "--external-conflict-action",
        choices=("fail", "quarantine"),
        default="fail",
        help=(
            "How to handle a Thera component that links to multiple sanitized "
            "external splits."
        ),
    )
    return parser


def validate_args(args: argparse.Namespace) -> Dict[str, float]:
    input_path = Path(args.input_csv)
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    fractions = validate_fractions(
        args.train_fraction,
        args.validation_fraction,
        args.test_fraction,
    )
    for name in (
        "cluster_identity",
        "cluster_coverage",
        "heavy_family_identity",
        "minimum_anarci_coverage",
    ):
        value = float(getattr(args, name))
        if not 0.0 < value <= 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must be in (0, 1]")
    if args.heavy_family_identity < args.cluster_identity:
        raise ValueError(
            "--heavy-family-identity must be >= --cluster-identity"
        )
    if args.threads < 1:
        raise ValueError("--threads must be >= 1")
    if args.mmseqs_max_seqs < 1:
        raise ValueError("--mmseqs-max-seqs must be >= 1")
    if args.split_restarts < 1:
        raise ValueError("--split-restarts must be >= 1")
    if args.local_steps < 0:
        raise ValueError("--local-steps must be >= 0")
    if args.n_cv_folds < 0 or args.n_cv_folds == 1:
        raise ValueError("--n-cv-folds must be 0 or >= 2")
    if args.minimum_components_per_split < 1:
        raise ValueError("--minimum-components-per-split must be >= 1")
    if not 0.0 < args.max_component_fraction < 1.0:
        raise ValueError("--max-component-fraction must be in (0, 1)")
    if args.cluster_backend == "exact":
        print(
            "[WARN] exact backend detects only identical paired sequences and "
            "is not suitable for the final 90%-identity split.",
            file=sys.stderr,
            flush=True,
        )
    return fractions


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    fractions = validate_args(args)

    input_path = Path(args.input_csv)
    out_dir = Path(args.out_dir)
    cluster_dir = out_dir / "clusters"
    audit_dir = out_dir / "audits"
    quarantine_dir = out_dir / "quarantine"
    out_dir.mkdir(parents=True, exist_ok=True)
    cluster_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    quarantine_dir.mkdir(parents=True, exist_ok=True)

    print(f"[READ] {input_path}", flush=True)
    raw = pd.read_csv(
        input_path,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )
    arms = expand_thera_arms(raw)
    arms = aa20_qc(
        arms,
        min_heavy_length=args.min_heavy_length,
        max_heavy_length=args.max_heavy_length,
        min_light_length=args.min_light_length,
        max_light_length=args.max_light_length,
    )
    arms = add_anarci_annotations(
        arms,
        mode=args.anarci_mode,
        batch_size=args.anarci_batch_size,
        minimum_coverage=args.minimum_anarci_coverage,
    )
    qc_summary = summarize_qc(arms)
    dataframe_to_csv(arms, out_dir / "thera_clean_arms.csv")
    dataframe_to_csv(
        arms[~arms["eligible"]].copy(),
        quarantine_dir / "ineligible_arms.csv",
    )
    eligible = arms[arms["eligible"]].copy().reset_index(drop=True)
    if eligible.empty:
        raise RuntimeError("No eligible conventional VH/VL arms remain")
    eligible = recalculate_sample_weights(eligible)

    external, external_inputs = load_external_references(
        args.external_manifest,
        args.external_split_csv,
    )
    thera_records = eligible[
        ["sample_id", "heavy_seq", "light_seq", "pair_hash"]
    ].copy()
    thera_records["record_id"] = (
        "thera:" + thera_records["sample_id"].astype(str)
    )
    thera_records["record_kind"] = "thera"
    thera_records["external_source"] = ""
    thera_records["external_split"] = ""
    external_records = external[
        [
            "external_id",
            "heavy_seq",
            "light_seq",
            "pair_hash",
            "external_source",
            "external_split",
        ]
    ].copy()
    external_records["record_id"] = external_records[
        "external_id"
    ].astype(str)
    external_records["record_kind"] = "external"
    combined_records = pd.concat(
        [
            thera_records[
                [
                    "record_id",
                    "record_kind",
                    "heavy_seq",
                    "light_seq",
                    "pair_hash",
                    "external_source",
                    "external_split",
                ]
            ],
            external_records[
                [
                    "record_id",
                    "record_kind",
                    "heavy_seq",
                    "light_seq",
                    "pair_hash",
                    "external_source",
                    "external_split",
                ]
            ],
        ],
        ignore_index=True,
    )
    all_heavy = pd.concat(
        [eligible["heavy_seq"], external["heavy_seq"]],
        ignore_index=True,
    ).astype(str)
    all_light = pd.concat(
        [eligible["light_seq"], external["light_seq"]],
        ignore_index=True,
    ).astype(str)

    heavy_neighbors, heavy_direct_summary = direct_sequence_neighbors(
        all_heavy,
        label="heavy90",
        identity=args.cluster_identity,
        coverage=args.cluster_coverage,
        output_dir=cluster_dir,
        backend=args.cluster_backend,
        mmseqs_bin=args.mmseqs_bin,
        max_seqs=args.mmseqs_max_seqs,
        threads=args.threads,
    )
    light_neighbors, light_direct_summary = direct_sequence_neighbors(
        all_light,
        label="light90",
        identity=args.cluster_identity,
        coverage=args.cluster_coverage,
        output_dir=cluster_dir,
        backend=args.cluster_backend,
        mmseqs_bin=args.mmseqs_bin,
        max_seqs=args.mmseqs_max_seqs,
        threads=args.threads,
    )
    combined_records, joint_fv_summary = build_direct_joint_fv_families(
        combined_records,
        heavy_neighbors=heavy_neighbors,
        light_neighbors=light_neighbors,
        audit_dir=audit_dir,
    )
    joint_fv_summary["heavy_direct_search"] = heavy_direct_summary
    joint_fv_summary["light_direct_search"] = light_direct_summary
    json_dump(
        audit_dir / "direct_joint_fv_summary.json",
        joint_fv_summary,
    )

    family_by_record = combined_records.set_index("record_id")[
        "joint_fv_family_id"
    ].to_dict()
    eligible_record_ids = "thera:" + eligible["sample_id"].astype(str)
    eligible["joint_fv_family_id"] = eligible_record_ids.map(
        family_by_record
    )
    if eligible["joint_fv_family_id"].isna().any():
        raise AssertionError("Some Thera arms lack a direct joint-Fv family")
    eligible["pair_cluster_id"] = eligible["joint_fv_family_id"]
    # v3 compatibility columns; v4 never uses independent chain clusters.
    eligible["heavy_cluster_90_id"] = ""
    eligible["light_cluster_90_id"] = ""
    eligible["heavy_cluster_95_id"] = ""

    if not external.empty:
        external = external.copy()
        external["joint_fv_family_id"] = external[
            "external_id"
        ].map(family_by_record)
        if external["joint_fv_family_id"].isna().any():
            raise AssertionError(
                "Some external records lack a direct joint-Fv family"
            )
        external["pair_cluster_id"] = external["joint_fv_family_id"]
        external["heavy_cluster_90_id"] = ""
        external["light_cluster_90_id"] = ""
        dataframe_to_csv(
            external,
            audit_dir / "external_reference_pairs_before_resolution.csv",
        )
    external, external_reference_summary = (
        resolve_external_reference_conflicts(
            external,
            action=args.external_reference_conflict_action,
            conflict_path=audit_dir
            / "external_direct_joint_fv_conflicts.csv",
            removed_path=quarantine_dir
            / "external_reference_rows_to_remove.csv",
            sanitized_path=audit_dir
            / "external_reference_pairs_sanitized.csv",
        )
    )
    dataframe_to_csv(
        external,
        audit_dir / "external_reference_pairs.csv",
    )

    eligible = build_family_components(
        eligible,
        use_hcdr3_family_edge=False,
    )
    component_sizes_before = (
        eligible.groupby("thera_component_id")
        .agg(
            n_arms=("sample_id", "size"),
            n_therapeutics=("therapeutic_id", "nunique"),
            n_joint_fv_families=("joint_fv_family_id", "nunique"),
        )
        .reset_index()
        .sort_values(["n_arms", "n_therapeutics"], ascending=False)
    )
    dataframe_to_csv(
        component_sizes_before,
        audit_dir / "component_sizes_before_external_constraints.csv",
    )
    largest_component_ids = component_sizes_before.head(20)[
        "thera_component_id"
    ].astype(str)
    dataframe_to_csv(
        eligible[
            eligible["thera_component_id"].isin(largest_component_ids)
        ].sort_values(["thera_component_id", "therapeutic", "arm_id"]),
        audit_dir / "largest_component_members.csv",
    )
    largest_component_size_before = int(
        component_sizes_before["n_arms"].iloc[0]
    )
    largest_component_fraction_before = (
        largest_component_size_before / len(eligible)
    )
    if largest_component_fraction_before > args.max_component_fraction:
        raise RuntimeError(
            "Largest sequence-family component is too large for a reliable "
            f"split: {largest_component_size_before}/{len(eligible)}="
            f"{largest_component_fraction_before:.4f} > "
            f"{args.max_component_fraction:.4f}. Inspect "
            f"{audit_dir / 'largest_component_members.csv'} and the cluster "
            "maps before changing the threshold."
        )

    eligible, fixed_assignment, external_summary = add_external_constraints(
        eligible,
        external,
        conflict_action=args.external_conflict_action,
        conflict_path=quarantine_dir
        / "cross_source_conflicting_components.csv",
        quarantined_arms_path=quarantine_dir
        / "cross_source_conflicting_arms.csv",
        external_reference_summary=external_reference_summary,
    )
    if eligible.empty:
        raise RuntimeError(
            "All eligible arms were removed by external conflict quarantine"
        )
    eligible = recalculate_sample_weights(eligible)

    component_features, feature_weights = make_balance_rows(
        eligible,
        maximum_target_features=args.maximum_target_features,
        maximum_company_features=args.maximum_company_features,
        minimum_category_total=args.minimum_category_total,
    )
    minimum_components = min(
        args.minimum_components_per_split,
        max(1, len(component_features) // len(MAIN_SPLITS)),
    )
    assignment, objective = optimize_component_assignment(
        component_features,
        feature_weights,
        fractions,
        fixed_assignment=fixed_assignment,
        restarts=args.split_restarts,
        local_steps=args.local_steps,
        seed=args.seed,
        minimum_components=minimum_components,
        minimum_eval_label_count=args.minimum_eval_label_count,
    )
    eligible["split"] = eligible["thera_component_id"].map(assignment)
    if eligible["split"].isna().any():
        raise AssertionError("Some eligible arms have no split assignment")

    statistics = build_split_statistics(
        eligible,
        "split",
        MAIN_SPLITS,
    )
    dataframe_to_csv(statistics, out_dir / "thera_split_statistics.csv")

    assignment_table = (
        eligible.groupby("thera_component_id", as_index=False)
        .agg(
            split=("split", "first"),
            n_arms=("sample_id", "size"),
            n_therapeutics=("therapeutic_id", "nunique"),
            n_joint_fv_families=("joint_fv_family_id", "nunique"),
            external_matching_splits=(
                "external_matching_splits",
                lambda values: ";".join(
                    sorted(
                        {
                            part
                            for value in values.astype(str)
                            for part in value.split(";")
                            if part
                        }
                    )
                ),
            ),
            therapeutics=(
                "therapeutic",
                lambda values: ";".join(sorted(set(values.astype(str)))),
            ),
        )
        .sort_values(["split", "n_arms"], ascending=[True, False])
    )
    dataframe_to_csv(
        assignment_table,
        out_dir / "thera_component_assignments.csv",
    )
    dataframe_to_csv(
        eligible.sort_values(["split", "therapeutic", "arm_id"]),
        out_dir / "thera_all_split_arms.csv",
    )
    for split in MAIN_SPLITS:
        part = eligible[eligible["split"].eq(split)].copy()
        part = part.sort_values(["therapeutic", "arm_id"])
        dataframe_to_csv(part, out_dir / f"thera_{split}.csv")

    cv_objective: Optional[float] = None
    if args.n_cv_folds >= 2:
        cv_splits = tuple(
            f"fold_{index}" for index in range(args.n_cv_folds)
        )
        cv_fractions = {
            split: 1.0 / args.n_cv_folds for split in cv_splits
        }
        cv_assignment, cv_objective = optimize_component_assignment(
            component_features,
            feature_weights,
            cv_fractions,
            fixed_assignment=None,
            restarts=args.split_restarts,
            local_steps=args.local_steps,
            seed=args.seed + 7919,
            minimum_components=min(
                args.minimum_components_per_split,
                max(1, len(component_features) // args.n_cv_folds),
            ),
            minimum_eval_label_count=0.0,
        )
        eligible["cv_fold"] = eligible["thera_component_id"].map(
            cv_assignment
        )
        cv_table = (
            eligible.groupby("thera_component_id", as_index=False)
            .agg(
                cv_fold=("cv_fold", "first"),
                n_arms=("sample_id", "size"),
                n_therapeutics=("therapeutic_id", "nunique"),
            )
            .sort_values(["cv_fold", "n_arms"], ascending=[True, False])
        )
        dataframe_to_csv(
            cv_table,
            out_dir / "thera_component_cv_folds.csv",
        )
        dataframe_to_csv(
            eligible.sort_values(["cv_fold", "therapeutic", "arm_id"]),
            out_dir / "thera_cv_arms.csv",
        )
        cv_stats = build_split_statistics(
            eligible,
            "cv_fold",
            cv_splits,
        )
        dataframe_to_csv(
            cv_stats,
            out_dir / "thera_cv_statistics.csv",
        )

    audit = audit_main_split(eligible, external, external_summary)
    audit["parameters"] = {
        "cluster_backend": args.cluster_backend,
        "cluster_identity": args.cluster_identity,
        "cluster_coverage": args.cluster_coverage,
        "mmseqs_max_seqs": args.mmseqs_max_seqs,
        "pair_edge_rule": (
            "direct_VH_identity_and_bidirectional_coverage_threshold_AND_"
            "direct_VL_identity_and_bidirectional_coverage_threshold"
        ),
        "deprecated_heavy_family_identity_ignored": (
            args.heavy_family_identity
        ),
        "anarci_mode": args.anarci_mode,
        "use_vh_only_hcdr3_family_edge": False,
        "external_reference_conflict_action": (
            args.external_reference_conflict_action
        ),
        "thera_external_conflict_action": args.external_conflict_action,
        "fractions": fractions,
        "seed": args.seed,
        "split_restarts": args.split_restarts,
        "local_steps": args.local_steps,
        "max_component_fraction": args.max_component_fraction,
    }
    audit["split_objective"] = objective
    audit["cv_objective"] = cv_objective
    audit["split_counts"] = {
        split: {
            "arms": int(eligible["split"].eq(split).sum()),
            "therapeutics": int(
                eligible.loc[
                    eligible["split"].eq(split), "therapeutic_id"
                ].nunique()
            ),
            "components": int(
                eligible.loc[
                    eligible["split"].eq(split), "thera_component_id"
                ].nunique()
            ),
        }
        for split in MAIN_SPLITS
    }
    json_dump(out_dir / "thera_split_audit.json", audit)

    summary = {
        "schema_version": "therasabdab_component_split_v4.0",
        "input_csv": str(input_path),
        "qc": qc_summary,
        "n_eligible_arms_final": int(len(eligible)),
        "n_eligible_therapeutics_final": int(
            eligible["therapeutic_id"].nunique()
        ),
        "n_components": int(eligible["thera_component_id"].nunique()),
        "largest_component_size": int(
            eligible.groupby("thera_component_id").size().max()
        ),
        "largest_component_fraction": float(
            eligible.groupby("thera_component_id").size().max()
            / len(eligible)
        ),
        "split_objective": objective,
        "cv_objective": cv_objective,
        "split_counts": audit["split_counts"],
        "external_inputs": external_inputs,
        "direct_joint_fv": joint_fv_summary,
        "external_constraints": external_summary,
        "audit_passed": bool(audit["passed"]),
    }
    json_dump(out_dir / "thera_split_summary.json", summary)

    if not audit["passed"]:
        raise RuntimeError(
            "Leakage audit failed. Inspect "
            f"{out_dir / 'thera_split_audit.json'}"
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(
        f"[DONE] Leakage audit passed. Outputs: {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
