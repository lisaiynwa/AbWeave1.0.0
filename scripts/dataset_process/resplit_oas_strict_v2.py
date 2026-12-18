#!/usr/bin/env python3
"""
Strict OAS paired VH/VL resplitting for XAbGen-D (v3.1).

This script rebuilds train/validation/test from a pre-final OAS candidate
manifest. It is intentionally fail-closed: if the requested dataset cannot be
constructed without relaxing a leakage or diversity requirement, it exits with
a non-zero status instead of emitting an apparently valid final manifest.

Default final standard
----------------------
1. Remove every row matching a SAbDab validation/test heavy OR light chain.
2. Deduplicate exact VH/VL pairs globally.
3. Build strict connected components from:
   heavy_cluster_id, light_cluster_id, pair_cluster_id, clonotype_hash.
4. Never split a strict component across train/validation/test.
5. Use at most 20 rows/strict component in validation and test.
6. In train, use strict components only as split ownership units and cap each
   joint pair_cluster_id at 200 rows. A strict component may be very large
   because single-chain equivalence relations percolate transitively; capping
   that graph component would discard valid, diverse joint VH/VL clusters.
7. Match IGK/IGL x HCDR3-length-bin distributions by integer quotas.
8. Require zero cross-split overlap for exact pairs, heavy clusters, light
   clusters, pair clusters, clonotypes, and strict components.
9. Require zero SAbDab held-out either-chain overlap in the final dataset.

The input must be the candidate manifest before the final 100k sampling. It
must contain precomputed SAbDab held-out heavy/light overlap flags. Do not use
the already sampled 100k manifest unless it still has enough rows after strict
filtering and component caps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


TRUE_VALUES = {"1", "true", "t", "yes", "y"}
FALSE_VALUES = {"", "0", "false", "f", "no", "n", "none", "nan", "na"}

DEFAULT_COLUMN_CANDIDATES: dict[str, tuple[str, ...]] = {
    "pair_hash": (
        "pair_hash",
        "vh_vl_pair_hash",
        "antibody_pair_hash",
        "exact_pair_hash",
    ),
    "heavy_cluster": (
        "heavy_cluster_id",
        "vh_cluster_id",
        "heavy_cluster",
        "vh_cluster",
    ),
    "light_cluster": (
        "light_cluster_id",
        "vl_cluster_id",
        "light_cluster",
        "vl_cluster",
    ),
    "pair_cluster": (
        "pair_cluster_id",
        "vh_vl_pair_cluster_id",
        "pair_cluster",
    ),
    "clonotype": (
        "clonotype_hash",
        "paired_clonotype_hash",
        "clonotype_id",
    ),
    "heldout_heavy": (
        "heldout_heavy_overlap",
        "sabdab_heldout_heavy_overlap",
        "heldout_vh_overlap",
        "sabdab_heavy_overlap",
    ),
    "heldout_light": (
        "heldout_light_overlap",
        "sabdab_heldout_light_overlap",
        "heldout_vl_overlap",
        "sabdab_light_overlap",
    ),
    "locus_light": (
        "locus_light",
        "light_locus",
        "vl_locus",
    ),
    "hcdr3_bin": (
        "hcdr3_bin",
        "cdrh3_bin",
        "h_cdr3_bin",
    ),
    "hcdr3_seq": (
        "CDRH3",
        "cdrh3",
        "h_cdr3",
        "hcdr3_aa",
    ),
    "heavy_seq": (
        "vh_seq",
        "heavy_seq",
        "sequence_alignment_aa_heavy",
        "sequence_aa_heavy",
    ),
    "light_seq": (
        "vl_seq",
        "light_seq",
        "sequence_alignment_aa_light",
        "sequence_aa_light",
    ),
}


@dataclass(frozen=True)
class ColumnMap:
    pair_hash: str
    heavy_cluster: str
    light_cluster: str
    pair_cluster: str
    clonotype: str
    heldout_heavy: str
    heldout_light: str
    locus_light: str
    hcdr3_bin: str | None
    hcdr3_seq: str | None
    donor: str | None


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = np.arange(n, dtype=np.int64)
        self.rank = np.zeros(n, dtype=np.int8)

    def find(self, x: int) -> int:
        parent = self.parent
        root = x
        while parent[root] != root:
            root = int(parent[root])
        while parent[x] != x:
            nxt = int(parent[x])
            parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        rank = self.rank
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Strictly decontaminate and re-split paired human OAS.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input-csv", required=True, help="Pre-final candidate CSV/CSV.GZ.")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--train-size", type=int, default=80_000)
    p.add_argument("--validation-size", type=int, default=10_000)
    p.add_argument("--test-size", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--pair-hash-col")
    p.add_argument("--heavy-cluster-col")
    p.add_argument("--light-cluster-col")
    p.add_argument("--pair-cluster-col")
    p.add_argument("--clonotype-col")
    p.add_argument("--heldout-heavy-col")
    p.add_argument("--heldout-light-col")
    p.add_argument("--light-locus-col")
    p.add_argument("--hcdr3-bin-col")
    p.add_argument("--hcdr3-seq-col")
    p.add_argument(
        "--donor-col",
        default=None,
        help="Globally unique donor identifier. Leave unset if donor IDs are local.",
    )
    p.add_argument(
        "--enforce-donor-disjoint",
        action="store_true",
        help="Add donor_col to strict components. Requires globally unique donor IDs.",
    )

    p.add_argument("--hcdr3-short-max", type=int, default=12)
    p.add_argument("--hcdr3-medium-max", type=int, default=17)
    p.add_argument(
        "--max-heldout-raw-component-size",
        type=int,
        default=200,
        help="Components larger than this are excluded from validation/test.",
    )
    p.add_argument(
        "--train-component-cap",
        type=int,
        default=200,
        help=(
            "Maximum selected rows per pair_cluster_id in train. The option "
            "name is retained for command-line compatibility with v3.0."
        ),
    )
    p.add_argument("--heldout-component-cap", type=int, default=20)

    p.add_argument(
        "--max-heldout-component-fraction",
        type=float,
        default=0.002,
        help="Audit threshold; 0.002 means 0.2%% of a held-out split.",
    )
    p.add_argument(
        "--max-heldout-top10-component-fraction",
        type=float,
        default=0.02,
        help="Audit threshold for the ten largest components combined.",
    )
    p.add_argument(
        "--max-train-component-fraction",
        type=float,
        default=0.005,
        help=(
            "Audit threshold for the largest selected pair_cluster_id in train. "
            "Strict connected-component concentration is reported but is not a "
            "train failure criterion because single-chain relations percolate."
        ),
    )
    p.add_argument(
        "--max-stratum-pp-difference",
        type=float,
        default=0.25,
        help="Maximum percentage-point difference between any two splits.",
    )
    p.add_argument(
        "--output-name",
        default="oas_human_paired_strict_v3_1",
        help="Basename used for the combined output manifest.",
    )
    p.add_argument(
        "--compression",
        choices=("gzip", "none"),
        default="gzip",
    )
    return p.parse_args()


def stable_hex(value: str, seed: int, digest_size: int = 8) -> str:
    payload = f"{seed}\0{value}".encode("utf-8")
    return hashlib.blake2b(payload, digest_size=digest_size).hexdigest()


def stable_int(value: str, seed: int) -> int:
    return int(stable_hex(value, seed, digest_size=8), 16)


def normalize_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def resolve_column(
    df: pd.DataFrame,
    explicit: str | None,
    role: str,
    *,
    required: bool = True,
) -> str | None:
    if explicit:
        if explicit not in df.columns:
            raise ValueError(f"--{role.replace('_', '-')}-col={explicit!r} is absent.")
        return explicit
    for name in DEFAULT_COLUMN_CANDIDATES.get(role, ()):
        if name in df.columns:
            return name
    if required:
        expected = ", ".join(DEFAULT_COLUMN_CANDIDATES.get(role, ()))
        raise ValueError(
            f"Cannot resolve {role!r}. Expected one of [{expected}] or an explicit option."
        )
    return None


def parse_bool_series(series: pd.Series, name: str) -> pd.Series:
    raw = normalize_text(series).str.lower()
    unknown = sorted(set(raw.unique()) - TRUE_VALUES - FALSE_VALUES)
    if unknown:
        preview = unknown[:10]
        raise ValueError(f"Column {name!r} has unrecognized booleans: {preview}")
    return raw.isin(TRUE_VALUES)


def normalize_locus(value: Any) -> str:
    x = str(value).strip().upper()
    mapping = {
        "K": "IGK",
        "KAPPA": "IGK",
        "IGK": "IGK",
        "L": "IGL",
        "LAMBDA": "IGL",
        "IGL": "IGL",
    }
    return mapping.get(x, x)


def aa_length(value: Any) -> int:
    return sum(ch.isalpha() for ch in str(value).strip())


def compute_pair_hash(df: pd.DataFrame) -> tuple[pd.Series, str]:
    heavy_col = resolve_column(df, None, "heavy_seq", required=True)
    light_col = resolve_column(df, None, "light_seq", required=True)
    assert heavy_col is not None and light_col is not None
    heavy = normalize_text(df[heavy_col]).str.upper().str.replace(r"\s+", "", regex=True)
    light = normalize_text(df[light_col]).str.upper().str.replace(r"\s+", "", regex=True)
    missing = heavy.eq("") | light.eq("")
    if missing.any():
        raise ValueError(
            f"Cannot compute pair_hash: {int(missing.sum())} rows have a missing VH or VL."
        )
    values = [
        hashlib.sha256(f"{h}|{l}".encode("utf-8")).hexdigest()
        for h, l in zip(heavy, light)
    ]
    return pd.Series(values, index=df.index, dtype="object"), "__computed_pair_hash"


def resolve_columns(df: pd.DataFrame, args: argparse.Namespace) -> ColumnMap:
    pair_hash = resolve_column(df, args.pair_hash_col, "pair_hash", required=False)
    if pair_hash is None:
        computed, pair_hash = compute_pair_hash(df)
        df[pair_hash] = computed

    hcdr3_bin = resolve_column(
        df, args.hcdr3_bin_col, "hcdr3_bin", required=False
    )
    hcdr3_seq = resolve_column(
        df,
        args.hcdr3_seq_col,
        "hcdr3_seq",
        required=hcdr3_bin is None,
    )

    donor = args.donor_col
    if donor is not None and donor not in df.columns:
        raise ValueError(f"--donor-col={donor!r} is absent.")
    if args.enforce_donor_disjoint and not donor:
        raise ValueError("--enforce-donor-disjoint requires --donor-col.")

    return ColumnMap(
        pair_hash=pair_hash,
        heavy_cluster=resolve_column(
            df, args.heavy_cluster_col, "heavy_cluster", required=True
        ),
        light_cluster=resolve_column(
            df, args.light_cluster_col, "light_cluster", required=True
        ),
        pair_cluster=resolve_column(
            df, args.pair_cluster_col, "pair_cluster", required=True
        ),
        clonotype=resolve_column(
            df, args.clonotype_col, "clonotype", required=True
        ),
        heldout_heavy=resolve_column(
            df, args.heldout_heavy_col, "heldout_heavy", required=True
        ),
        heldout_light=resolve_column(
            df, args.heldout_light_col, "heldout_light", required=True
        ),
        locus_light=resolve_column(
            df, args.light_locus_col, "locus_light", required=True
        ),
        hcdr3_bin=hcdr3_bin,
        hcdr3_seq=hcdr3_seq,
        donor=donor,
    )


def validate_group_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    problems: dict[str, int] = {}
    for col in columns:
        n_missing = int(normalize_text(df[col]).eq("").sum())
        if n_missing:
            problems[col] = n_missing
    if problems:
        raise ValueError(
            "Strict grouping columns contain missing values. Repair them upstream: "
            + json.dumps(problems, ensure_ascii=False)
        )


def largest_remainder(
    weights: Mapping[str, float | int],
    target: int,
) -> dict[str, int]:
    keys = sorted(weights)
    total = float(sum(float(weights[k]) for k in keys))
    if target < 0 or total <= 0:
        raise ValueError("Invalid largest-remainder inputs.")
    exact = {k: float(weights[k]) * target / total for k in keys}
    result = {k: int(math.floor(exact[k])) for k in keys}
    remainder = target - sum(result.values())
    order = sorted(keys, key=lambda k: (-(exact[k] - result[k]), k))
    for key in order[:remainder]:
        result[key] += 1
    return result


def quota_matrix(
    stratum_counts: Mapping[str, int],
    split_sizes: Mapping[str, int],
) -> dict[str, dict[str, int]]:
    total_target = sum(split_sizes.values())
    final_stratum = largest_remainder(stratum_counts, total_target)
    splits = list(split_sizes)
    strata = sorted(final_stratum)

    exact: dict[tuple[str, str], float] = {}
    matrix: dict[str, dict[str, int]] = {split: {} for split in splits}
    for stratum in strata:
        for split in splits:
            value = final_stratum[stratum] * split_sizes[split] / total_target
            exact[(stratum, split)] = value
            matrix[split][stratum] = int(math.floor(value))

    row_remaining = {
        s: final_stratum[s] - sum(matrix[split][s] for split in splits)
        for s in strata
    }
    col_remaining = {
        split: split_sizes[split] - sum(matrix[split].values())
        for split in splits
    }

    while sum(col_remaining.values()) > 0:
        candidates: list[tuple[float, str, str]] = []
        for stratum in strata:
            if row_remaining[stratum] <= 0:
                continue
            for split in splits:
                if col_remaining[split] <= 0:
                    continue
                frac = exact[(stratum, split)] - math.floor(exact[(stratum, split)])
                candidates.append((frac, stratum, split))
        if not candidates:
            raise RuntimeError("Failed to reconcile integer stratum quotas.")
        _, stratum, split = max(candidates, key=lambda x: (x[0], x[1], x[2]))
        matrix[split][stratum] += 1
        row_remaining[stratum] -= 1
        col_remaining[split] -= 1
    return matrix


def build_components(
    df: pd.DataFrame,
    grouping_columns: Sequence[str],
    pair_hash_col: str,
    seed: int,
) -> tuple[pd.Series, pd.Series, dict[str, np.ndarray]]:
    n = len(df)
    uf = UnionFind(n)
    for col in grouping_columns:
        first_seen: dict[str, int] = {}
        values = normalize_text(df[col]).to_numpy()
        for i, value in enumerate(values):
            previous = first_seen.get(value)
            if previous is None:
                first_seen[value] = i
            else:
                uf.union(previous, i)

    roots = np.fromiter((uf.find(i) for i in range(n)), dtype=np.int64, count=n)
    root_to_rows: dict[int, list[int]] = defaultdict(list)
    for i, root in enumerate(roots):
        root_to_rows[int(root)].append(i)

    component_ids = np.empty(n, dtype=object)
    component_sizes = np.empty(n, dtype=np.int64)
    component_rows: dict[str, np.ndarray] = {}
    pair_values = normalize_text(df[pair_hash_col]).to_numpy()

    for rows in root_to_rows.values():
        anchor = min(pair_values[i] for i in rows)
        component_id = "strict_" + stable_hex(anchor, seed, digest_size=10)
        row_array = np.asarray(rows, dtype=np.int64)
        component_rows[component_id] = row_array
        component_ids[row_array] = component_id
        component_sizes[row_array] = len(rows)

    return (
        pd.Series(component_ids, index=df.index, dtype="object"),
        pd.Series(component_sizes, index=df.index, dtype="int64"),
        component_rows,
    )


def shuffled_indices(
    indices: Iterable[int],
    pair_hash_values: np.ndarray,
    seed: int,
    salt: str,
) -> list[int]:
    return sorted(
        (int(i) for i in indices),
        key=lambda i: stable_int(f"{salt}\0{pair_hash_values[i]}", seed),
    )


def select_component_rows(
    rows: np.ndarray,
    primary_stratum: str,
    remaining: dict[str, int],
    cap: int,
    strata_values: np.ndarray,
    pair_hash_values: np.ndarray,
    seed: int,
    split: str,
) -> list[int]:
    by_stratum: dict[str, list[int]] = defaultdict(list)
    for i in rows:
        s = str(strata_values[int(i)])
        if remaining.get(s, 0) > 0:
            by_stratum[s].append(int(i))

    selected: list[int] = []
    primary_rows = shuffled_indices(
        by_stratum.get(primary_stratum, []),
        pair_hash_values,
        seed,
        f"{split}:{primary_stratum}",
    )
    take = min(cap, remaining.get(primary_stratum, 0), len(primary_rows))
    selected.extend(primary_rows[:take])
    remaining[primary_stratum] -= take

    while len(selected) < cap:
        options = [
            s
            for s, indices in by_stratum.items()
            if remaining.get(s, 0) > 0
            and any(i not in selected for i in indices)
        ]
        if not options:
            break
        chosen = max(
            options,
            key=lambda s: (
                remaining[s],
                -stable_int(f"{split}:{s}", seed),
            ),
        )
        available = shuffled_indices(
            (i for i in by_stratum[chosen] if i not in selected),
            pair_hash_values,
            seed,
            f"{split}:{chosen}",
        )
        take = min(cap - len(selected), remaining[chosen], len(available))
        selected.extend(available[:take])
        remaining[chosen] -= take
    return selected


def fill_split(
    *,
    split: str,
    quotas: Mapping[str, int],
    component_rows: Mapping[str, np.ndarray],
    component_sizes: Mapping[str, int],
    assigned_components: set[str],
    cap: int,
    strata_values: np.ndarray,
    pair_hash_values: np.ndarray,
    seed: int,
    max_raw_component_size: int | None,
) -> tuple[list[int], set[str]]:
    remaining = dict(quotas)
    strata = sorted(remaining)
    component_strata: dict[str, set[str]] = {}
    buckets: dict[str, list[str]] = {s: [] for s in strata}

    for component_id, rows in component_rows.items():
        if component_id in assigned_components:
            continue
        raw_size = component_sizes[component_id]
        if max_raw_component_size is not None and raw_size > max_raw_component_size:
            continue
        present = {str(strata_values[int(i)]) for i in rows}
        component_strata[component_id] = present
        for stratum in present:
            if stratum in buckets:
                buckets[stratum].append(component_id)

    for stratum in strata:
        buckets[stratum].sort(
            key=lambda cid: (
                component_sizes[cid],
                stable_int(f"{split}\0{cid}", seed),
            )
        )

    selected: list[int] = []
    newly_assigned: set[str] = set()
    cursors = {s: 0 for s in strata}

    # Fill the tightest strata first. The ratio is static by design so results
    # are deterministic and small components are preferred for held-out sets.
    availability: dict[str, int] = {}
    for stratum in strata:
        availability[stratum] = sum(
            min(
                cap,
                int(
                    np.sum(
                        strata_values[component_rows[cid]] == stratum
                    )
                ),
            )
            for cid in buckets[stratum]
        )
    stratum_order = sorted(
        strata,
        key=lambda s: (
            availability[s] / max(remaining[s], 1),
            s,
        ),
    )

    for stratum in stratum_order:
        bucket = buckets[stratum]
        while remaining[stratum] > 0:
            component_id: str | None = None
            while cursors[stratum] < len(bucket):
                candidate = bucket[cursors[stratum]]
                cursors[stratum] += 1
                if (
                    candidate not in assigned_components
                    and candidate not in newly_assigned
                ):
                    component_id = candidate
                    break
            if component_id is None:
                shortages = {k: v for k, v in remaining.items() if v > 0}
                raise RuntimeError(
                    f"Cannot fill {split!r} under strict component constraints. "
                    f"Remaining stratum quotas: {shortages}. Increase the pre-final "
                    "candidate pool; do not relax leakage checks."
                )

            rows = component_rows[component_id]
            chosen = select_component_rows(
                rows=rows,
                primary_stratum=stratum,
                remaining=remaining,
                cap=cap,
                strata_values=strata_values,
                pair_hash_values=pair_hash_values,
                seed=seed,
                split=split,
            )
            if not chosen:
                continue
            selected.extend(chosen)
            newly_assigned.add(component_id)

    if any(remaining.values()):
        raise RuntimeError(f"Internal error: unfinished quotas for {split}: {remaining}")
    if len(selected) != sum(quotas.values()):
        raise RuntimeError(
            f"Internal error: selected {len(selected)} rows for {split}, "
            f"expected {sum(quotas.values())}."
        )
    return selected, newly_assigned


def fill_train_by_pair_cluster(
    *,
    quotas: Mapping[str, int],
    eligible_rows: np.ndarray,
    pair_cluster_values: np.ndarray,
    strata_values: np.ndarray,
    pair_hash_values: np.ndarray,
    cap: int,
    seed: int,
) -> list[int]:
    """Fill train quotas while capping joint VH/VL pair clusters.

    Strict connected components have already been assigned to held-out or made
    eligible for train. They are ownership units, not homogeneity units: a
    single component can percolate across many distinct pair clusters through
    alternating shared-heavy/shared-light edges. Train diversity is therefore
    controlled at pair_cluster_id, while no held-out-owned component is used.
    """

    remaining = dict(quotas)
    group_rows: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for raw_index in eligible_rows:
        index = int(raw_index)
        group = str(pair_cluster_values[index])
        stratum = str(strata_values[index])
        if stratum in remaining:
            group_rows[group][stratum].append(index)

    group_used: dict[str, int] = defaultdict(int)
    selected: list[int] = []

    availability: dict[str, int] = {}
    for stratum in remaining:
        availability[stratum] = sum(
            min(cap, len(by_stratum.get(stratum, [])))
            for by_stratum in group_rows.values()
        )
    stratum_order = sorted(
        remaining,
        key=lambda stratum: (
            availability[stratum] / max(remaining[stratum], 1),
            stratum,
        ),
    )

    for stratum in stratum_order:
        groups = [
            group
            for group, by_stratum in group_rows.items()
            if by_stratum.get(stratum)
        ]
        groups.sort(
            key=lambda group: stable_int(f"train\0{stratum}\0{group}", seed)
        )

        cursor = 0
        while remaining[stratum] > 0:
            made_progress = False
            for _ in range(len(groups)):
                if not groups:
                    break
                group = groups[cursor % len(groups)]
                cursor += 1
                cap_left = cap - group_used[group]
                candidates = group_rows[group].get(stratum, [])
                if cap_left <= 0 or not candidates:
                    continue

                ordered = shuffled_indices(
                    candidates,
                    pair_hash_values,
                    seed,
                    f"train:{stratum}:{group}",
                )
                take = min(cap_left, remaining[stratum], len(ordered))
                if take <= 0:
                    continue
                selected.extend(ordered[:take])
                group_used[group] += take
                remaining[stratum] -= take
                group_rows[group][stratum] = ordered[take:]
                made_progress = True
                if remaining[stratum] == 0:
                    break

            if not made_progress:
                shortages = {key: value for key, value in remaining.items() if value}
                raise RuntimeError(
                    "Cannot fill train under pair-cluster caps after reserving "
                    f"strictly disjoint held-out components. Remaining quotas: "
                    f"{shortages}. Increase the candidate pool or use the "
                    "pair-cluster split policy; do not relax held-out caps."
                )

    if len(selected) != sum(quotas.values()):
        raise RuntimeError(
            f"Internal error: selected {len(selected)} train rows, "
            f"expected {sum(quotas.values())}."
        )
    return selected


def set_intersections(
    df: pd.DataFrame,
    col: str,
    splits: Sequence[str],
) -> dict[str, int]:
    values = {
        split: set(normalize_text(df.loc[df["split"].eq(split), col])) - {""}
        for split in splits
    }
    result: dict[str, int] = {}
    for i, left in enumerate(splits):
        for right in splits[i + 1 :]:
            result[f"{left}__vs__{right}"] = len(values[left] & values[right])
    return result


def stratum_distribution_audit(
    df: pd.DataFrame,
    splits: Sequence[str],
) -> tuple[list[dict[str, Any]], float]:
    rows: list[dict[str, Any]] = []
    proportions: dict[tuple[str, str], float] = {}
    for split in splits:
        part = df[df["split"].eq(split)]
        counts = part["strict_stratum"].value_counts()
        for stratum in sorted(df["strict_stratum"].unique()):
            n = int(counts.get(stratum, 0))
            pct = 100.0 * n / len(part)
            proportions[(split, stratum)] = pct
            rows.append(
                {
                    "split": split,
                    "stratum": stratum,
                    "n": n,
                    "fraction": pct / 100.0,
                }
            )
    max_pp = 0.0
    for stratum in sorted(df["strict_stratum"].unique()):
        vals = [proportions[(split, stratum)] for split in splits]
        max_pp = max(max_pp, max(vals) - min(vals))
    return rows, max_pp


def make_audit(
    final_df: pd.DataFrame,
    *,
    columns: ColumnMap,
    args: argparse.Namespace,
    source_counts: Mapping[str, int],
    grouping_columns: Sequence[str],
) -> dict[str, Any]:
    splits = ("train", "validation", "test")
    expected = {
        "train": args.train_size,
        "validation": args.validation_size,
        "test": args.test_size,
    }
    split_counts = {
        split: int(final_df["split"].eq(split).sum()) for split in splits
    }

    audited_columns = {
        "pair_hash": columns.pair_hash,
        "heavy_cluster": columns.heavy_cluster,
        "light_cluster": columns.light_cluster,
        "pair_cluster": columns.pair_cluster,
        "clonotype": columns.clonotype,
        "strict_component": "strict_component_id",
    }
    if columns.donor:
        audited_columns["donor"] = columns.donor
    intersections = {
        role: set_intersections(final_df, col, splits)
        for role, col in audited_columns.items()
    }

    def grouped_stats(group_col: str) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        for split in splits:
            part = final_df[final_df["split"].eq(split)]
            sizes = (
                part.groupby(group_col, sort=False)
                .size()
                .sort_values(ascending=False)
            )
            top10_n = int(sizes.head(10).sum()) if len(sizes) else 0
            max_n = int(sizes.iloc[0]) if len(sizes) else 0
            result[split] = {
                "n_groups": int(len(sizes)),
                "largest_group_n": max_n,
                "largest_group_fraction": max_n / len(part) if len(part) else None,
                "top10_group_n": top10_n,
                "top10_group_fraction": top10_n / len(part) if len(part) else None,
                "top10_sizes": [int(x) for x in sizes.head(10).tolist()],
            }
        return result

    component_stats = grouped_stats("strict_component_id")
    pair_cluster_stats = grouped_stats(columns.pair_cluster)

    strata, max_stratum_pp = stratum_distribution_audit(final_df, splits)
    heldout_heavy = parse_bool_series(
        final_df[columns.heldout_heavy], columns.heldout_heavy
    )
    heldout_light = parse_bool_series(
        final_df[columns.heldout_light], columns.heldout_light
    )

    checks: dict[str, bool] = {
        "exact_split_sizes": split_counts == expected,
        "unique_pair_hash": not final_df[columns.pair_hash].duplicated().any(),
        "zero_heldout_heavy_overlap": int(heldout_heavy.sum()) == 0,
        "zero_heldout_light_overlap": int(heldout_light.sum()) == 0,
        "zero_heldout_either_chain_overlap": int(
            (heldout_heavy | heldout_light).sum()
        )
        == 0,
        "max_stratum_pp_difference": (
            max_stratum_pp <= args.max_stratum_pp_difference + 1e-12
        ),
        "train_largest_pair_cluster_fraction": (
            pair_cluster_stats["train"]["largest_group_fraction"]
            <= args.max_train_component_fraction + 1e-12
        ),
        "train_pair_cluster_cap": (
            pair_cluster_stats["train"]["largest_group_n"]
            <= args.train_component_cap
        ),
    }
    for split in ("validation", "test"):
        checks[f"{split}_largest_component_fraction"] = (
            component_stats[split]["largest_group_fraction"]
            <= args.max_heldout_component_fraction + 1e-12
        )
        checks[f"{split}_top10_component_fraction"] = (
            component_stats[split]["top10_group_fraction"]
            <= args.max_heldout_top10_component_fraction + 1e-12
        )
    for role in (
        "pair_hash",
        "heavy_cluster",
        "light_cluster",
        "pair_cluster",
        "clonotype",
        "strict_component",
    ):
        checks[f"zero_cross_split_{role}"] = all(
            value == 0 for value in intersections[role].values()
        )
    if args.enforce_donor_disjoint:
        checks["zero_cross_split_donor"] = all(
            value == 0 for value in intersections["donor"].values()
        )

    warnings: list[str] = []
    if columns.donor and not args.enforce_donor_disjoint:
        if any(intersections["donor"].values()):
            warnings.append(
                "Donor overlap is reported but not failed because "
                "--enforce-donor-disjoint was not enabled."
            )
    if not columns.donor:
        warnings.append(
            "Donor disjointness was not audited. Supply a globally unique "
            "--donor-col and --enforce-donor-disjoint only if donor IDs are reliable."
        )

    return {
        "schema_version": "oas_human_paired_strict_split_audit_v3.1",
        "passed": all(checks.values()),
        "checks": checks,
        "warnings": warnings,
        "source_counts": dict(source_counts),
        "split_counts": split_counts,
        "grouping_columns": list(grouping_columns),
        "cross_split_intersections": intersections,
        "heldout_overlap_final": {
            "heavy": int(heldout_heavy.sum()),
            "light": int(heldout_light.sum()),
            "either_chain": int((heldout_heavy | heldout_light).sum()),
        },
        "component_stats": component_stats,
        "pair_cluster_stats": pair_cluster_stats,
        "stratum_distribution": strata,
        "max_stratum_percentage_point_difference": max_stratum_pp,
        "thresholds": {
            "max_heldout_component_fraction": args.max_heldout_component_fraction,
            "max_heldout_top10_component_fraction": (
                args.max_heldout_top10_component_fraction
            ),
            "max_train_pair_cluster_fraction": args.max_train_component_fraction,
            "max_stratum_percentage_point_difference": (
                args.max_stratum_pp_difference
            ),
        },
        "parameters": vars(args),
    }


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_csv(df: pd.DataFrame, path: Path, compression: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        path,
        index=False,
        compression="gzip" if compression == "gzip" else None,
    )


def main() -> int:
    args = parse_args()
    split_sizes = {
        "train": args.train_size,
        "validation": args.validation_size,
        "test": args.test_size,
    }
    if any(value <= 0 for value in split_sizes.values()):
        raise ValueError("All split sizes must be positive.")
    if args.heldout_component_cap <= 0 or args.train_component_cap <= 0:
        raise ValueError("Component caps must be positive.")
    if (
        args.heldout_component_cap / min(args.validation_size, args.test_size)
        > args.max_heldout_component_fraction + 1e-12
    ):
        raise ValueError(
            "heldout_component_cap itself exceeds the held-out component "
            "fraction audit threshold."
        )

    input_path = Path(args.input_csv).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    audit_dir = out_dir / "audits"
    manifest_dir = out_dir / "manifests"
    split_dir = out_dir / "splits"
    audit_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/7] Reading candidate manifest: {input_path}", flush=True)
    df = pd.read_csv(input_path, dtype=str, low_memory=False).fillna("")
    n_input = len(df)
    if n_input < sum(split_sizes.values()):
        raise RuntimeError(
            f"Input contains only {n_input:,} rows, fewer than the requested "
            f"{sum(split_sizes.values()):,}. Use the pre-final candidate manifest."
        )
    columns = resolve_columns(df, args)

    print("[2/7] Applying SAbDab either-chain decontamination", flush=True)
    heldout_heavy = parse_bool_series(df[columns.heldout_heavy], columns.heldout_heavy)
    heldout_light = parse_bool_series(df[columns.heldout_light], columns.heldout_light)
    heldout_either = heldout_heavy | heldout_light
    heldout_counts = {
        "heavy_before_filter": int(heldout_heavy.sum()),
        "light_before_filter": int(heldout_light.sum()),
        "either_chain_before_filter": int(heldout_either.sum()),
    }
    df = df.loc[~heldout_either].copy().reset_index(drop=True)
    n_after_heldout = len(df)

    print("[3/7] Deduplicating exact VH/VL pairs and defining strata", flush=True)
    pair_values = normalize_text(df[columns.pair_hash])
    if pair_values.eq("").any():
        raise ValueError(
            f"{columns.pair_hash!r} has {int(pair_values.eq('').sum())} empty values."
        )
    df["__stable_row_order"] = [
        stable_int(value, args.seed) for value in pair_values
    ]
    df = (
        df.sort_values("__stable_row_order", kind="stable")
        .drop_duplicates(columns.pair_hash, keep="first")
        .drop(columns="__stable_row_order")
        .reset_index(drop=True)
    )
    n_after_pair_dedup = len(df)

    group_columns = [
        columns.heavy_cluster,
        columns.light_cluster,
        columns.pair_cluster,
        columns.clonotype,
    ]
    if args.enforce_donor_disjoint:
        assert columns.donor is not None
        group_columns.append(columns.donor)
    validate_group_columns(df, group_columns)

    df["strict_light_locus"] = df[columns.locus_light].map(normalize_locus)
    invalid_locus = ~df["strict_light_locus"].isin(["IGK", "IGL"])
    if invalid_locus.any():
        counts = df.loc[invalid_locus, "strict_light_locus"].value_counts().head(10)
        raise ValueError(
            "Only IGK/IGL are allowed in the strict paired-human split. "
            f"Unexpected values: {counts.to_dict()}"
        )

    if columns.hcdr3_bin is not None:
        bins = normalize_text(df[columns.hcdr3_bin]).str.lower()
        aliases = {
            "s": "short",
            "short": "short",
            "m": "medium",
            "med": "medium",
            "medium": "medium",
            "l": "long",
            "long": "long",
        }
        df["strict_hcdr3_bin"] = bins.map(aliases).fillna("")
    else:
        assert columns.hcdr3_seq is not None
        lengths = df[columns.hcdr3_seq].map(aa_length)
        df["strict_hcdr3_bin"] = np.select(
            [
                lengths <= args.hcdr3_short_max,
                lengths <= args.hcdr3_medium_max,
            ],
            ["short", "medium"],
            default="long",
        )
    invalid_bin = ~df["strict_hcdr3_bin"].isin(["short", "medium", "long"])
    if invalid_bin.any():
        counts = df.loc[invalid_bin, "strict_hcdr3_bin"].value_counts().head(10)
        raise ValueError(f"Invalid HCDR3 bins: {counts.to_dict()}")
    df["strict_stratum"] = (
        df["strict_light_locus"] + "|" + df["strict_hcdr3_bin"]
    )

    target_total = sum(split_sizes.values())
    if len(df) < target_total:
        diagnostics = {
            "schema_version": "oas_strict_split_failure_v1",
            "reason": "insufficient_rows_after_either_chain_filter_and_pair_dedup",
            "n_input": n_input,
            "n_after_heldout_filter": n_after_heldout,
            "n_after_pair_dedup": n_after_pair_dedup,
            "target_total": target_total,
            **heldout_counts,
            "recommendation": (
                "Regenerate a larger pre-final candidate pool. A practical target "
                "is at least 250,000 rows before SAbDab either-chain filtering."
            ),
        }
        write_json(audit_dir / "failed_split_diagnostics.json", diagnostics)
        raise RuntimeError(
            f"Only {len(df):,} rows remain after strict filtering; "
            f"{target_total:,} are required."
        )

    print("[4/7] Building strict single-chain/clonotype components", flush=True)
    component_ids, component_sizes_series, component_rows = build_components(
        df,
        grouping_columns=group_columns,
        pair_hash_col=columns.pair_hash,
        seed=args.seed,
    )
    df["strict_component_id"] = component_ids
    df["strict_component_raw_size"] = component_sizes_series
    component_sizes = {
        component_id: len(rows) for component_id, rows in component_rows.items()
    }

    pair_cluster_sizes = (
        df.groupby(columns.pair_cluster, sort=False).size().astype(int)
    )
    effective_train_pair_cluster_capacity = int(
        pair_cluster_sizes.clip(upper=args.train_component_cap).sum()
    )
    eligible_heldout_capacity = sum(
        min(size, args.heldout_component_cap)
        for size in component_sizes.values()
        if size <= args.max_heldout_raw_component_size
    )
    grouping_key_stats = {
        column: {
            "n_unique": int(df[column].nunique()),
            "largest_group_size": int(df.groupby(column, sort=False).size().max()),
        }
        for column in group_columns
    }
    capacity_diagnostics = {
        "n_components": len(component_rows),
        "largest_raw_component_size": max(component_sizes.values()),
        "effective_train_pair_cluster_capacity_before_heldout_assignment": (
            effective_train_pair_cluster_capacity
        ),
        "eligible_heldout_capacity_before_assignment": eligible_heldout_capacity,
        "grouping_key_stats": grouping_key_stats,
    }
    requested_heldout_total = args.validation_size + args.test_size
    if eligible_heldout_capacity < requested_heldout_total:
        diagnostics = {
            "schema_version": "oas_strict_split_failure_v1.1",
            "reason": "insufficient_heldout_capacity_after_strict_component_caps",
            "n_input": n_input,
            "n_after_heldout_filter": n_after_heldout,
            "n_after_pair_dedup": n_after_pair_dedup,
            "target_total": target_total,
            **heldout_counts,
            **capacity_diagnostics,
            "recommendation": (
                "Increase the upstream candidate pool or use pair-cluster-only "
                "split ownership. Do not increase held-out component caps merely "
                "to force the requested held-out size."
            ),
        }
        write_json(audit_dir / "failed_split_diagnostics.json", diagnostics)
        raise RuntimeError(
            "Strict components do not provide enough eligible held-out capacity "
            f"({eligible_heldout_capacity:,} < {requested_heldout_total:,})."
        )

    stratum_counts = {
        key: int(value) for key, value in df["strict_stratum"].value_counts().items()
    }
    quotas = quota_matrix(stratum_counts, split_sizes)
    strata_values = df["strict_stratum"].to_numpy(dtype=object)
    pair_hash_values = normalize_text(df[columns.pair_hash]).to_numpy(dtype=object)

    print("[5/7] Selecting component-disjoint stratified splits", flush=True)
    assigned_components: set[str] = set()
    selected_by_split: dict[str, list[int]] = {}
    # Held-out sets are filled first from small components to maximize family
    # diversity. Test uses a different deterministic salt through split name.
    for split in ("validation", "test"):
        rows, newly_assigned = fill_split(
            split=split,
            quotas=quotas[split],
            component_rows=component_rows,
            component_sizes=component_sizes,
            assigned_components=assigned_components,
            cap=args.heldout_component_cap,
            strata_values=strata_values,
            pair_hash_values=pair_hash_values,
            seed=args.seed,
            max_raw_component_size=args.max_heldout_raw_component_size,
        )
        selected_by_split[split] = rows
        assigned_components.update(newly_assigned)

    train_eligible_mask = ~df["strict_component_id"].isin(assigned_components)
    train_eligible_rows = np.flatnonzero(train_eligible_mask.to_numpy())
    train_pair_cluster_values = normalize_text(
        df[columns.pair_cluster]
    ).to_numpy(dtype=object)
    eligible_train_pair_cluster_capacity = int(
        pd.DataFrame(
            {
                "pair_cluster": train_pair_cluster_values[train_eligible_rows],
            }
        )
        .groupby("pair_cluster", sort=False)
        .size()
        .clip(upper=args.train_component_cap)
        .sum()
    )
    capacity_diagnostics[
        "eligible_train_pair_cluster_capacity_after_heldout_assignment"
    ] = eligible_train_pair_cluster_capacity
    if eligible_train_pair_cluster_capacity < args.train_size:
        diagnostics = {
            "schema_version": "oas_strict_split_failure_v1.1",
            "reason": "insufficient_train_pair_cluster_capacity_after_heldout",
            "n_input": n_input,
            "n_after_heldout_filter": n_after_heldout,
            "n_after_pair_dedup": n_after_pair_dedup,
            "target_total": target_total,
            **heldout_counts,
            **capacity_diagnostics,
            "recommendation": (
                "Increase the candidate pool, increase only the train "
                "pair-cluster cap if scientifically justified, or use the "
                "pair-cluster-only split policy."
            ),
        }
        write_json(audit_dir / "failed_split_diagnostics.json", diagnostics)
        raise RuntimeError(
            "Train-eligible pair clusters do not provide enough capped capacity "
            f"({eligible_train_pair_cluster_capacity:,} < "
            f"{args.train_size:,}) after reserving held-out components."
        )

    rows = fill_train_by_pair_cluster(
        quotas=quotas["train"],
        eligible_rows=train_eligible_rows,
        pair_cluster_values=train_pair_cluster_values,
        strata_values=strata_values,
        pair_hash_values=pair_hash_values,
        cap=args.train_component_cap,
        seed=args.seed,
    )
    selected_by_split["train"] = rows

    parts: list[pd.DataFrame] = []
    for split in ("train", "validation", "test"):
        part = df.iloc[selected_by_split[split]].copy()
        if "split" in part.columns:
            part = part.drop(columns="split")
        part["split"] = split
        part["strict_component_selected_size"] = part.groupby(
            "strict_component_id"
        )["strict_component_id"].transform("size")
        parts.append(part)
    final_df = pd.concat(parts, ignore_index=True)

    source_counts = {
        "n_input": n_input,
        "n_after_heldout_either_chain_filter": n_after_heldout,
        "n_after_exact_pair_dedup": n_after_pair_dedup,
        "n_final": len(final_df),
        "n_not_selected_after_strict_split": n_after_pair_dedup - len(final_df),
        **heldout_counts,
        **capacity_diagnostics,
    }

    print("[6/7] Running fail-closed final audit", flush=True)
    audit = make_audit(
        final_df,
        columns=columns,
        args=args,
        source_counts=source_counts,
        grouping_columns=group_columns,
    )
    write_json(audit_dir / "final_split_audit.json", audit)

    component_summary = (
        final_df.groupby(["split", "strict_component_id"], as_index=False)
        .agg(
            selected_n=("strict_component_id", "size"),
            raw_component_size=("strict_component_raw_size", "first"),
        )
        .sort_values(["split", "selected_n"], ascending=[True, False])
    )
    component_summary_path = audit_dir / "selected_component_summary.csv.gz"
    component_summary.to_csv(component_summary_path, index=False, compression="gzip")

    if not audit["passed"]:
        failed = [name for name, passed in audit["checks"].items() if not passed]
        raise RuntimeError(
            "Final audit failed; main split manifests were not written. "
            f"Failed checks: {failed}. See {audit_dir / 'final_split_audit.json'}"
        )

    print("[7/7] Writing passed manifests", flush=True)
    suffix = ".csv.gz" if args.compression == "gzip" else ".csv"
    combined_path = manifest_dir / f"{args.output_name}{suffix}"
    write_csv(final_df, combined_path, args.compression)
    for split in ("train", "validation", "test"):
        split_path = split_dir / f"{split}_paired_fv{suffix}"
        write_csv(
            final_df.loc[final_df["split"].eq(split)].copy(),
            split_path,
            args.compression,
        )

    success = {
        "status": "PASSED",
        "combined_manifest": str(combined_path),
        "audit": str(audit_dir / "final_split_audit.json"),
        "split_counts": audit["split_counts"],
        "largest_strict_component_fraction": {
            split: audit["component_stats"][split]["largest_group_fraction"]
            for split in ("train", "validation", "test")
        },
        "top10_strict_component_fraction": {
            split: audit["component_stats"][split]["top10_group_fraction"]
            for split in ("train", "validation", "test")
        },
        "largest_pair_cluster_fraction": {
            split: audit["pair_cluster_stats"][split]["largest_group_fraction"]
            for split in ("train", "validation", "test")
        },
    }
    print(json.dumps(success, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f"[FAILED] {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2)
