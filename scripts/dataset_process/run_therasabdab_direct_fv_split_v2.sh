#!/usr/bin/env bash
set -Eeuo pipefail

# One-command production launcher for prepare_therasabdab_component_split_v4.py.
#
# Optional environment overrides:
#   XABGEN_ROOT=/data/lis/xabgen_v2
#   THERA_SPLIT_SCRIPT=/path/to/prepare_therasabdab_component_split_v4.py
#   THERA_INPUT=/path/to/TheraSAbDab_SeqStruc_OnlineDownload.csv
#   OAS_MANIFEST=/path/to/oas_manifest.csv.gz
#   SABDAB_TRAIN=/path/to/train_paired_fv.csv
#   SABDAB_VALIDATION=/path/to/validation_paired_fv.csv
#   SABDAB_TEST=/path/to/test_paired_fv.csv
#   THERA_OUT=/path/to/output
#   PYTHON_BIN=python
#   MMSEQS_BIN=mmseqs
#   THREADS=32
#
# Default invocation starts a detached worker after creating the log directory:
#   bash run_therasabdab_direct_fv_split_v4.sh
#
# Foreground/debug invocation:
#   bash run_therasabdab_direct_fv_split_v4.sh --worker

XABGEN_ROOT="${XABGEN_ROOT:-/data/lis/xabgen_v2}"
PYTHON_BIN="${PYTHON_BIN:-python}"
MMSEQS_BIN="${MMSEQS_BIN:-mmseqs}"
THREADS="${THREADS:-32}"

THERA_SPLIT_SCRIPT="${THERA_SPLIT_SCRIPT:-$XABGEN_ROOT/scripts/dataset_process/prepare_therasabdab_component_split_v2.py}"
THERA_INPUT="${THERA_INPUT:-$XABGEN_ROOT/dataset/therasabdab/TheraSAbDab_SeqStruc_OnlineDownload.csv}"
OAS_MANIFEST="${OAS_MANIFEST:-$XABGEN_ROOT/dataset/oas_human_paired_strict_v2/manifests/oas_human_paired_strict_v3_1.csv.gz}"
SABDAB_TRAIN="${SABDAB_TRAIN:-$XABGEN_ROOT/dataset/sabdab2_protein_v1/splits/train_paired_fv.csv}"
SABDAB_VALIDATION="${SABDAB_VALIDATION:-$XABGEN_ROOT/dataset/sabdab2_protein_v1/splits/validation_paired_fv.csv}"
SABDAB_TEST="${SABDAB_TEST:-$XABGEN_ROOT/dataset/sabdab2_protein_v1/splits/test_paired_fv.csv}"
THERA_OUT="${THERA_OUT:-$XABGEN_ROOT/dataset/therasabdab/component_split_direct_fv_v2}"

RUN_LOG="$THERA_OUT/run.log"
PID_FILE="$THERA_OUT/run.pid"
STATUS_FILE="$THERA_OUT/run.status"
SELF="$(readlink -f "$0")"
MODE="${1:---background}"

mkdir -p "$THERA_OUT"

if [[ "$MODE" == "--background" ]]; then
    if [[ -s "$PID_FILE" ]]; then
        old_pid="$(tr -cd '0-9' < "$PID_FILE")"
        if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
            echo "A run is already active: PID=$old_pid"
            echo "Log: $RUN_LOG"
            exit 1
        fi
    fi
    printf 'STARTING\n' > "$STATUS_FILE"
    nohup bash "$SELF" --worker > "$RUN_LOG" 2>&1 < /dev/null &
    worker_pid=$!
    printf '%s\n' "$worker_pid" > "$PID_FILE"
    echo "Started Thera-SAbDab direct-Fv split."
    echo "PID=$worker_pid"
    echo "Log=$RUN_LOG"
    echo "Follow with: tail -f \"$RUN_LOG\""
    exit 0
fi

if [[ "$MODE" != "--worker" ]]; then
    echo "Usage: bash $0 [--background|--worker]" >&2
    exit 2
fi

on_error() {
    exit_code=$?
    printf 'FAILED exit_code=%s line=%s time=%s\n' \
        "$exit_code" "${BASH_LINENO[0]:-unknown}" "$(date --iso-8601=seconds)" \
        > "$STATUS_FILE"
    echo "[FAILED] exit_code=$exit_code; inspect $RUN_LOG" >&2
    exit "$exit_code"
}
trap on_error ERR

printf '%s\n' "$$" > "$PID_FILE"
printf 'RUNNING start=%s\n' "$(date --iso-8601=seconds)" > "$STATUS_FILE"

echo "[CONFIG] XABGEN_ROOT=$XABGEN_ROOT"
echo "[CONFIG] THERA_SPLIT_SCRIPT=$THERA_SPLIT_SCRIPT"
echo "[CONFIG] THERA_INPUT=$THERA_INPUT"
echo "[CONFIG] OAS_MANIFEST=$OAS_MANIFEST"
echo "[CONFIG] SABDAB_TRAIN=$SABDAB_TRAIN"
echo "[CONFIG] SABDAB_VALIDATION=$SABDAB_VALIDATION"
echo "[CONFIG] SABDAB_TEST=$SABDAB_TEST"
echo "[CONFIG] THERA_OUT=$THERA_OUT"
echo "[CONFIG] THREADS=$THREADS"

if ! [[ "$THREADS" =~ ^[1-9][0-9]*$ ]]; then
    echo "THREADS must be a positive integer, received: $THREADS" >&2
    exit 2
fi

for required_file in \
    "$THERA_SPLIT_SCRIPT" \
    "$THERA_INPUT" \
    "$OAS_MANIFEST" \
    "$SABDAB_TRAIN" \
    "$SABDAB_VALIDATION" \
    "$SABDAB_TEST"
do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file does not exist: $required_file" >&2
        exit 2
    fi
done

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Python executable not found: $PYTHON_BIN" >&2
    exit 2
fi
if ! command -v "$MMSEQS_BIN" >/dev/null 2>&1; then
    echo "MMseqs2 executable not found: $MMSEQS_BIN" >&2
    exit 2
fi

"$PYTHON_BIN" - <<'PY'
import numpy
import pandas
from anarci import anarci
print("[CHECK] Python dependencies OK")
print("[CHECK] pandas", pandas.__version__)
print("[CHECK] numpy", numpy.__version__)
print("[CHECK] ANARCI import OK")
PY

"$MMSEQS_BIN" version

command=(
    "$PYTHON_BIN" -u "$THERA_SPLIT_SCRIPT"
    --input-csv "$THERA_INPUT"
    --out-dir "$THERA_OUT"
    --cluster-backend mmseqs
    --mmseqs-bin "$MMSEQS_BIN"
    --mmseqs-max-seqs 10000
    --cluster-identity 0.90
    --cluster-coverage 0.90
    --anarci-mode required
    --anarci-batch-size 128
    --minimum-anarci-coverage 0.80
    --threads "$THREADS"
    --train-fraction 0.80
    --validation-fraction 0.10
    --test-fraction 0.10
    --split-restarts 256
    --local-steps 20000
    --minimum-components-per-split 3
    --minimum-eval-label-count 2
    --max-component-fraction 0.10
    --n-cv-folds 5
    --external-manifest "oas=$OAS_MANIFEST"
    --external-split-csv "sabdab_train:train=$SABDAB_TRAIN"
    --external-split-csv "sabdab_validation:validation=$SABDAB_VALIDATION"
    --external-split-csv "sabdab_test:test=$SABDAB_TEST"
    --external-reference-conflict-action quarantine-lower-priority
    --external-conflict-action quarantine
    --seed 42
)

echo "[RUN] Starting strict direct-paired-Fv split at $(date --iso-8601=seconds)"
printf '[RUN] command:'
printf ' %q' "${command[@]}"
printf '\n'
"${command[@]}"

"$PYTHON_BIN" - "$THERA_OUT" <<'PY'
import json
import pathlib
import sys

out = pathlib.Path(sys.argv[1])
audit_path = out / "thera_split_audit.json"
summary_path = out / "thera_split_summary.json"
remove_path = out / "quarantine" / "external_reference_rows_to_remove.csv"

audit = json.loads(audit_path.read_text())
summary = json.loads(summary_path.read_text())
external = audit.get("external_constraints", {})

required_zero = {
    "therapeutic_cross_split_overlap":
        audit.get("therapeutic_cross_split_overlap", -1),
    "component_cross_split_overlap":
        audit.get("component_cross_split_overlap", -1),
    "direct_joint_fv_family_cross_split_overlap":
        audit.get("direct_joint_fv_family_cross_split_overlap", -1),
    "exact_paired_sequence_cross_split_overlap":
        audit.get("exact_paired_sequence_cross_split_overlap", -1),
    "bispecific_arm_split_violations":
        audit.get("bispecific_arm_split_violations", -1),
    "external_assignment_mismatches":
        audit.get("external_assignment_mismatches", -1),
    "external_direct_pair_train_eval_conflicts_after":
        external.get("external_direct_pair_train_eval_conflicts_after", -1),
    "external_direct_pair_validation_test_conflicts_after":
        external.get(
            "external_direct_pair_validation_test_conflicts_after", -1
        ),
    "n_unresolved_thera_external_split_conflicts":
        external.get("n_unresolved_thera_external_split_conflicts", -1),
}

bad = {key: value for key, value in required_zero.items() if value != 0}
if audit.get("passed") is not True:
    raise SystemExit(f"Audit did not pass: {audit_path}")
if bad:
    raise SystemExit(f"Non-zero hard leakage checks: {bad}")
if summary.get("schema_version") != "therasabdab_component_split_v4.0":
    raise SystemExit(
        f"Unexpected schema: {summary.get('schema_version')}"
    )

largest_component_fraction = float(
    summary.get("largest_component_fraction", 1.0)
)
max_component_fraction = 0.10

if largest_component_fraction > max_component_fraction:
    raise SystemExit(
        f"Largest component fraction "
        f"{largest_component_fraction:.2%} exceeds configured "
        f"{max_component_fraction:.2%} hard threshold"
    )

print("[VERIFY] strict direct-Fv leakage audit passed")
print("[VERIFY] split_counts =", summary.get("split_counts"))
print(
    "[VERIFY] external_direct_conflicting_families_before =",
    external.get(
        "n_external_direct_fv_families_with_multiple_splits_before"
    ),
)
print(
    "[VERIFY] external_rows_to_remove_before_training =",
    external.get("n_external_rows_removed_by_priority"),
)
print(
    "[VERIFY] quarantined_thera_arms =",
    external.get("n_quarantined_arms_for_external_conflict"),
)
print("[VERIFY] external removal list =", remove_path)
PY

printf 'SUCCESS end=%s\n' "$(date --iso-8601=seconds)" > "$STATUS_FILE"
echo "[DONE] All hard checks passed at $(date --iso-8601=seconds)"
echo "[DONE] Summary: $THERA_OUT/thera_split_summary.json"
echo "[DONE] Audit: $THERA_OUT/thera_split_audit.json"
echo "[IMPORTANT] Apply $THERA_OUT/quarantine/external_reference_rows_to_remove.csv"
echo "            to the original OAS/SAbDab inputs before model training."
