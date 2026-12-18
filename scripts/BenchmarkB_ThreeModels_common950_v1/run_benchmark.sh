#!/usr/bin/env bash
set -euo pipefail
PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${ROOT:-/data/lis/xabgen_v2}
BREV=${BREV:-$ROOT/outputs/bioinformatics_revision/benchmarkB_three_models}
MANIFEST=${MANIFEST:-$BREV/manifests/benchmarkB_native_structures_3models.csv}
OUT=${OUT:-$BREV/structural_evaluation_v1}
WORKERS=${WORKERS:-8}
PYTHON=${PYTHON:-python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
stage=${1:?usage: run_benchmark.sh audit-smoke|audit|native-smoke|native|rebuild-smoke|rebuild|heavy-smoke|heavy|report-native|report-heavy}
case "$stage" in
  *-smoke) OUT="$OUT/smoke"; extra=(--max-per-model 30); suffix=_sample30; stage=${stage%-smoke} ;;
  *) extra=(); suffix= ;;
esac
args=(--manifest "$MANIFEST" --out "$OUT" --workers "$WORKERS" --resume "${extra[@]}")
# Authorization only after verifying position correspondence on the actual source manifests.
if [[ ${ALLOW_POSITIONAL_ANTIBODY:-0} == 1 ]]; then args+=(--allow-positional-antibody); fi
if [[ -n ${CDR_MAP:-} ]]; then args+=(--cdr-map "$CDR_MAP"); fi
case "$stage" in
  audit|native|rebuild) "$PYTHON" -B -u "$PKG/benchmark_b.py" "$stage" "${args[@]}" ;;
  heavy) "$PYTHON" -B -u "$PKG/benchmark_b.py" heavy "${args[@]}" --allatom-manifest "${ALLATOM_MANIFEST:-$OUT/rebuild${suffix}/candidate_results.csv}" ;;
  report-native|report-heavy) s=${stage#report-}; "$PYTHON" -B -u "$PKG/benchmark_b.py" report --scores "$OUT/$s/candidate_results.csv" --out "$OUT/report_$s" ;;
  *) echo "Unknown stage $stage" >&2; exit 1 ;;
esac
