#!/usr/bin/env bash
set -euo pipefail
KIT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${ROOT:-/data/lis/xabgen_v2}
OUT=${OUT:-$ROOT/outputs/pre_submission_audit/$(date +%Y%m%d_%H%M%S)}
[[ -d "$ROOT" ]] || { echo "Missing ROOT=$ROOT" >&2; exit 1; }
mkdir -p "$(dirname "$OUT")"; mkdir "$OUT"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
set +e
python -B -u "$KIT/audit.py" --root "$ROOT" --out "$OUT/main" --n-graph "${N_GRAPH:-20}" "$@" 2>&1 | tee "$OUT/main.log"
a=${PIPESTATUS[0]}
python -B -u "$KIT/bootstrap_audit.py" --root "$ROOT" --out "$OUT/bootstrap" 2>&1 | tee "$OUT/bootstrap.log"
b=${PIPESTATUS[0]}
set -e
printf 'main_exit=%s\nbootstrap_exit=%s\nOUT=%s\n' "$a" "$b" "$OUT" | tee "$OUT/run_exit.txt"
[[ "$a" == 0 && "$b" == 0 ]]
