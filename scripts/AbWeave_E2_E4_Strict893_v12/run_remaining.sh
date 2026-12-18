#!/usr/bin/env bash
set -euo pipefail
: "${EXP:?Set EXP to new E2/E4 output directory}"
: "${ROOT:=/data/lis/xabgen_v2}"
PKG="$(cd "$(dirname "$0")" && pwd)"
KIND="${1:?e2 or e4}"
[[ "$KIND" == e2 || "$KIND" == e4 ]] || exit 2
# Never run all batches before real smoke QC.
test -s "$EXP/$KIND/000/PASS.json"
while read -r B; do
  if [[ -s "$EXP/$KIND/$B/PASS.json" ]]; then
    echo "[SKIP VALIDATED] $KIND $B"
  else
    python -B -u "$PKG/strict893.py" "$KIND" --root "$ROOT" --out "$EXP" --batch "$B"
  fi
done < <(python - "$EXP/inputs/batch_plan.csv" <<'PY'
import sys,pandas as pd
for b in sorted(pd.read_csv(sys.argv[1],dtype=str).batch.unique()):print(b)
PY
)
python -B "$PKG/strict893.py" "collect-$KIND" --root "$ROOT" --out "$EXP"
