#!/usr/bin/env bash
set -euo pipefail
SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU="${GPU:-0}"
VARIANTS="${VARIANTS:-full node_only node_pair recycle1 no_interface no_oas no_pairdist}"
SEEDS="${SEEDS:-42}"
for s in $SEEDS; do
  for v in $VARIANTS; do
    echo "===== $v seed=$s ====="
    bash "$SUITE_DIR/run_one_ablation.sh" "$v" "$s" "$GPU"
  done
done
