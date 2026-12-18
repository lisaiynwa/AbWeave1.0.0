#!/usr/bin/env bash
set -euo pipefail
ROOT=${ROOT:-/data/lis/xabgen_v2}
DYROOT=${DYROOT:-/data/lis/dyMEAN}
: "${ROUT:?set ROUT}"
mkdir -p "$ROUT/diagnostics"
{
  echo '===== DYMEAN SOURCE / REPOSITORY ====='
  if [[ -d "$DYROOT" ]]; then
    git -C "$DYROOT" rev-parse HEAD || true
    git -C "$DYROOT" status --short || true
    for f in "$DYROOT/generate.py" "$DYROOT/models/dyMEAN/dyMEAN_model.py"; do
      if [[ -f "$f" ]]; then sha256sum "$f"; grep -nE 'def sample|def to_cplx|model\.sample|gen_X|kabsch_torch|to_pdb' "$f" || true; fi
    done
  fi
  echo '===== CUSTOM EXPORT SOURCE ====='
  find "$ROOT/scripts" -type f \( -iname '*dymean*.py' -o -iname '*dymean*.sh' \) -print 2>/dev/null | sort
  grep -RInE --include='*.py' --include='*.sh' 'joint_XS_v2|model\.sample\(|to_cplx\(|gen_X|dymean_pmetric' "$ROOT/scripts" 2>/dev/null | grep -iE 'dymean|joint_XS' | head -200 || true
  D="$ROOT/outputs/benchmark_B/direct_fair10/dyMEAN"
  echo '===== SAVED TENSORS / LOGS (NAMES ONLY) ====='
  find "$D" -maxdepth 4 -type f \( -name '*.pt' -o -name '*.pth' -o -name '*.npz' -o -name '*.npy' -o -name '*.pkl' -o -name '*.log' -o -name '*.sh' -o -name '*.json' \) -print 2>/dev/null | head -150 || true
  echo '===== DYMEAN ORIGINAL COMMAND RECORDS ====='
  find "$D" -maxdepth 4 -type f \( -name '*.log' -o -name '*.sh' \) -print0 2>/dev/null | xargs -0 -r grep -nE 'joint_XS_v2|--ckpt|--seed|--batch-size|--test-set' 2>/dev/null | head -100 || true
} | tee "$ROUT/diagnostics/dymean_source_audit.txt"
