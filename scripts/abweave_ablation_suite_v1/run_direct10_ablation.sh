#!/usr/bin/env bash
set -euo pipefail

# ABWEAVE_COMMON950_UNIVERSAL_ENTRYPOINT_V3
if [[ "${ABWEAVE_COMMON950_INNER:-0}" != "1" ]]; then
  exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common950_universal/run_direct10_universal.sh" "$@"
fi
VARIANT="${1:?variant required}"
SEED="${2:?training seed required}"
GPU="${3:-0}"

ROOT="${ROOT:-/data/lis/xabgen_v2}"
SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ABLATION_OUTROOT="${ABLATION_OUTROOT:-$ROOT/outputs/abweave_nmi_ablation_v1}"
RUNROOT="$ABLATION_OUTROOT/$VARIANT/seed_${SEED}"
CKPT="$(head -n1 "$RUNROOT/final_selected_checkpoint.txt")"
test -f "$CKPT" || { echo "STOP: final checkpoint missing: $CKPT"; exit 2; }

BASE_INFER="${BASE_INFER:-$ROOT/scripts/inference/infer_xabgen_v35_mc_protocols.py}"
DATASET="${ABLATION_DATASET_ROOT:-$ROOT/dataset/processed/sabdab_graph_v4_train}"
COMMON950="$ROOT/outputs/benchmark_B/manifests/common950/benchmarkB_targets_common950.csv"
OAS_PRIOR="$ROOT/dataset/processed/oas_prior_strict_train/oas_chain_prior_train.json"
OUT="$RUNROOT/benchmarkB_direct10"
mkdir -p "$OUT"

SAMPLE_IDS="$(python - "$COMMON950" <<'PY'
import sys,pandas as pd
d=pd.read_csv(sys.argv[1],dtype=str)
assert len(d)==950 and d.sample_id.nunique()==950
print(",".join(d.sample_id.tolist()))
PY
)"

if [[ ! -f "$OUT/sample_level_designs.csv" ]]; then
  CUDA_VISIBLE_DEVICES="$GPU" python "$SUITE_DIR/infer_ablation.py" \
    --base-infer "$BASE_INFER" --variant "$VARIANT" \
    --protocol fair100 --stage sample --dataset_root "$DATASET" --split test \
    --checkpoint "$CKPT" --output_dir "$OUT" --sample_ids "$SAMPLE_IDS" \
    --oas_prior_json "$OAS_PRIOR" --mc_passes 10 --raw_draws 10 \
    --preselect_top_k 10 --final_top_n 10 --temperature 2.0 \
    --top_k 0 --top_p 1.0 --sample_seed 2026 --device cuda --resume \
    > "$OUT/direct10_sample.log" 2>&1
fi

python - "$OUT/sample_level_designs.csv" <<'PY'
import sys,pandas as pd
d=pd.read_csv(sys.argv[1],dtype=str); c=d.groupby("sample_id").size()
assert len(d)==9500, f"STOP: rows={len(d)}"
assert d.sample_id.nunique()==950 and (c==10).all()
assert d.design_id.nunique()==9500
print("[PASS] sequence direct10 = 950 x 10 raw occurrences")
PY

if [[ ! -f "$OUT/sample_level_designs_with_structure.csv" ]]; then
  CUDA_VISIBLE_DEVICES="$GPU" python "$SUITE_DIR/infer_ablation.py" \
    --base-infer "$BASE_INFER" --variant "$VARIANT" \
    --protocol fair100 --stage structure --dataset_root "$DATASET" --split test \
    --checkpoint "$CKPT" --output_dir "$OUT" \
    --selected_csv "$OUT/sample_level_designs.csv" \
    --structure_noise_std 0.0 --backbone_shard_size 1000 --device cuda \
    > "$OUT/direct10_structure.log" 2>&1
fi

python - "$OUT/sample_level_designs_with_structure.csv" <<'PY'
import sys,pandas as pd
from pathlib import Path
d=pd.read_csv(sys.argv[1],dtype=str); c=d.groupby("sample_id").size()
assert len(d)==9500 and d.sample_id.nunique()==950 and (c==10).all()
assert d.design_id.nunique()==9500 and d.backbone_key.nunique()==9500
miss=[x for x in d.backbone_pred_pt.dropna().unique() if not Path(x).is_file()]
assert not miss, f"STOP: missing backbone shards: {miss[:5]}"
print("[PASS] candidate-conditioned structure table = 950 x 10")
PY
echo "[PASS] direct10 sequence + structure ready: $OUT"
echo "NEXT: bash $SUITE_DIR/export_native_pdb_v7.sh $VARIANT $SEED"
