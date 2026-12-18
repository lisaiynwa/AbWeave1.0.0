#!/usr/bin/env bash
set -euo pipefail
VARIANT="${1:?variant required}"
SEED="${2:?seed required}"
GPU="${3:-0}"

ROOT="${ROOT:-/data/lis/xabgen_v2}"
SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_TRAINER="${BASE_TRAINER:-$ROOT/scripts/training/train_joint_transformer_split_aware_dev4.py}"
FULL_ROOT="${FULL_ROOT:-$ROOT/outputs/xabgen_v35_sabdab2_dev4_retrain_20260728}"
OUTROOT="${ABLATION_OUTROOT:-$ROOT/outputs/abweave_nmi_ablation_v1}"
RUNROOT="$OUTROOT/$VARIANT/seed_${SEED}"

GRAPH_ROOT="$ROOT/dataset/processed/sabdab_graph_v4_train"
OAS_CDR="$ROOT/dataset/oas_human_paired_strict_v2/manifests/oas_human_paired_strict_v3_1.csv.gz"
THERA="$ROOT/dataset/therasabdab/component_split_direct_fv_v2/thera_all_split_arms.csv"
OAS_PRIOR="$ROOT/dataset/processed/oas_prior_strict_train/oas_chain_prior_train.json"
DEV4_ROOT="$ROOT/dataset/processed/developability/v35_new_split_20260728"
GRAPH_DEV4="$DEV4_ROOT/graph/graph_dev4.csv"
GRAPH_NORM="$DEV4_ROOT/graph/graph_dev4_train_norm.json"
OAS_DEV4="$DEV4_ROOT/oas/oas_dev4.csv"
THERA_DEV4="$DEV4_ROOT/thera/thera_dev4.csv"
THERA_NORM="$DEV4_ROOT/thera/thera_dev4_train_norm.json"

JOINT_EPOCHS="${JOINT_EPOCHS:-200}"
GRAPH_DEV4_EPOCHS="${GRAPH_DEV4_EPOCHS:-200}"
OAS_DEV4_EPOCHS="${OAS_DEV4_EPOCHS:-200}"
THERA_DEV4_EPOCHS="${THERA_DEV4_EPOCHS:-141}"

case "$VARIANT" in full|node_only|node_pair|recycle1|no_interface|no_oas|no_pairdist) ;; 
  *) echo "STOP: unknown variant=$VARIANT"; exit 2;; esac

bash "$SUITE_DIR/preflight_ablation.sh"

OAS_CKPT="${OAS_PRETRAIN_CKPT:-}"
if [[ -z "$OAS_CKPT" ]]; then
  OAS_CKPT="$(head -n1 "$FULL_ROOT/01_oas_cdr_pretrain/epoch_selection/selected_checkpoint.txt")"
fi

mkdir -p "$RUNROOT"
cat > "$RUNROOT/run_identity.txt" <<EOF
variant=$VARIANT
seed=$SEED
gpu=$GPU
base_trainer=$BASE_TRAINER
oas_pretrain_checkpoint=$OAS_CKPT
joint_epochs=$JOINT_EPOCHS
graph_dev4_epochs=$GRAPH_DEV4_EPOCHS
oas_dev4_epochs=$OAS_DEV4_EPOCHS
thera_dev4_epochs=$THERA_DEV4_EPOCHS
EOF
sha256sum "$BASE_TRAINER" "$SUITE_DIR/train_ablation.py" "$SUITE_DIR/ablation_runtime.py" > "$RUNROOT/code.sha256"

COMMON=(
 --base-trainer "$BASE_TRAINER" --variant "$VARIANT"
 --train_mode joint --dataset_root "$GRAPH_ROOT"
 --thera_csv "$THERA" --oas_cdr_csv "$OAS_CDR" --oas_prior_json "$OAS_PRIOR"
 --require_predefined_splits --thera_pair_reweight
 --device cuda --d_model 256 --pair_dim 64 --global_dim 64 --n_heads 8 --n_layers 6 --dropout 0.1
 --recycle_steps 3 --diffusion_steps 2 --diffusion_max_step 2.0 --edge_chunk_size 12000
 --structure_noise_std 0.03 --val_structure_noise_std 0.0 --pair_dist_k 16 --delta_guard_threshold 8.0
 --oas_batch_size 32 --oas_mask_prob 0.30 --oas_train_full_mask_prob 0.25
 --oas_val_mask_mode all_cdr --oas_max_rows 0 --oas_max_len 280 --oas_val_batches 1000
 --thera_batch_size 16
 --lambda_seq 1.0 --lambda_ca 1.5 --lambda_bb 1.0 --lambda_ca_coarse 0.3 --lambda_bb_coarse 0.3
 --lambda_pair_dist 0.2 --lambda_anchor 0.5 --lambda_delta_guard 0.05 --lambda_bond 0.1
 --lambda_node_bb_cons 0.5 --lambda_refine_cons 0.03
 --lambda_contact 0.05 --lambda_paratope 0.05 --lambda_oas_prior 0.05
 --weight_decay 0.0001 --seed "$SEED" --save_every_epoch
)

select_stage(){
  local SDIR="$1"
  python "$SUITE_DIR/select_epoch_ablation.py" --metrics-csv "$SDIR/metrics.csv" \
    --checkpoint-dir "$SDIR/epoch_checkpoints" --out-dir "$SDIR/epoch_selection"
  head -n1 "$SDIR/epoch_selection/selected_checkpoint.txt"
}

run_stage(){
  local NAME="$1"; shift
  local INIT="$1"; shift
  local EPOCHS="$1"; shift
  local LR="$1"; shift
  local OAS_W="$1"; shift
  local OAS_STEPS="$1"; shift
  local THERA_W="$1"; shift
  local SDIR="$RUNROOT/$NAME"
  mkdir -p "$SDIR/logs" "$SDIR/epoch_checkpoints"

  if [[ -f "$SDIR/epoch_selection/selected_checkpoint.txt" ]]; then
    local P; P="$(head -n1 "$SDIR/epoch_selection/selected_checkpoint.txt")"
    test -f "$P" || { echo "STOP: stale selected checkpoint $P"; exit 2; }
    echo "[RESUME-STAGE] $NAME -> $P" >&2
    printf '%s\n' "$P"; return 0
  fi
  if [[ -s "$SDIR/metrics.csv" || -f "$SDIR/last.pt" ]]; then
    echo "STOP: partial stage exists without completed selection: $SDIR" >&2
    echo "Inspect it; do not silently restart." >&2
    exit 2
  fi

  local INIT_ARGS=()
  if [[ -n "$INIT" ]]; then
    test -f "$INIT" || { echo "STOP: init missing $INIT"; exit 2; }
    INIT_ARGS=(--load_weights "$INIT")
  fi

  echo "[RUN] $VARIANT seed=$SEED stage=$NAME init=${INIT:-RANDOM}" >&2
  CUDA_VISIBLE_DEVICES="$GPU" python "$SUITE_DIR/train_ablation.py" \
    "${COMMON[@]}" --stage_name "$NAME" --save_dir "$SDIR" \
    --save_epoch_dir "$SDIR/epoch_checkpoints" "${INIT_ARGS[@]}" \
    --epochs "$EPOCHS" --lr "$LR" --oas_weight "$OAS_W" \
    --oas_steps_per_epoch "$OAS_STEPS" --thera_weight "$THERA_W" \
    --metrics_csv "$SDIR/metrics.csv" "$@" > "$SDIR/logs/train.log" 2>&1
  select_stage "$SDIR"
}

if [[ "$VARIANT" == "no_oas" ]]; then INIT2=""; OAS2=0; OASSTEP2=0
else INIT2="$OAS_CKPT"; OAS2=0.20; OASSTEP2=300; fi

S2="$(run_stage 02_joint_sabdab2 "$INIT2" "$JOINT_EPOCHS" 1e-4 "$OAS2" "$OASSTEP2" 0.05 \
 --lambda_dev4 0 --lambda_oas_dev4 0 --lambda_thera_dev4 0 | tail -n1)"

if [[ "$VARIANT" == "no_oas" ]]; then OAS3=0; OASSTEP3=0
else OAS3=0.10; OASSTEP3=200; fi
S3="$(run_stage 03_graph_dev4 "$S2" "$GRAPH_DEV4_EPOCHS" 1e-4 "$OAS3" "$OASSTEP3" 0.03 \
 --graph_dev4_csv "$GRAPH_DEV4" --dev4_norm_json "$GRAPH_NORM" \
 --lambda_dev4 0.03 --lambda_oas_dev4 0 --lambda_thera_dev4 0 | tail -n1)"

if [[ "$VARIANT" == "no_oas" ]]; then
  S4="$S3"; echo "[ABLATION] Stage4 OAS-DEV4 skipped" > "$RUNROOT/04_oas_dev4_SKIPPED.txt"
else
  S4="$(run_stage 04_oas_dev4 "$S3" "$OAS_DEV4_EPOCHS" 5e-5 0.10 150 0.03 \
    --graph_dev4_csv "$GRAPH_DEV4" --dev4_norm_json "$GRAPH_NORM" \
    --oas_dev4_csv "$OAS_DEV4" --oas_dev4_norm_json "$GRAPH_NORM" \
    --lambda_dev4 0.03 --lambda_oas_dev4 0.01 --lambda_thera_dev4 0 | tail -n1)"
fi

if [[ "$VARIANT" == "no_oas" ]]; then OAS5=0; OASSTEP5=0
else OAS5=0.05; OASSTEP5=80; fi
S5="$(run_stage 05_thera_dev4 "$S4" "$THERA_DEV4_EPOCHS" 2e-5 "$OAS5" "$OASSTEP5" 0.02 \
 --graph_dev4_csv "$GRAPH_DEV4" --dev4_norm_json "$GRAPH_NORM" \
 --oas_dev4_csv "$OAS_DEV4" --oas_dev4_norm_json "$GRAPH_NORM" \
 --thera_dev4_csv "$THERA_DEV4" --thera_dev4_norm_json "$THERA_NORM" \
 --lambda_dev4 0.02 --lambda_oas_dev4 0.005 --lambda_thera_dev4 0.005 | tail -n1)"

python "$SUITE_DIR/audit_checkpoint.py" --checkpoint "$S5" --variant "$VARIANT" --seed "$SEED"
printf '%s\n' "$S5" > "$RUNROOT/final_selected_checkpoint.txt"
echo "[PASS] training complete variant=$VARIANT seed=$SEED"
echo "[PASS] final=$S5"
