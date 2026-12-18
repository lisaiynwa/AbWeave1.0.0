#!/usr/bin/env bash
set -euo pipefail

COMMAND="${1:-}"
TRAINING_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_ROOT="${XABGEN_SCRIPTS_ROOT:-$(cd "$TRAINING_DIR/.." && pwd)}"
DEVELOPABILITY_DIR="$SCRIPTS_ROOT/developability"

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPTS_ROOT/.." && pwd)}"
GRAPH_ROOT="${GRAPH_ROOT:-$PROJECT_ROOT/dataset/processed/sabdab_graph_v4_train}"
OAS_CDR_CSV="${OAS_CDR_CSV:-$PROJECT_ROOT/dataset/oas_human_paired_strict_v2/manifests/oas_human_paired_strict_v3_1.csv.gz}"
THERA_CSV="${THERA_CSV:-$PROJECT_ROOT/dataset/therasabdab/component_split_direct_fv_v2/thera_all_split_arms.csv}"
OAS_PRIOR_JSON="${OAS_PRIOR_JSON:-$PROJECT_ROOT/dataset/processed/oas_prior_strict_train/oas_chain_prior_train.json}"
DEV4_ROOT="${DEV4_ROOT:-$PROJECT_ROOT/dataset/processed/developability/v35_new_split_20260728}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/xabgen_v35_sabdab2_dev4_retrain_20260728}"

GRAPH_DEV4_CSV="${GRAPH_DEV4_CSV:-$DEV4_ROOT/graph/graph_dev4.csv}"
GRAPH_DEV4_NORM="${GRAPH_DEV4_NORM:-$DEV4_ROOT/graph/graph_dev4_train_norm.json}"
OAS_DEV4_CSV="${OAS_DEV4_CSV:-$DEV4_ROOT/oas/oas_dev4.csv}"
THERA_DEV4_CSV="${THERA_DEV4_CSV:-$DEV4_ROOT/thera/thera_dev4.csv}"
THERA_DEV4_NORM="${THERA_DEV4_NORM:-$DEV4_ROOT/thera/thera_dev4_train_norm.json}"
DEV4_AUDIT_JSON="${DEV4_AUDIT_JSON:-$DEV4_ROOT/audit/dev4_input_audit.json}"

TRAIN_SCRIPT="${TRAIN_SCRIPT:-$TRAINING_DIR/train_joint_transformer_split_aware_dev4.py}"
SELECT_SCRIPT="${SELECT_SCRIPT:-$TRAINING_DIR/select_best_epoch.py}"
PREPARE_SCRIPT="${PREPARE_SCRIPT:-$DEVELOPABILITY_DIR/run_prepare_dev4.sh}"
IMPORT_CHECK_SCRIPT="${IMPORT_CHECK_SCRIPT:-$TRAINING_DIR/check_imports.py}"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID="${GPU_ID:-0}"
SELECTION_POLICY="${SELECTION_POLICY:-max}"
RESUME_EXACT="${RESUME_EXACT:-}"

OAS_EPOCHS="${OAS_EPOCHS:-300}"
JOINT_EPOCHS="${JOINT_EPOCHS:-200}"
GRAPH_DEV4_EPOCHS="${GRAPH_DEV4_EPOCHS:-200}"
OAS_DEV4_EPOCHS="${OAS_DEV4_EPOCHS:-200}"
THERA_DEV4_EPOCHS="${THERA_DEV4_EPOCHS:-200}"

STEP1="$OUTPUT_ROOT/01_oas_cdr_pretrain"
STEP2="$OUTPUT_ROOT/02_joint_sabdab2"
STEP3="$OUTPUT_ROOT/03_graph_dev4"
STEP4="$OUTPUT_ROOT/04_oas_dev4"
STEP5="$OUTPUT_ROOT/05_thera_dev4"

export MPLCONFIGDIR="${MPLCONFIGDIR:-$OUTPUT_ROOT/.matplotlib}"
export XABGEN_SCRIPTS_ROOT="$SCRIPTS_ROOT"
export PYTHONPATH="$SCRIPTS_ROOT${PYTHONPATH:+:$PYTHONPATH}"

die() {
  echo "ERROR: $*" >&2
  exit 2
}

require_path() {
  test -e "$1" || die "required path does not exist: $1"
}

assert_model_imports() {
  require_path "$IMPORT_CHECK_SCRIPT"
  require_path "$SCRIPTS_ROOT/models/joint_seq_struct_transformer.py"
  require_path "$SCRIPTS_ROOT/models/modules/tri_context_block.py"
  require_path "$SCRIPTS_ROOT/utils/structure_inputs_v35.py"
  "$PYTHON_BIN" "$IMPORT_CHECK_SCRIPT" --scripts_root "$SCRIPTS_ROOT"
}

assert_dev4_audit_passed() {
  require_path "$DEV4_AUDIT_JSON"
  "$PYTHON_BIN" - "$DEV4_AUDIT_JSON" <<'PY'
import json
import sys

path = sys.argv[1]
obj = json.load(open(path, encoding="utf-8"))
if obj.get("audit_passed") is not True:
    raise SystemExit(f"DEV4 input audit did not pass: {path}")
if obj.get("problems"):
    raise SystemExit(f"DEV4 input audit contains problems: {obj['problems']}")
policy = obj.get("normalization_policy", {})
if policy.get("test_rows_used_for_normalization") is not False:
    raise SystemExit("normalization leakage guard did not pass")
print("[PASS] frozen DEV4 input audit")
PY
}

assert_stage_startable() {
  local step_dir="$1"
  local running_file="$step_dir/.running"
  local complete_file="$step_dir/.complete"
  mkdir -p "$step_dir/epoch_checkpoints" "$step_dir/logs"
  if test -f "$running_file"; then
    local old_pid
    old_pid="$(sed -n '1p' "$running_file" 2>/dev/null || true)"
    if test -n "$old_pid" && kill -0 "$old_pid" 2>/dev/null; then
      die "stage is already running with PID $old_pid: $step_dir"
    fi
    rm -f "$running_file"
  fi
  if test -f "$complete_file" && test -z "$RESUME_EXACT"; then
    die "stage is already complete: $step_dir"
  fi
  if test -z "$RESUME_EXACT"; then
    if test -s "$step_dir/metrics.csv" || test -f "$step_dir/last.pt"; then
      die "existing outputs found; use a new OUTPUT_ROOT or RESUME_EXACT=last.pt"
    fi
  else
    require_path "$RESUME_EXACT"
  fi
}

mark_running() {
  local step_dir="$1"
  printf '%s\n' "$$" > "$step_dir/.running"
  rm -f "$step_dir/.complete"
}

mark_complete() {
  local step_dir="$1"
  rm -f "$step_dir/.running"
  printf 'completed_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$step_dir/.complete"
}

selected_checkpoint() {
  local step_dir="$1"
  local path_file="$step_dir/epoch_selection/selected_checkpoint.txt"
  require_path "$path_file"
  local checkpoint
  checkpoint="$(sed -n '1p' "$path_file")"
  require_path "$checkpoint"
  printf '%s\n' "$checkpoint"
}

select_stage() {
  local step_dir="$1"
  local stage="$2"
  require_path "$step_dir/.complete"
  require_path "$step_dir/metrics.csv"
  "$PYTHON_BIN" "$SELECT_SCRIPT" \
    --metrics_csv "$step_dir/metrics.csv" \
    --stage "$stage" \
    --checkpoint_dir "$step_dir/epoch_checkpoints" \
    --selection_policy "$SELECTION_POLICY" \
    --out_dir "$step_dir/epoch_selection"
  selected_checkpoint "$step_dir"
}

resume_args=()
if test -n "$RESUME_EXACT"; then
  resume_args=(--resume_exact "$RESUME_EXACT")
fi

common_arch=(
  --device cuda
  --d_model 256
  --pair_dim 64
  --global_dim 64
  --n_heads 8
  --n_layers 6
  --dropout 0.1
  --recycle_steps 3
  --diffusion_steps 2
  --diffusion_max_step 2.0
  --edge_chunk_size 12000
)

common_joint=(
  --train_mode joint
  --dataset_root "$GRAPH_ROOT"
  --thera_csv "$THERA_CSV"
  --oas_cdr_csv "$OAS_CDR_CSV"
  --oas_prior_json "$OAS_PRIOR_JSON"
  --require_predefined_splits
  --thera_pair_reweight
  --structure_noise_std 0.03
  --val_structure_noise_std 0.0
  --oas_batch_size 32
  --oas_mask_prob 0.30
  --oas_train_full_mask_prob 0.25
  --oas_val_mask_mode all_cdr
  --oas_max_rows 0
  --oas_max_len 280
  --thera_batch_size 16
  --lambda_seq 1.0
  --lambda_ca 1.5
  --lambda_bb 1.0
  --lambda_pair_dist 0.2
  --lambda_anchor 0.5
  --lambda_delta_guard 0.05
  --delta_guard_threshold 8.0
  --lambda_node_bb_cons 0.5
  --lambda_bond 0.1
  --lambda_refine_cons 0.03
  --lambda_oas_prior 0.05
  --save_every_epoch
)

run_joint_stage() {
  local step_dir="$1"
  local stage_name="$2"
  local init_checkpoint="$3"
  local epochs="$4"
  local lr="$5"
  local oas_weight="$6"
  local oas_steps="$7"
  local thera_weight="$8"
  shift 8
  local stage_args=("$@")

  assert_model_imports
  assert_dev4_audit_passed
  assert_stage_startable "$step_dir"
  mark_running "$step_dir"
  trap 'rm -f "$step_dir/.running"' EXIT INT TERM
  init_args=(--load_weights "$init_checkpoint")
  if test -n "$RESUME_EXACT"; then
    init_args=("${resume_args[@]}")
  fi

  env CUDA_VISIBLE_DEVICES="$GPU_ID" \
  "$PYTHON_BIN" "$TRAIN_SCRIPT" \
    "${common_arch[@]}" \
    "${common_joint[@]}" \
    --stage_name "$stage_name" \
    --save_dir "$step_dir" \
    "${init_args[@]}" \
    --epochs "$epochs" \
    --lr "$lr" \
    --oas_weight "$oas_weight" \
    --oas_steps_per_epoch "$oas_steps" \
    --oas_val_batches 1000 \
    --thera_weight "$thera_weight" \
    "${stage_args[@]}" \
    --metrics_csv "$step_dir/metrics.csv"

  mark_complete "$step_dir"
  trap - EXIT INT TERM
}

case "$COMMAND" in
  check-imports)
    assert_model_imports
    ;;

  prepare-dev4)
    require_path "$PREPARE_SCRIPT"
    bash "$PREPARE_SCRIPT" all
    ;;

  audit)
    require_path "$PREPARE_SCRIPT"
    bash "$PREPARE_SCRIPT" audit
    assert_dev4_audit_passed
    ;;

  train-oas)
    assert_model_imports
    assert_dev4_audit_passed
    assert_stage_startable "$STEP1"
    mark_running "$STEP1"
    trap 'rm -f "$STEP1/.running"' EXIT INT TERM
    env CUDA_VISIBLE_DEVICES="$GPU_ID" \
    "$PYTHON_BIN" "$TRAIN_SCRIPT" \
      "${common_arch[@]}" \
      --train_mode oas_pretrain \
      --stage_name oas_pretrain \
      --save_dir "$STEP1" \
      --oas_cdr_csv "$OAS_CDR_CSV" \
      --require_predefined_splits \
      "${resume_args[@]}" \
      --epochs "$OAS_EPOCHS" \
      --lr 2e-4 \
      --oas_batch_size 64 \
      --oas_mask_prob 0.30 \
      --oas_train_full_mask_prob 0.25 \
      --oas_val_mask_mode all_cdr \
      --oas_max_len 280 \
      --oas_max_rows 0 \
      --oas_weight 1.0 \
      --oas_steps_per_epoch 500 \
      --oas_val_batches 1000 \
      --lambda_dev4 0 \
      --lambda_oas_dev4 0 \
      --lambda_thera_dev4 0 \
      --save_every_epoch \
      --metrics_csv "$STEP1/metrics.csv"
    mark_complete "$STEP1"
    trap - EXIT INT TERM
    ;;

  select-oas)
    select_stage "$STEP1" oas_pretrain
    ;;

  train-joint)
    OAS_BEST="$(selected_checkpoint "$STEP1")"
    run_joint_stage \
      "$STEP2" joint_sabdab2 "$OAS_BEST" "$JOINT_EPOCHS" 1e-4 \
      0.20 300 0.05 \
      --lambda_dev4 0 \
      --lambda_oas_dev4 0 \
      --lambda_thera_dev4 0
    ;;

  select-joint)
    select_stage "$STEP2" joint
    ;;

  train-graph-dev4)
    JOINT_BEST="$(selected_checkpoint "$STEP2")"
    run_joint_stage \
      "$STEP3" graph_dev4 "$JOINT_BEST" "$GRAPH_DEV4_EPOCHS" 1e-4 \
      0.10 200 0.03 \
      --graph_dev4_csv "$GRAPH_DEV4_CSV" \
      --dev4_norm_json "$GRAPH_DEV4_NORM" \
      --lambda_dev4 0.03 \
      --lambda_oas_dev4 0 \
      --lambda_thera_dev4 0
    ;;

  select-graph-dev4)
    select_stage "$STEP3" graph_dev4
    ;;

  train-oas-dev4)
    GRAPH_BEST="$(selected_checkpoint "$STEP3")"
    run_joint_stage \
      "$STEP4" oas_dev4 "$GRAPH_BEST" "$OAS_DEV4_EPOCHS" 5e-5 \
      0.10 150 0.03 \
      --graph_dev4_csv "$GRAPH_DEV4_CSV" \
      --dev4_norm_json "$GRAPH_DEV4_NORM" \
      --oas_dev4_csv "$OAS_DEV4_CSV" \
      --oas_dev4_norm_json "$GRAPH_DEV4_NORM" \
      --lambda_dev4 0.03 \
      --lambda_oas_dev4 0.01 \
      --lambda_thera_dev4 0
    ;;

  select-oas-dev4)
    select_stage "$STEP4" oas_dev4
    ;;

  train-thera-dev4)
    OAS_DEV4_BEST="$(selected_checkpoint "$STEP4")"
    run_joint_stage \
      "$STEP5" thera_dev4 "$OAS_DEV4_BEST" "$THERA_DEV4_EPOCHS" 2e-5 \
      0.05 80 0.02 \
      --graph_dev4_csv "$GRAPH_DEV4_CSV" \
      --dev4_norm_json "$GRAPH_DEV4_NORM" \
      --oas_dev4_csv "$OAS_DEV4_CSV" \
      --oas_dev4_norm_json "$GRAPH_DEV4_NORM" \
      --thera_dev4_csv "$THERA_DEV4_CSV" \
      --thera_dev4_norm_json "$THERA_DEV4_NORM" \
      --lambda_dev4 0.02 \
      --lambda_oas_dev4 0.005 \
      --lambda_thera_dev4 0.005
    ;;

  select-thera-dev4)
    select_stage "$STEP5" thera_dev4
    FINAL_BEST="$(selected_checkpoint "$STEP5")"
    OAS_BEST="$(selected_checkpoint "$STEP1")"
    JOINT_BEST="$(selected_checkpoint "$STEP2")"
    GRAPH_BEST="$(selected_checkpoint "$STEP3")"
    OAS_DEV4_BEST="$(selected_checkpoint "$STEP4")"
    "$PYTHON_BIN" - \
      "$OUTPUT_ROOT/five_stage_training_result.json" \
      "$OAS_BEST" "$JOINT_BEST" "$GRAPH_BEST" \
      "$OAS_DEV4_BEST" "$FINAL_BEST" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
names = [
    "stage01_oas_checkpoint",
    "stage02_joint_checkpoint",
    "stage03_graph_dev4_checkpoint",
    "stage04_oas_dev4_checkpoint",
    "stage05_thera_dev4_checkpoint",
]
payload = {
    name: str(Path(value).resolve())
    for name, value in zip(names, sys.argv[2:])
}
payload.update(
    {
        "final_checkpoint": payload["stage05_thera_dev4_checkpoint"],
        "selection_uses_validation_only": True,
        "test_metrics_used_for_selection": False,
        "normalization_uses_train_only": True,
        "cross_stage_loads_weights_only": True,
    }
)
out.write_text(
    json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
print(json.dumps(payload, indent=2, ensure_ascii=False))
PY
    ;;

  status)
    echo "PROJECT_ROOT=$PROJECT_ROOT"
    echo "SCRIPTS_ROOT=$SCRIPTS_ROOT"
    echo "OUTPUT_ROOT=$OUTPUT_ROOT"
    for path in \
      "$DEV4_AUDIT_JSON" \
      "$STEP1/epoch_selection/selected_checkpoint.txt" \
      "$STEP2/epoch_selection/selected_checkpoint.txt" \
      "$STEP3/epoch_selection/selected_checkpoint.txt" \
      "$STEP4/epoch_selection/selected_checkpoint.txt" \
      "$STEP5/epoch_selection/selected_checkpoint.txt" \
      "$OUTPUT_ROOT/five_stage_training_result.json"
    do
      if test -e "$path"; then
        echo "FOUND $path"
      else
        echo "WAIT  $path"
      fi
    done
    ;;

  *)
    cat <<'USAGE'
Usage:
  run_stepwise_training_dev4.sh check-imports
  run_stepwise_training_dev4.sh prepare-dev4
  run_stepwise_training_dev4.sh audit
  run_stepwise_training_dev4.sh train-oas
  run_stepwise_training_dev4.sh select-oas
  run_stepwise_training_dev4.sh train-joint
  run_stepwise_training_dev4.sh select-joint
  run_stepwise_training_dev4.sh train-graph-dev4
  run_stepwise_training_dev4.sh select-graph-dev4
  run_stepwise_training_dev4.sh train-oas-dev4
  run_stepwise_training_dev4.sh select-oas-dev4
  run_stepwise_training_dev4.sh train-thera-dev4
  run_stepwise_training_dev4.sh select-thera-dev4
  run_stepwise_training_dev4.sh status

Cross-stage transitions use weights only and restart epoch numbering at 1.
For exact same-stage recovery, set RESUME_EXACT=/path/to/stage/last.pt; the
corresponding *_EPOCHS value is then the number of additional epochs.
USAGE
    exit 2
    ;;
esac
