#!/usr/bin/env bash
set -euo pipefail

COMMAND="${1:-all}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PROJECT_ROOT="${PROJECT_ROOT:-/data/lis/xabgen_v2}"
GRAPH_ROOT="${GRAPH_ROOT:-$PROJECT_ROOT/dataset/processed/sabdab_graph_v4_train}"
OAS_CDR_CSV="${OAS_CDR_CSV:-$PROJECT_ROOT/dataset/oas_human_paired_strict_v2/manifests/oas_human_paired_strict_v3_1.csv.gz}"
THERA_CSV="${THERA_CSV:-$PROJECT_ROOT/dataset/therasabdab/component_split_direct_fv_v2/thera_all_split_arms.csv}"
DEV4_ROOT="${DEV4_ROOT:-$PROJECT_ROOT/dataset/processed/developability/v35_new_split_20260728}"
PYTHON_BIN="${PYTHON_BIN:-python}"
ALLOW_HEAVY_ONLY="${ALLOW_HEAVY_ONLY:-1}"

GRAPH_DIR="$DEV4_ROOT/graph"
OAS_DIR="$DEV4_ROOT/oas"
THERA_DIR="$DEV4_ROOT/thera"
AUDIT_DIR="$DEV4_ROOT/audit"

die() {
  echo "ERROR: $*" >&2
  exit 2
}

require_path() {
  test -e "$1" || die "required path does not exist: $1"
}

build_graph() {
  require_path "$GRAPH_ROOT"
  extra=()
  if test "$ALLOW_HEAVY_ONLY" = "1"; then
    extra=(--allow_heavy_only)
  fi
  "$PYTHON_BIN" "$SCRIPT_DIR/build_graph_dev4_table.py" \
    --graph_root "$GRAPH_ROOT" \
    --out_dir "$GRAPH_DIR" \
    --expected_counts train=3467,val=399,test=1001 \
    "${extra[@]}"
}

build_oas() {
  require_path "$OAS_CDR_CSV"
  "$PYTHON_BIN" "$SCRIPT_DIR/build_oas_dev4_table.py" \
    --oas_csv "$OAS_CDR_CSV" \
    --out_dir "$OAS_DIR" \
    --expected_counts train=80000,val=10000,test=10000
}

build_thera() {
  require_path "$THERA_CSV"
  "$PYTHON_BIN" "$SCRIPT_DIR/build_thera_dev4_table.py" \
    --thera_csv "$THERA_CSV" \
    --out_dir "$THERA_DIR" \
    --expected_counts train=966,val=121,test=122 \
    --scheme imgt
}

audit_all() {
  "$PYTHON_BIN" "$SCRIPT_DIR/audit_dev4_inputs.py" \
    --graph_root "$GRAPH_ROOT" \
    --graph_dev4_csv "$GRAPH_DIR/graph_dev4.csv" \
    --graph_norm_json "$GRAPH_DIR/graph_dev4_train_norm.json" \
    --oas_csv "$OAS_CDR_CSV" \
    --oas_dev4_csv "$OAS_DIR/oas_dev4.csv" \
    --oas_norm_json "$OAS_DIR/oas_dev4_train_norm.json" \
    --thera_csv "$THERA_CSV" \
    --thera_dev4_csv "$THERA_DIR/thera_dev4.csv" \
    --thera_norm_json "$THERA_DIR/thera_dev4_train_norm.json" \
    --out_dir "$AUDIT_DIR"
}

case "$COMMAND" in
  graph)
    build_graph
    ;;
  oas)
    build_oas
    ;;
  thera)
    build_thera
    ;;
  audit)
    audit_all
    ;;
  all)
    build_graph
    build_oas
    build_thera
    audit_all
    ;;
  *)
    cat <<'USAGE'
Usage:
  run_prepare_dev4.sh graph
  run_prepare_dev4.sh oas
  run_prepare_dev4.sh thera
  run_prepare_dev4.sh audit
  run_prepare_dev4.sh all

All normalization statistics are fitted from the corresponding train split.
Set ALLOW_HEAVY_ONLY=0 to fail on VHH/heavy-only graph samples.
USAGE
    exit 2
    ;;
esac
