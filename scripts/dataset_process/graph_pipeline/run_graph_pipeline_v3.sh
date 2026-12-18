#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${NUMBERED_SPLIT_CSV:?Set NUMBERED_SPLIT_CSV to the numbered CSV with frozen splits}"

PYTHON_EXE="${PYTHON_EXE:-python}"
PROJECT_ROOT="${PROJECT_ROOT:-/data/lis/xabgen_v2}"
RUN_TAG="${RUN_TAG:-sabdab_graph_v3}"
SPLIT_COL="${SPLIT_COL:-split}"
SAMPLE_ID_COL="${SAMPLE_ID_COL:-}"
STRUCTURE_ROOT="${STRUCTURE_ROOT:-}"
PROCESSED_ROOT="${PROCESSED_ROOT:-${PROJECT_ROOT}/dataset/processed}"
RUN_ROOT="${RUN_ROOT:-${PROCESSED_ROOT}/${RUN_TAG}}"
GRAPH_DIR="${GRAPH_DIR:-${RUN_ROOT}/01_graph_metadata}"
BASE_PT_DIR="${BASE_PT_DIR:-${RUN_ROOT}/02_pt_base}"
ESM_PT_DIR="${ESM_PT_DIR:-${RUN_ROOT}/03_pt_esm2}"
FINAL_PT_DIR="${FINAL_PT_DIR:-${RUN_ROOT}/04_pt_esm2_epitope}"
ESM_CACHE_DIR="${ESM_CACHE_DIR:-${PROCESSED_ROOT}/feature_cache/esm2_masked_v3}"

SPATIAL_CUTOFF="${SPATIAL_CUTOFF:-10.0}"
INTERFACE_CUTOFF="${INTERFACE_CUTOFF:-10.0}"
MIN_CHAIN_IDENTITY="${MIN_CHAIN_IDENTITY:-0.95}"
MIN_ANNOTATION_COVERAGE="${MIN_ANNOTATION_COVERAGE:-0.95}"
ANNOTATION_SPAN_POLICY="${ANNOTATION_SPAN_POLICY:-anarci}"
MIN_CDR_FULL_BB_FRACTION="${MIN_CDR_FULL_BB_FRACTION:-1.0}"
MIN_CDR_ANTIGEN_CONTACTS="${MIN_CDR_ANTIGEN_CONTACTS:-1}"
MAX_TRAIN_FAILURE_FRACTION="${MAX_TRAIN_FAILURE_FRACTION:-0.05}"
GRAPH_FAILURE_POLICY="${GRAPH_FAILURE_POLICY:-quarantine_qc}"
MIN_SPLIT_RETENTION="${MIN_SPLIT_RETENTION:-0.50}"

ESM_MODEL="${ESM_MODEL:-esm2_t33_650M_UR50D}"
ESM_DEVICE="${ESM_DEVICE:-cuda}"
ESM_MAX_TOKENS="${ESM_MAX_TOKENS:-4096}"
ESM_STORAGE_DTYPE="${ESM_STORAGE_DTYPE:-float16}"

EPITOPE_CUTOFF="${EPITOPE_CUTOFF:-5.0}"
EPITOPE_DISTANCE_CLIP="${EPITOPE_DISTANCE_CLIP:-20.0}"
EPITOPE_SOURCE="${EPITOPE_SOURCE:-all_antibody}"

mkdir -p "${RUN_ROOT}"

sample_id_args=()
if [[ -n "${SAMPLE_ID_COL}" ]]; then
  sample_id_args=(--sample_id_col "${SAMPLE_ID_COL}")
fi
structure_root_args=()
if [[ -n "${STRUCTURE_ROOT}" ]]; then
  structure_root_args=(--structure_root "${STRUCTURE_ROOT}")
fi

"${PYTHON_EXE}" "${SCRIPT_DIR}/build_graph_metadata_precomputed_v3.py" \
  --input_csv "${NUMBERED_SPLIT_CSV}" \
  --out_dir "${GRAPH_DIR}" \
  --split_col "${SPLIT_COL}" \
  "${sample_id_args[@]}" \
  "${structure_root_args[@]}" \
  --spatial_cutoff "${SPATIAL_CUTOFF}" \
  --interface_cutoff "${INTERFACE_CUTOFF}" \
  --min_chain_identity "${MIN_CHAIN_IDENTITY}" \
  --min_annotation_coverage "${MIN_ANNOTATION_COVERAGE}" \
  --annotation_span_policy "${ANNOTATION_SPAN_POLICY}" \
  --min_cdr_full_bb_fraction "${MIN_CDR_FULL_BB_FRACTION}" \
  --min_cdr_antigen_contacts "${MIN_CDR_ANTIGEN_CONTACTS}" \
  --max_train_failure_fraction "${MAX_TRAIN_FAILURE_FRACTION}" \
  --failure_policy "${GRAPH_FAILURE_POLICY}" \
  --min_split_retention "${MIN_SPLIT_RETENTION}"

"${PYTHON_EXE}" "${SCRIPT_DIR}/build_pt_dataset_v3.py" \
  --input_jsonl "${GRAPH_DIR}/graph_metadata.jsonl" \
  --out_dir "${BASE_PT_DIR}"

"${PYTHON_EXE}" "${SCRIPT_DIR}/add_esm2_features_v3.py" \
  --input_dir "${BASE_PT_DIR}" \
  --output_dir "${ESM_PT_DIR}" \
  --cache_dir "${ESM_CACHE_DIR}" \
  --model_name "${ESM_MODEL}" \
  --device "${ESM_DEVICE}" \
  --max_tokens_per_batch "${ESM_MAX_TOKENS}" \
  --storage_dtype "${ESM_STORAGE_DTYPE}"

"${PYTHON_EXE}" "${SCRIPT_DIR}/add_epitope_features_v3.py" \
  --input_dir "${ESM_PT_DIR}" \
  --output_dir "${FINAL_PT_DIR}" \
  --cutoff "${EPITOPE_CUTOFF}" \
  --distance_clip "${EPITOPE_DISTANCE_CLIP}" \
  --epitope_source "${EPITOPE_SOURCE}"

"${PYTHON_EXE}" "${SCRIPT_DIR}/audit_graph_dataset_v3.py" \
  --dataset_root "${FINAL_PT_DIR}" \
  --graph_jsonl "${GRAPH_DIR}/graph_metadata.jsonl" \
  --require_esm2 \
  --require_epitope \
  --allowed_sources sabdab,sabdab2

printf '%s\n' "[DONE] Final dataset: ${FINAL_PT_DIR}"
printf '%s\n' "[DONE] Final audit: ${FINAL_PT_DIR}/final_pt_audit.json"
