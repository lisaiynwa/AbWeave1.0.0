#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/data/lis/xabgen_v2}
BUNDLE=${BUNDLE:-$ROOT/scripts/custom_pdb}
CASE_ROOT=${CASE_ROOT:?Set CASE_ROOT, e.g. /data/lis/xabgen_v2/custom_design/input/structure}
CONFIG_CSV=${CONFIG_CSV:-$ROOT/customs/input/sample_config.csv}

PYTHON_EXE=${PYTHON_EXE:-python}
ESM_DEVICE=${ESM_DEVICE:-cuda}
ESM_MODEL=${ESM_MODEL:-esm2_t33_650M_UR50D}
ESM_CACHE_DIR=${ESM_CACHE_DIR:-$ROOT/dataset/processed/feature_cache/esm2_masked_v3}

mkdir -p "$CASE_ROOT"

MANIFEST_DIR=$CASE_ROOT/00_manifest
NUMBERED_DIR=$CASE_ROOT/01_numbered
GRAPH_DIR=$CASE_ROOT/02_graph
BASE_PT_DIR=$CASE_ROOT/03_pt_base
ESM_PT_DIR=$CASE_ROOT/04_pt_esm2
FINAL_PT_DIR=$CASE_ROOT/05_pt_final

mkdir -p "$MANIFEST_DIR"

echo "[1/7] Build custom test-only manifest"
"$PYTHON_EXE" "$BUNDLE/prepare_custom_pdb_manifest_v1.py" \
  --input_csv "$CONFIG_CSV" \
  --out_csv "$MANIFEST_DIR/custom_pdb_manifest.csv"

echo "[2/7] ANARCI/IMGT numbering and six-CDR masks"
"$PYTHON_EXE" "$BUNDLE/build_sabdab2_numbering_and_regions_inference.py" \
  --input_csv "$MANIFEST_DIR/custom_pdb_manifest.csv" \
  --out_dir "$NUMBERED_DIR" \
  --scheme imgt \
  --split_col split \
  --sample_id_col sample_id \
  --heavy_seq_col heavy_seq \
  --light_seq_col light_seq \
  --inference_only \
  --overwrite

echo "[3/7] Residue graph metadata"
"$PYTHON_EXE" "$BUNDLE/build_graph_metadata_precomputed_v3_inference.py" \
  --input_csv "$NUMBERED_DIR/sabdab_numbered_regions_with_split.csv" \
  --out_dir "$GRAPH_DIR" \
  --split_col split \
  --sample_id_col sample_id \
  --spatial_cutoff 10.0 \
  --interface_cutoff 10.0 \
  --min_chain_identity 0.95 \
  --min_annotation_coverage 0.95 \
  --annotation_span_policy anarci \
  --min_cdr_full_bb_fraction 1.0 \
  --min_cdr_antigen_contacts 1 \
  --failure_policy strict \
  --inference_only \
  --overwrite

echo "[4/7] Serialize leakage-safe PT"
"$PYTHON_EXE" "$BUNDLE/build_pt_dataset_v3_inference.py" \
  --input_jsonl "$GRAPH_DIR/graph_metadata.jsonl" \
  --out_dir "$BASE_PT_DIR" \
  --inference_only \
  --overwrite

echo "[5/7] Add masked ESM-2 features"
"$PYTHON_EXE" "$BUNDLE/add_esm2_features_v3.py" \
  --input_dir "$BASE_PT_DIR" \
  --output_dir "$ESM_PT_DIR" \
  --cache_dir "$ESM_CACHE_DIR" \
  --model_name "$ESM_MODEL" \
  --device "$ESM_DEVICE" \
  --max_tokens_per_batch 4096 \
  --storage_dtype float16 \
  --overwrite

echo "[6/7] Add template-interface epitope conditioning"
"$PYTHON_EXE" "$BUNDLE/add_epitope_features_v3.py" \
  --input_dir "$ESM_PT_DIR" \
  --output_dir "$FINAL_PT_DIR" \
  --cutoff 5.0 \
  --distance_clip 20.0 \
  --epitope_source all_antibody \
  --overwrite

echo "[7/7] Final inference-ready PT audit"
"$PYTHON_EXE" "$BUNDLE/audit_graph_dataset_v3_inference.py" \
  --dataset_root "$FINAL_PT_DIR" \
  --graph_jsonl "$GRAPH_DIR/graph_metadata.jsonl" \
  --require_esm2 \
  --require_epitope \
  --allowed_sources custom \
  --inference_only

echo "[DONE] Inference dataset root: $FINAL_PT_DIR"
echo "[CHECK] Expected PT files:"
find "$FINAL_PT_DIR/test" -maxdepth 1 -type f -name "*.pt" -printf "%f\n"
