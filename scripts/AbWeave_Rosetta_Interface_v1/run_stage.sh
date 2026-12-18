#!/usr/bin/env bash
set -euo pipefail
export ROOT=${ROOT:-/data/lis/xabgen_v2}
export BREV=${BREV:-$ROOT/outputs/bioinformatics_revision/benchmarkB_three_models}
export BPKG_NEW=${BPKG_NEW:-$ROOT/scripts/BenchmarkB_ThreeModels_common950_v1}
export ROUT=${ROUT:-$BREV/rosetta_interface_v1}
export MANIFEST=${MANIFEST:-$BREV/manifests/benchmarkB_native_structures_3models.csv}
export OUT2=${OUT2:-$BREV/structural_evaluation_v2}
export OUT3=${OUT3:-$BREV/structural_evaluation_v3}
export E5OUT=${E5OUT:-$ROOT/outputs/reencoding_ablation/E5_strict893_v21_independent}
export PTMAP=${PTMAP:-$ROOT/outputs/benchmark_B/manifests/common950/abweave_common950_pt_mapping.csv}
export PYTHONPATH="$BPKG_NEW${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export WORKERS=${WORKERS:-4}
P=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$ROUT/logs"
case "${1:-}" in
 test) python -B "$P/test_synthetic.py" ;;
 audit-source) bash "$P/source_audit.sh" ;;
 prepare-b) python -B -u "$P/workflow.py" prepare-b --manifest "$MANIFEST" --v2 "$OUT2/native" --v3 "$OUT3/native" --out "$ROUT" ;;
 diagnose-dymean) python -B -u "$P/workflow.py" diagnose-dymean --out "$ROUT" ;;
 verify-dymean) : "${DY_EVIDENCE:?set DY_EVIDENCE}" "${DY_EXPORTER_SOURCE:?set DY_EXPORTER_SOURCE}"; python -B -u "$P/workflow.py" verify-dymean --out "$ROUT" --evidence "$DY_EVIDENCE" --exporter-source "$DY_EXPORTER_SOURCE" ;;
 prepare-e5) python -B -u "$P/workflow.py" prepare-e5 --e5 "$E5OUT" --ptmap "$PTMAP" --out "$ROUT" ;;
 B-smoke|B-full|E5-smoke|E5-full)
   : "${ROSETTA_BIN:?set actual RosettaScripts executable path}"
   track=${1%-*}; stage=${1#*-}
   python -B -u "$P/workflow.py" score --out "$ROUT" --track "$track" --stage "$stage" --rosetta "$ROSETTA_BIN" --database "${ROSETTA_DB:-}" --workers "$WORKERS" --timeout "${ROSETTA_TIMEOUT:-1800}" ;;
 *) echo 'Usage: run_stage.sh test|audit-source|prepare-b|diagnose-dymean|verify-dymean|prepare-e5|B-smoke|B-full|E5-smoke|E5-full' >&2; exit 2 ;;
esac
