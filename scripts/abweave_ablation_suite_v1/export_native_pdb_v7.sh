#!/usr/bin/env bash
set -euo pipefail
VARIANT="${1:?variant required}"
SEED="${2:?training seed required}"
ROOT="${ROOT:-/data/lis/xabgen_v2}"
SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ABLATION_OUTROOT="${ABLATION_OUTROOT:-$ROOT/outputs/abweave_nmi_ablation_v1}"
RUNROOT="$ABLATION_OUTROOT/$VARIANT/seed_${SEED}"
IN="$RUNROOT/benchmarkB_direct10"
CSV="$IN/sample_level_designs_with_structure.csv"
DATASET="$ROOT/dataset/processed/sabdab_graph_v4_train"
TARGETS="$ROOT/outputs/benchmark_B/manifests/common950/benchmarkB_targets_common950.csv"
OUT="$IN/native_raw_pdb_export_v7"
WORK="$OUT/shard_runs"
TMAP="$OUT/template_pdb_map_common950.csv"
V7="${V7:-}"
if [[ -z "$V7" ]]; then
  V7="$(find "$ROOT" -type f -name 'run_posthoc_refine_openmm_candidate_level_v7.py' -print -quit)"
fi
test -f "$V7" || { echo "STOP: v7 exporter not found; set V7=/exact/path"; exit 2; }
test -f "$CSV" || { echo "STOP: missing $CSV"; exit 2; }
mkdir -p "$OUT" "$WORK"

python - "$TARGETS" "$TMAP" <<'PY'
import sys
from pathlib import Path
import pandas as pd
d=pd.read_csv(sys.argv[1],dtype=str).fillna("")
assert len(d)==950 and d.sample_id.nunique()==950
req={"sample_id","reference_pdb","heavy_chain","light_chain","antigen_chains"}
assert req.issubset(d.columns), f"STOP: target columns missing {req-set(d.columns)}"
bad=[(s,p) for s,p in zip(d.sample_id,d.reference_pdb) if not Path(p).is_file()]
assert not bad, f"STOP: missing refs {bad[:5]}"
m=d[["sample_id","reference_pdb","heavy_chain","light_chain","antigen_chains"]].rename(columns={"reference_pdb":"pdb_path"})
m.to_csv(sys.argv[2],index=False)
print("[PASS] exact case-sensitive template map")
PY

python - "$CSV" "$WORK" <<'PY'
import sys
from pathlib import Path
import pandas as pd
d=pd.read_csv(sys.argv[1],dtype=str); assert len(d)==9500
rows=[]
for i,(pt,g) in enumerate(d.groupby("backbone_pred_pt",sort=False)):
    sd=Path(sys.argv[2])/f"shard_{i:05d}"; sd.mkdir(parents=True,exist_ok=True)
    csv=sd/"candidates.csv"; g.to_csv(csv,index=False)
    rows.append({"shard_id":f"{i:05d}","backbone_pred_pt":pt,"candidate_csv":str(csv),"n_rows":len(g)})
x=pd.DataFrame(rows); assert x.n_rows.sum()==9500
x.to_csv(Path(sys.argv[2])/"shards.csv",index=False)
print(f"[PASS] shard inputs={len(x)}, rows=9500")
PY

while IFS=$'\t' read -r IDX PT SCV NROWS; do
  SDIR="$WORK/shard_$IDX"; ODIR="$SDIR/out"; LOG="$SDIR/v7.log"; mkdir -p "$ODIR"
  if [[ -f "$ODIR/structure_pipeline_summary.csv" ]]; then
    if python - "$ODIR/structure_pipeline_summary.csv" "$NROWS" <<'PY'
import sys
from pathlib import Path
import pandas as pd
d=pd.read_csv(sys.argv[1]); n=int(sys.argv[2])
ok=(len(d)==n and d.openmm_status.eq("raw_pdb_written").all()
    and (pd.to_numeric(d.n_replaced_backbone_atoms)>0).all()
    and (pd.to_numeric(d.n_design_residues_missing_in_pdb)==0).all()
    and (pd.to_numeric(d.n_unknown_aa)==0).all()
    and (pd.to_numeric(d.ca_mapping_unmatched)==0).all()
    and (pd.to_numeric(d.ca_mapping_max_dist)<=2.0).all()
    and all(Path(x).is_file() for x in d.raw_pdb.astype(str)))
raise SystemExit(0 if ok else 1)
PY
    then echo "[SKIP COMPLETE] shard $IDX"; continue; fi
    echo "STOP: stale/incomplete shard $IDX; inspect/remove intentionally"; exit 2
  fi

  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python "$V7" --dataset_root "$DATASET" --sample_csv "$SCV" --backbone_pred_pt "$PT" \
    --template_pdb_map_csv "$TMAP" --split test --output_dir "$ODIR" \
    --openmm_platform CPU --n_workers "${V7_WORKERS:-4}" --cpu_threads_per_worker 1 \
    --unknown_aa_policy fail --force_ca_coordinate_mapping --ca_mapping_max_dist 2.0 \
    --dry_run > "$LOG" 2>&1
done < <(python - "$WORK/shards.csv" <<'PY'
import sys,pandas as pd
d=pd.read_csv(sys.argv[1],dtype=str)
for _,r in d.iterrows(): print("\t".join([r.shard_id,r.backbone_pred_pt,r.candidate_csv,r.n_rows]))
PY
)

python - "$WORK" "$OUT/structure_pipeline_summary.csv" <<'PY'
import sys
from pathlib import Path
import pandas as pd
fs=sorted(Path(sys.argv[1]).glob("shard_*/out/structure_pipeline_summary.csv")); assert fs
d=pd.concat([pd.read_csv(x,dtype=str) for x in fs],ignore_index=True)
d=d.sort_values(["sample_id","design_id"],kind="stable").reset_index(drop=True)
c=d.groupby("sample_id").size()
assert len(d)==9500 and d.sample_id.nunique()==950 and (c==10).all() and d.design_id.nunique()==9500
assert d.openmm_status.eq("raw_pdb_written").all()
for col in ["n_replaced_backbone_atoms","n_design_residues_missing_in_pdb","n_unknown_aa","ca_mapping_unmatched","ca_mapping_max_dist"]:
    d[col]=pd.to_numeric(d[col],errors="raise")
assert (d.n_replaced_backbone_atoms>0).all()
assert (d.n_design_residues_missing_in_pdb==0).all()
assert (d.n_unknown_aa==0).all()
assert (d.ca_mapping_unmatched==0).all()
assert (d.ca_mapping_max_dist<=2.0).all()
assert all(Path(x).is_file() for x in d.raw_pdb.astype(str))
d.to_csv(sys.argv[2],index=False)
print("[PASS] native PDB = 950 x 10 = 9500")
print("[PASS] no PDBFixer / no OpenMM minimization")
PY
