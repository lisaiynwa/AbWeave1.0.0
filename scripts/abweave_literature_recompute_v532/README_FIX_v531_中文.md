# v5.3.1 修复：逐靶标实际 PDB 链名识别

修复 v5.3 中 `prepare` 的硬编码假设（只识别 `model_ab=H:L`）；新版本严格从 `roles_review.csv` 读取 `model_ab` 的两条抗体链，并对它们分别调用 AbNumber/ANARCI 的 IMGT chain_type，**仅当恰好一条 H、一条 K/L 时成功**。无论 `model_ab` 是 `U:V`、`V:U`、`H:L` 或其他真实 PDB 链 ID，均可在具备有效编号的前提下处理。**不会将抗原链纳入自动猜测**。保留已有 v5.3 的计算代码和阈值警告。

注意：这不是已在真实 5060 数据上通过的保证。若 `roles_review.csv` 中的 `model_ab` 与实际 PDB 不符，或 AbNumber 不能识别某条链，将记录明确异常。全量校验仍要求 62,510/62,510 候选成功，不得删失错误。

```bash
conda activate abweave_imgt_v53
ROOT=/data1/lis/xabgen_v2
EVAL="$ROOT/outputs/abweave_nmi_ablation_v1"
WORK="$EVAL/_abc_A_B_main_BC_openmm_v48"
PKG="$ROOT/scripts/abweave_literature_recompute_v531"
cd "$ROOT/scripts"
unzip -o abweave_literature_recompute_v531.zip
python "$PKG/test_chain_roles.py"
python "$PKG/test_synthetic.py"
python "$PKG/literature_metrics_v53.py" probe \
  --manifest "$WORK/all7_v4_candidates.csv" \
  --roles "$WORK/roles/roles_review.csv" \
  --sample-id pdb_000010op_U_V \
  --variant full
```

若 probe 通过，正式执行：

```bash
SEQOUT="$EVAL/_literature_v531_inputs/real_vh_vl_cdr_893.csv"
mkdir -p "$(dirname "$SEQOUT")"
python -u "$PKG/literature_metrics_v53.py" prepare \
  --manifest "$WORK/all7_v4_candidates.csv" \
  --roles "$WORK/roles/roles_review.csv" \
  --strict "$WORK/frozen_targets_strict893.csv" \
  --pdb-col levelB_pdb \
  --output "$SEQOUT" \
  2>&1 | tee "$EVAL/_literature_v531_prepare.log"
```

输出完整性：

```bash
SEQOUT="$EVAL/_literature_v531_inputs/real_vh_vl_cdr_893.csv" python - <<'PY'
import os,pandas as pd
x=pd.read_csv(os.environ['SEQOUT'],low_memory=False)
assert len(x)==62510
assert x.sample_id.nunique()==893
assert x.variant.nunique()==7
assert x.groupby(['variant','sample_id']).size().eq(10).all()
assert x['source_chain_h'].ne(x['source_chain_l']).all()
assert x['vh_numbered_type'].eq('H').all()
assert x['vl_numbered_type'].isin(['K','L']).all()
print('[PASS] 62510, 893, 7, 10 candidates/group; IMGT H & K/L validation')
PY
```

若仍有错误，查看 `real_vh_vl_cdr_893.errors.csv` 第一批错误类型：

```bash
python - <<'PY'
import pandas as pd
p='/data1/lis/xabgen_v2/outputs/abweave_nmi_ablation_v1/_literature_v531_inputs/real_vh_vl_cdr_893.errors.csv'
x=pd.read_csv(p,dtype=str)
print(x.groupby('error').size().sort_values(ascending=False).head(20).to_string())
print(x[['sample_id','variant','design_id','error']].head(20).to_string(index=False))
PY
```

**警告**：不要在多靶标数据上指定全局 `--heavy-chain` 或 `--light-chain`。之前的 `KeyError: H` 是单条测试脚本的硬编码所致，而正式 v5.3 同时存在非 H/L 链标签不支持的问题。两个问题都需消除。
