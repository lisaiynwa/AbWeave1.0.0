# AbWeave v5.0：复用 Benchmark A 原有 developability / Thera-DEV4 / SKEMPI 结果，统一严格 Benchmark B 893

## 科学定义、数据来源

- 历史分析 **Ablation effects on developability and SKEMPI proxies** 已经在 5090 上执行，日志显示七组，每组 **950 targets × 10 original candidate occurrences = 9,500**，总计 66,500。源文件位于：
  `/data/lis/xabgen_v2/outputs/abweave_nmi_ablation_v1/_original_scoring_eval/<variant>_seed42/03_original_skempi_predictions.csv`。
- 不使用 `aggregate_seed42/original_metrics_summary.csv` 这张只有 7 行的表做 893 的分析；**必须在候选级重筛选、配对、重新计算均值和联合通过率**。
- 严格 Benchmark B：893 targets × 7 variants × 10 candidates = **62,510**，从旧 950 集每组删掉 57 targets、共 3,990 条候选。历史更早的 Benchmark A common969 是另一个群体，不应混淆。
- 冻结 893 主结构评价，需用 v4.9.1 **全原子 Native CIF** 修复后的 `merged_v491/strict893_nativefull_manifest_v49.csv`，不要使用 v4.8 旧主链参考分数。
- SKEMPI `skempi_pred_ddg_kcal_mol` 是已有模型输出的序列／突变结合代理 **不是实验 Kd、不是绝对结合自由能**。
- FvNetCharge 是描述性特征，并非越大或越小必然更可开发；HISum 等更是经验代理。
- 用户以前的 Benchmark A 图只展示均值和没有 CI 的几个代理，**未提供可核实的临床 pass 阈值**。本包提供 `thresholds_illustrative_sensitivity.json` 三组示例阈值做**探索性敏感性分析**，不允许直接当作临床经过验证的“成药通过率”。正式稿应从原始 Benchmark A 方法或独立参考集校准并冻结阈值，保留 provenance。
- 真正的生物药开发性需要实验溶解度、表达、聚集、黏度、非特异性和免疫原性评价。这里仅是 *computational developability risk proxies*。

## 内容

- `abweave_dev_joint_v50.py`：`inspect` + `run`，默认不修改源 CSV。
- `thresholds_illustrative_sensitivity.json`：moderate / lenient / strict 示例，明确标识 *exploratory / not clinically calibrated*。
- `test_synthetic.py`：完整 893 × 7 × 10 合成测试；打乱行顺序、精确候选匹配、失败则停止，不使用真实 AbWeave 数据。

安装：`conda activate xabgen`，需要 `pandas`, `numpy`, `matplotlib`（无 CUDA、OpenMM、Boltz、Rosetta 依赖）。

## 推荐：在 5090 上运行（原开发性及 SKEMPI 评分文件都在 5090）

### 1. 从 5060 导出新版结构评分的必要列

在 **5060** 上执行：

```bash
ROOT=/data1/lis/xabgen_v2
EVAL="$ROOT/outputs/abweave_nmi_ablation_v1"
SRC="$EVAL/_native_fullatom_reference_v49/merged_v491/strict893_nativefull_manifest_v49.csv"
WORK="$EVAL/_abc_A_B_main_BC_openmm_v48"
EX="$EVAL/_dev_joint_inputs_v50"
mkdir -p "$EX"
cp "$WORK/frozen_targets_strict893.csv" "$EX/strict893.csv"
python - "$SRC" "$EX/strict893_v491_struct.csv" <<'PY'
import sys,pandas as pd
src,dst=sys.argv[1:]
d=pd.read_csv(src,low_memory=False)
keep=[c for c in ['variant','sample_id','target_id','design_id','candidate_id','candidate_seq','design_seq',
 'B_nativefull_fnat','B_nativefull_contact_f1','B_nativefull_contact_precision','B_nativefull_native_epitope_f1',
 'B_fnat','B_contact_f1','B_contact_precision','B_native_epitope_f1'] if c in d.columns]
print('EXPORTED',len(d),'columns',keep)
assert 'variant' in keep and ('sample_id' in keep or 'target_id' in keep)
assert any(k in keep for k in ['design_id','candidate_id','candidate_seq','design_seq'])
assert any(k in keep for k in ['B_nativefull_contact_f1','B_contact_f1'])
d[keep].to_csv(dst,index=False)
PY
( cd "$EX" && sha256sum *.csv > SHA256SUMS.txt )
tar -czf "$EVAL/dev_joint_inputs_v50.tar.gz" -C "$EVAL" _dev_joint_inputs_v50
```

将 `dev_joint_inputs_v50.tar.gz` 和本 ZIP 上传至 **5090**，可用 `scp` 或你之前验证过的 `rsync` 路径；不要直接假设两台服务器共享 `/data` 磁盘。

### 2. 5090 解压与测试

```bash
conda activate xabgen
ROOT=/data/lis/xabgen_v2
EVAL="$ROOT/outputs/abweave_nmi_ablation_v1"
PKG="$ROOT/scripts/abweave_dev_joint_v50"
mkdir -p "$EVAL/_dev_joint_inputs_v50"
cd "$ROOT/scripts"
unzip -o abweave_dev_joint_v50.zip
# tar 文件也已上传到 5090 的 $EVAL
mkdir -p "$EVAL/_dev_joint_inputs_v50"
tar -xzf "$EVAL/dev_joint_inputs_v50.tar.gz" -C "$EVAL"
( cd "$EVAL/_dev_joint_inputs_v50" && sha256sum -c SHA256SUMS.txt )
python "$PKG/test_synthetic.py"
```

### 3. 确认原始七组候选文件路径与列

```bash
LEGACY="$EVAL/_original_scoring_eval"
STRICT="$EVAL/_dev_joint_inputs_v50/strict893.csv"
STRUCT="$EVAL/_dev_joint_inputs_v50/strict893_v491_struct.csv"

for v in full node_only node_pair recycle1 no_interface no_oas no_pairdist; do
  p="$LEGACY/${v}_seed42/03_original_skempi_predictions.csv"
  test -s "$p" || { echo "[STOP] MISSING $p"; exit 1; }
done

python "$PKG/abweave_dev_joint_v50.py" inspect \
  --legacy-root "$LEGACY" \
  --strict "$STRICT" \
  --structure-manifest "$STRUCT"
```

**强制身份核对**：`run` 会尝试通过 `(variant, sample_id, design_id)` 或 `(variant, sample_id, candidate_id)` 等实际键将 950 历史源与 893 结构评价逐条一一对应，并校验有序集合、唯一性和每靶标恰好 10 条候选。能在两源中读取相同的 `candidate_seq` 时，还会比较序列是否完全一致。缺键不允许按 CSV 行位置合并。

如果两个版本的 `design_id` / `candidate_id` 不一样，先 `inspect` 列和数值，不要贸然改名；可以在确认实际意义之后传入 `--struct-key` 和 `--legacy-key`。只有两份数据都带完整候选序列、且所有重复序列对应的历史代理评分相同时，才可显式使用 `--join-by-sequence` 作为备选。

### 4. 严格 893 全量七组统计

```bash
OUT="$EVAL/_dev_joint_strict893_v50"
python "$PKG/abweave_dev_joint_v50.py" run \
  --legacy-root "$LEGACY" \
  --strict "$STRICT" \
  --structure-manifest "$STRUCT" \
  --thresholds "$PKG/thresholds_illustrative_sensitivity.json" \
  --outdir "$OUT" \
  --bootstrap 2000 \
  --permutations 5000 \
  --seed 42
```

**注意**：默认阈值的联合通过率仅用于探索。若用于论文结论，需要先用独立参考/已核验的原方法阈值更新 JSON，然后重新计算，并记录阈值出处。脚本也同时报告不依赖阈值的 Pareto 70 候选前沿。

### 5. 数据量及论文输出

- `Table_candidate_893_7x10.csv`：62,510 行，原 Benchmark A developability + SKEMPI 代理与新版 Level B 结合界面分数逐候选合并；包含所有场景的 `dev`、`interface`、`joint`、`joint_plus_skempi` 布尔通过标志，以及 70 候选内 Pareto 非支配标志。
- `Table_target_variant_893x7.csv`：6,251 行，每靶标×每模型的 10 条候选均值、通过比例、Pass@10、Pareto 比例。
- `Table_absolute_PDBcluster_CI.csv`：每模型×指标的靶标平均及按 PDB 聚类 bootstrap 95% CI。
- `Table_paired_effects_PDBcluster_BH.csv`：Full vs 六组对比及 Node+Pair vs Node-only 部分重点指标；PDB 聚类 bootstrap、符号翻转 p 和探索性 BH q。
- `Table_joint_rates_and_PassAt10.csv`：适合论文统一筛选对照主表。
- `Fig_developability_joint.png/.pdf`：连续 developability 和联合通过率（后者标注 *exploratory*）。
- `audit_manifest.json`：源文件 SHA、字段选择、精确连接键、是否完成候选序列交叉核对、threshold SHA 和 950→893 排除计数。

**Statistical unit**：893 个 target；聚类 bootstrap/sign-flip 按原 PDB 处理重复靶标，不将 62,510 候选错误视为 62,510 个独立实验样本。

## 关键论文措辞

**推荐**："Ablation effects on computational developability and SKEMPI-based binding proxies, evaluated on the same frozen 893-target cohort as the native full-atom interface analysis." 

**不要写**："validated therapeutic antibodies with experimentally superior binding affinity"；不能把 `skempi_pred_ddg_kcal_mol` 当作实际绝对结合自由能。

**注意**：`No-OAS` 消融会去掉 OAS 相关训练分支，原 Benchmark A 的 developability 评分由独立旧脚本计算；这恰好适合作为外部统一评估，但需检查评分模型的参考数据与训练数据重叠，不应直接视为独立实验验证。
