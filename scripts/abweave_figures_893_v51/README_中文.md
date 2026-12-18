# AbWeave 论文图统一绘制 v5.1（严格 893，七组）

本包只读取已完成的 **v5.0 七组 developability + SKEMPI 代理统计** 与 **v4.9.1 全原子 Native 结构统计**，不重新训练、推理或计算 SKEMPI。基准序列与结构在同一冻结 893 靶标上进行比较；每组原先 950 靶标/9500 生成候选，v5.0 已经筛选为 893×10/组，七组总计 **62510 候选**。v5.1 绘图使用每靶标×每模型 10 个候选的均值（6251 行），不拿旧版 950 平均值直接作图。

## 1. 输入（务必同一 strict893）

5090：
- `/data/lis/xabgen_v2/outputs/abweave_nmi_ablation_v1/_dev_joint_strict893_v50/Table_target_variant_893x7.csv`
- `/data/lis/xabgen_v2/outputs/abweave_nmi_ablation_v1/_dev_joint_strict893_v50/audit_manifest.json`
- `/data/lis/xabgen_v2/outputs/abweave_nmi_ablation_v1/_dev_joint_inputs_v50/strict893.csv`

5060：
- `/data1/lis/xabgen_v2/outputs/abweave_nmi_ablation_v1/_native_fullatom_reference_v49/report893_nativefull_v491/Table_A_B_C_target_variant_means.csv`
- 同目录下 `Table_BC_absolute_and_openmm_effect.csv`

在 **5060** 导出这两份结果（仅数 MB）：

```bash
EVAL=/data1/lis/xabgen_v2/outputs/abweave_nmi_ablation_v1
SRC="$EVAL/_native_fullatom_reference_v49/report893_nativefull_v491"
mkdir -p "$EVAL/_paper_figures_transfer_v51"
cp "$SRC/Table_A_B_C_target_variant_means.csv" "$EVAL/_paper_figures_transfer_v51/"
cp "$SRC/Table_BC_absolute_and_openmm_effect.csv" "$EVAL/_paper_figures_transfer_v51/"
( cd "$EVAL/_paper_figures_transfer_v51" && sha256sum *.csv > SHA256SUMS.txt )
tar -czf "$EVAL/abweave_figures_input_v51.tar.gz" -C "$EVAL" _paper_figures_transfer_v51
```

传输压缩包到 5090 的 `$EVAL` 后：

```bash
EVAL=/data/lis/xabgen_v2/outputs/abweave_nmi_ablation_v1
tar -xzf "$EVAL/abweave_figures_input_v51.tar.gz" -C "$EVAL"
( cd "$EVAL/_paper_figures_transfer_v51" && sha256sum -c SHA256SUMS.txt )
```

## 2. 安装并运行

把本 ZIP 放至 `/data/lis/xabgen_v2/scripts/`，在 5090 执行：

```bash
conda activate xabgen
ROOT=/data/lis/xabgen_v2
EVAL="$ROOT/outputs/abweave_nmi_ablation_v1"
PKG="$ROOT/scripts/abweave_figures_893_v51"
cd "$ROOT/scripts"
unzip -o abweave_figures_893_v51.zip
python "$PKG/test_synthetic.py"   # 此测试使用合成数据，不是实验结果

DEV="$EVAL/_dev_joint_strict893_v50"
SRC="$EVAL/_paper_figures_transfer_v51"
STRICT="$EVAL/_dev_joint_inputs_v50/strict893.csv"
OUT="$EVAL/_paper_figures_strict893_v51"
python "$PKG/plot_unified_893_v51.py" \
  --strict "$STRICT" \
  --dev-table "$DEV/Table_target_variant_893x7.csv" \
  --structure-table "$SRC/Table_A_B_C_target_variant_means.csv" \
  --bc-report "$SRC/Table_BC_absolute_and_openmm_effect.csv" \
  --v50-audit "$DEV/audit_manifest.json" \
  --scenario moderate \
  --bootstrap 3000 \
  --seed 42 \
  --outdir "$OUT"
```

## 3. 图表

- `Fig1_sequence_developability_strict893.pdf/png/svg`：9 panels；AAR（Level A）、developability penalty、Thera-DEV4、SKEMPI ΔΔG proxy、FvNetCharge、FvCSP、HISum、liability count、*moderate*（探索性）联合通过率。
- `Fig2_structure_interface_strict893.pdf/png/svg`：9 panels；Level A CDR Cα RMSD、Level B Fnat / Contact F1 / Native epitope F1 / Precision / BSA / clash，以及 OpenMM C−B 的 Fnat 和 clash 变化。
- `FigS1_sequence_proxy_atlas.pdf/png/svg`：可开发性、化学风险和电荷特征完整 atlas（逐指标在7模型均值上做 z-score，**只用于可视化差异，颜色不是开发性好坏**）。
- `FigS2_threshold_sensitivity.pdf/png/svg`：lenient / moderate / strict 三组联合阈值敏感性分析；**都是探索性阈值，不是临床可开发率**。
- `FigS3_openmm_additional.pdf/png/svg`：其它 B→C 配对效应。
- `Table_893_unified_target_variant.csv`：6251 行严格同靶标汇总。
- `Table_893_absolute_PDBcluster_CI.csv`：逐靶标均值、按 PDB cluster 重采样95% CI。
- `Table_893_full_paired_delta_PDBcluster_CI.csv`：Full−其它六组的配对差异与 PDB cluster 95% CI（**不是显著性p值**）。
- `Table_893_metric_dictionary.csv`：指标类别、数据来源和文献计算公式未获验证标记。
- `figure_audit.json`：输入文件哈希及数据核对。

严格要求：
- 893 targets、7 variants、6251 target×variant、493 PDB clusters。
- v5.0 `contact_f1` / `fnat` / `native_epitope_f1` / `contact_precision` 的每靶标均值必须和 v4.9.1 `B_` 对应均值差 <2e-6。
- B/C 回归的每模型均值必须和 v4.9.1 的严格 893 靶标表一致（误差 <3e-6）。
- 不补 NaN，不把 missing 当 0，不自动把 950 平均值当 893 平均值。
- v5.0 的 `candidate_seq_crosschecked=False` 意味着虽然 ID join 已成功，但两源候选序列尚未双边交叉核验；如能取得两份完整候选序列，请额外验证以提升稿件可复现性。
- 图中的“Dev Joint Pass”沿用 v5.0 阈值文件定义，未验证临床转化；**用于探索性敏感性分析，不可称为临床成药成功率**。

## 4. 原始方法是否与 AB-Gen / DualGPT-AB 相同？

**不能只因为指标名称相同就说计算方法完全一致。** 目前已经确认 AbWeave 旧评分来自本地 `score_designs_with_developability.py` 和 `apply_thera_dev4_rerank.py`，需要查看其 pH、pKa、电荷表达式、CDR 区域、疏水指数表、是否采用 Herceptin 框架。

在 5090 执行：

```bash
python "$PKG/audit_property_methods.py" \
  --original-source /data/lis/XAbGen-D/code/developability/score_designs_with_developability.py \
  --thera-source /data/lis/XAbGen-D/code/developability/apply_thera_dev4_rerank.py \
  --legacy-candidate "$EVAL/_original_scoring_eval/full_seed42/03_original_skempi_predictions.csv" \
  --out "$OUT/methods_source_audit.txt"
```

这个脚本列出方法相关源码、数值统计，并验证 `FvNetCharge ≈ VH+VL`、`FvCSP ≈ VH×VL` 两个数学关系（若相应原始列存在）。这些仍然**不能证明使用了相同的 pH5.5 pKa 集、CDR 定义和 HISum 公式**。

### 文献中原有定义的核对表

| 文献指标 | AB-Gen / DualGPT-AB 等方法中的含义 | AbWeave 现有代理 | 当前可否直接认为同方法 |
|---|---|---|---|
| HER2 specificity | 针对 Herceptin CDRH3 的 HER2 特异性预测器 | Native Contact F1 是天然界面重建，不是 HER2 特异性 | **不可以** |
| FvNetCharge | pH5.5 Henderson–Hasselbalch，VH+VL | 同名；需核对原脚本 pH/pKa | **未确认** |
| FvCSP | 同pH VH×VL 电荷，反映链间电荷对称 | 同名；需核对是否确实产品 | **未确认** |
| HISum | CDRL1 + CDRL3 + CDRH3 的 hydrophobicity index sum | 同名；AbWeave 950均值约36，文献理想 0–4 | **明显不能直接套文献数值阈值** |
| MHC II minPR | NetMHCIIpan、34 HLA-II、15mers，数值越大通常表示预测结合倾向较低 | 旧候选文件缺此指标 | **未计算** |
| `thera_dev4_penalty` | 非 AB-Gen 五项原始指标 | 自定义/历史 Thera-DEV4 代理 | **不是同指标** |
| SKEMPI ΔΔG | 非 AB-Gen 五项原始指标 | 本地学习模型代理值 | **不能代表实验结合能** |

文献：
- AB-Gen (2023), *Genomics, Proteomics & Bioinformatics*, https://pmc.ncbi.nlm.nih.gov/articles/PMC10928431/
- DualGPT-AB (2026), *Nature Computational Science*, https://www.nature.com/articles/s43588-026-00976-0
- TAP (2019), *PNAS*, https://pmc.ncbi.nlm.nih.gov/articles/PMC6410772/

## 5. 可用于主图的保守标签

- “Ablation effects on antibody sequence recovery and computational developability proxies (strict 893-target cohort)”
- “Ablation effects on original and full-atom interface structures, before and after relaxation (strict 893-target cohort)”

不推荐写 `MHC-II`, `HER2 specificity`, `experimental affinity` 或 `drug efficacy`，因为当前 CSV 没有这些值。
