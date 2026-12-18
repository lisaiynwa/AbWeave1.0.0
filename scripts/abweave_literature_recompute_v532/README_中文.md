# AbWeave 文献口径重评分 v5.3（严格 Benchmark B 893）

## 一、科学范围（先读）

此前 AbWeave 的 `FvNetCharge`（pH 7.4）、`FvCSP`（charge-similarity）、`HISum`（所有 6 个 CDR 的 Kyte–Doolittle 正值和）与 AB-Gen / DualGPT-AB 的同名指标不同，绝对不能在旧 CSV 上硬套文献阈值。

本代码重新从 **真实抗体 VH/VL 可变区序列、明确 IMGT 编号的 CDRH3、CDRL1、CDRL3** 计算：

| 输出字段 | 计算定义 | 文献门槛 | 注释 |
|---|---|---|---|
| `lit_FvNetCharge` | `net_charge_historical(VH,pH=5.5) + net_charge_historical(VL,pH=5.5)` | `<6.20` | 参考 2019 DMS_opt 历史 R 代码中 pKa 表和 Henderson–Hasselbalch 求和惯例 |
| `lit_FvCSP` | `net_charge_historical(VH)*net_charge_historical(VL)` | `>6.61` | 不再使用 AbWeave 旧 `fv_csp_similarity` |
| `lit_HISum` | `HIndex_Eisenberg(CDRH3)+HIndex_Eisenberg(CDRL1)+HIndex_Eisenberg(CDRL3)` | `[0,4]` | 不再使用 6-CDR KD 正值和 |
| `MHCII_minPR` | 可选，**只能导入外部真实 NetMHCIIpan 结果** | `>2.51` | 未导入时不输出四指标联合通过率 |

HIndex = `- Σ_{A,C,F,I,L,P,V,W,Y} n(a) E(a) / Σ_{other AA} n(a) E(a)`，E 来自公开 `DMS_opt/data/Eisenberg.csv` 第一列。无分母时拒绝打分，不隐式填 0。

**重要限制**：本包复现了 *Sharma et al. 2014 → AB-Gen 2023 所采用的一类历史参考算法* 和公开 pKa/Eisenberg 表；不宣称已经与 2026 DualGPT-AB 的全部上游数据处理、抗体框架、边界定义、NetMHCIIpan 模型和参考控制实现了逐分一致。AB-Gen 原分析以 Herceptin 固定框架做 CDRH3 grafting，本项目使用 893 个不同抗体的各自 VH/VL，属于**相同数学指标、不同抗体总体的可开发性代理比较**。**不要把 6.61 当作在所有抗体框架上都验证过的临床阈值。**

更重要的是，在公开 DMS_opt 的 Herceptin VH/VL 与我们据此编写的 Python 参考实现中，`lit_FvCSP` ≈ 4.44，而 AB-Gen 给出 Herceptin 参考的阈值 6.61。这是一个**尚需校准的参考差异**：可能涉及参考序列、CDR 边界、pKa 版本或评分实现。不能声称当前计算与论文全部结果严格数值复现。`reference-check` 会明确输出这一差异，供 Methods 核对。论文默认将结果称为 `historical AB-Gen/Sharma-style computational proxies`，并报告阈值敏感性。

参考：
- Sharma et al., *In silico selection of therapeutic antibodies for development: Viscosity, clearance, and chemical stability* (PNAS, 2014), https://pmc.ncbi.nlm.nih.gov/articles/PMC4284567/ 。
- Xu et al., *AB-Gen: Antibody Library Design with Generative Pre-trained Transformer and Deep Reinforcement Learning* (GPB, 2023), https://pmc.ncbi.nlm.nih.gov/articles/PMC10928431/ 。
- 公共方法实现 `DMS_opt/helpers.R`: https://github.com/dahjan/DMS_opt/blob/master/helpers.R ；原参数 `data/pKas.csv`, `data/Eisenberg.csv`，包内已固定两个参数表并存 SHA256。
- DualGPT-AB (Nat Comput Sci, 2026): https://www.nature.com/articles/s43588-026-00976-0 ；代码条件阈值 https://github.com/23AIBox/DualGPT-AB/blob/main/utils/dataset_PriorGPT.py 。

## 二、文件说明

- `literature_metrics_v53.py` ：`inspect` / `prepare` / `score` / `reference-check` / `export-mhc`。
- `ref/`：公开历史参数原始数值；与此前 AbWeave pH 7.4、KD 标度严格区分。
- `test_synthetic.py`：合成 893×7×10 完整测试，不是用户真实性能数据。

## 三、5060 上准备真实、经抗体编号的 VH/VL/CDR 序列

5090 原始 developability/ SKEMPI 在 `.../_original_scoring_eval`；**B 结构 PDB 位于 5060**。因此建议在 5060 从 Level B 的实际全原子 PDB 提取抗体两条链，调用 `AbNumber + ANARCI` 赋予 IMGT 区域。**不允许直接把 candidate_seq 当成完整 VH、也不允许手工用 H3 motif 猜 CDR。**

安装实际依赖（建议独立轻量环境，以免改动现有 OpenMM/CUDA 环境）：

```bash
# 在 5060 上。如已有可用的 AbNumber+ANARCI，可复用已有环境。
python -m pip install pandas numpy matplotlib abnumber
python - <<'PY'
from abnumber import Chain
print('AbNumber import OK')
PY
```

若 AbNumber/ANARCI 在本机无法正确安装，**请停止 `prepare`**，改为从已有 IMGT 可信编号结果导出 `vh_seq,vl_seq,cdr_h3,cdr_l1,cdr_l3` 五列。不能使用简单序列索引代替 IMGT。

```bash
conda activate xabgen
ROOT=/data1/lis/xabgen_v2
EVAL="$ROOT/outputs/abweave_nmi_ablation_v1"
WORK="$EVAL/_abc_A_B_main_BC_openmm_v48"
PKG="$ROOT/scripts/abweave_literature_recompute_v53"

# 上传本 ZIP 到 $ROOT/scripts 后解压
cd "$ROOT/scripts"
unzip -o abweave_literature_recompute_v53.zip
python "$PKG/test_synthetic.py"

# 先检查 PDB 路径、字段和 chains；不做任何耗时解析
python "$PKG/literature_metrics_v53.py" inspect \
  --manifest "$WORK/all7_v4_candidates.csv" \
  --roles "$WORK/roles/roles_review.csv" \
  --strict "$WORK/frozen_targets_strict893.csv"

# 再核对角色 model_ab 中有真实的 H/L 链映射，正式提取
SEQOUT="$EVAL/_literature_v53_inputs/real_vh_vl_cdr_893.csv"
mkdir -p "$(dirname "$SEQOUT")"
python -u "$PKG/literature_metrics_v53.py" prepare \
  --manifest "$WORK/all7_v4_candidates.csv" \
  --roles "$WORK/roles/roles_review.csv" \
  --strict "$WORK/frozen_targets_strict893.csv" \
  --pdb-col levelB_pdb \
  --output "$SEQOUT" \
  | tee "$EVAL/_literature_v53_prepare.log"

python - "$SEQOUT" <<'PY'
import sys,pandas as pd
x=pd.read_csv(sys.argv[1]);print(len(x),x.sample_id.nunique(),x.variant.value_counts().to_dict())
assert len(x)==62510 and x.sample_id.nunique()==893
assert x.groupby(['variant','sample_id']).size().eq(10).all()
PY
```

若 `prepare` 遇到 chain ID 不是 `H` 和 `L`，会停止并写 `*.errors.csv`；这是为了避免将 H/L 搞反。若实际存在多种抗体链命名，先用有凭据的、逐靶标重命名／映射表解决，不要把全局 `--heavy-chain` 用到链 ID 不一致的队列。

`prepare` 输出是一个不含原子坐标的纯 CSV，便于同步到 5090。用你已验证的 rsync/scp 传输，**两台机器的 `/data`、`/data1` 并不共享**。保留 SHA256：

```bash
sha256sum "$SEQOUT" > "$SEQOUT.sha256"
```

## 四、5090 上与已冻结 v5.0 候选级表精确合并并计算文献式指标

```bash
conda activate xabgen
ROOT=/data/lis/xabgen_v2
EVAL="$ROOT/outputs/abweave_nmi_ablation_v1"
PKG="$ROOT/scripts/abweave_literature_recompute_v53"

# 确保 $PKG 已从 ZIP 解压，5060 的 SEQOUT 已传到 5090 路径
SEQIN="$EVAL/_literature_v53_inputs/real_vh_vl_cdr_893.csv"
CAND="$EVAL/_dev_joint_strict893_v50/Table_candidate_893_7x10.csv"
STRICT="$EVAL/_dev_joint_inputs_v50/strict893.csv"
OUT="$EVAL/_literature_properties_893_v53"

python "$PKG/literature_metrics_v53.py" reference-check \
  --out "$OUT.reference_control.json"

python "$PKG/literature_metrics_v53.py" score \
  --sequences "$SEQIN" \
  --candidates "$CAND" \
  --strict "$STRICT" \
  --outdir "$OUT" \
  --bootstrap 2000 --seed 42
```

`--candidates` 为此前 v5.0 完整的候选级 CSV，严禁传只有 6,251 行的 target-variant 均值表。程序以 `(variant, sample_id, design_id)` 精确一对一合并，强制检查 893 × 7 × 10、493 个 PDB 聚类、所有数值有限、每个 CDR 恰好在自身 VH/VL 序列出现一次。新分数以 `lit_*` 列保存，**保留旧评分供差异审计**。

输出：

- `Table_candidates_literature_893.csv`：62,510 候选旧分数 + 新 `lit_*` 与通过标志。
- `Table_old_vs_literature_metrics.csv`：旧/new FvNetCharge、FvCSP、HISum 按模型真实均值、逐候选相同率。
- `Table_target_variant_passrates.csv`：6,251 目标×模型，通过比例及 Pass@10。
- `Table_literature_passrates_PDB_CI.csv`：按 PDB 聚类的 95% CI。
- `Table_literature_full_vs_ablations_CI.csv`：Full vs 六模型的配对效果与 CI。
- `Fig_literature_property_passrates_893.pdf/.png`：3 个有真实数据的单项通过率 + **Joint 3-property pass rate** 柱状图（不是 4/5）。
- `audit.json`：指标定义、输入哈希、限制说明。

## 五、MHC II minPR：使用真实 NetMHCIIpan 预测，而不是由现有 CSV 推断

原论文使用 H3 周围 ±10 aa、15-mer、34 HLA-II 等位基因的 minPR。不同模型版本的 BA/EL 百分比排名不应混用；需要固定真实 HLA 列表、NetMHCIIpan 版本、输出字段（原文强调 binding affinity，优先审计 BA `%Rank`）、聚合 min/max 定义，并保存预测来源。

首先可以从已准备的真实 VH/CDRH3 序列生成 15mer FASTA 和候选→肽窗口对应表（**不会产生任何预测数值**）：

```bash
python "$PKG/literature_metrics_v53.py" export-mhc \
  --sequences "$SEQIN" --strict "$STRICT" \
  --outdir "$EVAL/_literature_mhc_windows_v53"
```

`MHCII_unique_15mers.fasta` 交给实际 NetMHCIIpan 4.1；`MHCII_candidate_15mer_map.csv.gz` 保留候选身份与窗口位置。由于全量肽段及 34 等位基因的乘积较大，建议先做小规模pilot确认预测字段、版本和用时。**NetMHCIIpan 为独立软件，未随包分发。**

只有在每个候选获得真正的 minPR 后，才能将其保存成 `candidate keys + MHCII_minPR` 的 CSV，并在 `score` 命令添加 `--mhc-table`，产生 `pass_lit_MHCII` 和 `pass_lit_joint4`。目前不允许自动填空或给出“4性质成功率”。

## 六、关于发表时的准确用语

**可以写：** “We recomputed Fv net charge and charge-symmetry proxies at pH 5.5, and a CDRL1/CDRL3/CDRH3 hydrophobicity index based on the Eisenberg scale, following the historical Sharma/AB-Gen-style definitions. We compared the seven ablations on 893 paired targets under a fixed candidate budget.”

**不宜写：** “These scores reproduce DualGPT-AB bitwise” 或 “Full exhibits experimentally validated viscosity/clearance/immunogenicity improvements.”

如要原封不动采用论文中的 Herceptin-derived `FvCSP > 6.61` / `HISum ∈ [0,4]` 作为强阈值，还应提供相同框架对照序列的重算值并验证软件版本；否则把这些柱状图标记为 **exploratory historical-reference cutoffs**，联合通过率只作补充。
