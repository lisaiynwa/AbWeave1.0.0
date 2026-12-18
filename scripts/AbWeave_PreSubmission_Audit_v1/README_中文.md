# AbWeave 投稿前只读审计 v1

目标：区分历史源码/运行记录、当前文件、独立重算和仍待验证的证据。**不是重新训练或重新生成候选。** 不改原始模型、数据、checkpoint 或结果表。所有输出写入新的审计目录，目录存在即停止。仅对自己可信的 PT 和本地源码使用 `--trusted-pt`（PyTorch pickle 可能执行代码）。

## 1. 5090 初次运行

将 ZIP 上传至 `/data/lis/xabgen_v2/scripts/`，解压后：

```bash
conda activate xabgen
export ROOT=/data/lis/xabgen_v2
cd "$ROOT/scripts/AbWeave_PreSubmission_Audit_v1"
python -B selftest.py
export OUT="$ROOT/outputs/pre_submission_audit/first_audit_$(date +%Y%m%d_%H%M%S)"
export N_GRAPH=20
bash run_audit.sh --trusted-pt
```

依赖 Python 3.10+、numpy、pandas、torch（现有 xabgen 环境）。ESM 专项还需 fair-esm 和已有本地权重。`N_GRAPH=0` 表示检查全部测试 PT，不建议第一轮就运行。`run_audit.sh` 传入的参数只作用于 audit.py；bootstrap 的自定义参数请单独运行 bootstrap_audit.py。输出 `run_exit.txt` 是执行状态，不是科学审计认证。`PASS` 表示**该项有限测试**满足预期；`FAIL` 表示不一致；`REVIEW` 表示需人工核对历史执行链/假设；`BLOCKED` 表示缺少证据或文件/列名不同。`AUDIT_COMPLETE.json` 只表示完成收集，不代表模型无泄漏。

路径若迁移，`audit.py --help` 查看 `--source-root`、`--run-root`、`--result-root`、`--graph-root`、`--mask-source`、`--checkpoint`。`bootstrap_audit.py` 内置路径基于已有工作记录，不会按最新 mtime 自动选择数据。部分 v491 表格在5060；若5090缺失，复制对应冻结CSV并核对哈希，或在5060将 ROOT 改为 /data1/lis/xabgen_v2。不能用另一个版本替代。

## 2. 六项检查的主要产物

- `main/features_source_hits.txt`：实际 ESM2 构建、scalar、epitope、edge、mask 源码行号；注意非mask位置的epitope特征、边属性也可能间接依赖天然CDR；不只检查PLM。`graph_mask_audit.csv` 比较真实PT中的7维scalar与链角色、CDR/framework、design/fixed标记，检查mask、坐标和incident edge属性；这只验证已给定的标志，不证明CDR边界定义独立于天然序列。
- `main/dev4_norm_recomputed.csv`：Graph/OAS/Thera各自train原始标签重算mean与ddof=1 std（预期3467/80000/966）。注意OAS独立统计存在不等于训练使用；必须核对实际 stage 4、5 中 `--oas_dev4_norm_json` 与 Graph scaler 路径、checkpoint配置和训练loss读取链。`launcher_argument_evidence.csv`、`run_config_evidence.txt`、`checkpoint_config.json` 提供证据。默认检查full/seed_42/05_thera_dev4/epoch_082.pt；外部Benchmark checkpoint若不同，另行指定。
- `main/training_loss_functions.txt`、`training_source_hits.txt`、`launcher_argument_evidence.csv`、`checkpoint_metadata.json`：提取实际损失函数、权重、分阶段配置、optimizer.step、checkpoint选择等。代码默认值与命令行覆盖必须区分。没有最终训练器源码及有效配置，不能证明全部损失公式正确。不要根据文件名猜测训练行为。
- `main/skempi_inventory.csv`、`skempi_source_hits.txt`：定位独立测试预测、数据划分和排序记录。没有测试真值和预测值不计算虚假的相关系数。
- `main/contact_reference_edgecases.csv`、`metrics_source_hits.txt`：空接触、无重叠、部分重叠等边界的数学参考；未定义值保持空值，而不是强行填0。另见第5节实际评分测试。
- `bootstrap/bootstrap_comparison.csv`、`bootstrap/status.csv`：对冻结原表进行独立复核，包括 A common944（目标bootstrap对照及可用映射下的cluster敏感性）、B1 950/511、RawQC、E4 893/493、E2 893/493与566/284、E3及B/C。对未知格式、缺失文件标BLOCKED；Joint3需要按真实表格列名设置recipe。**不得把独立CI覆盖正式结果。** 默认5000次seed 2026是审计参数；历史B1报告源码明确如此，而E1的已有命令为seed42，A原始评估器为target bootstrap（默认10000、seed2026），common944是否继承需核查。历史原始统计调用次序/RNG状态、缺失处理、全局cluster universe可能不同，不能要求所有CI逐位相同。`exact_ci_match`仅作为数值诊断。每目标等权的cluster bootstrap与每簇等权不同；脚本同时计算后者作为敏感性分析，不混用。A的候选指标原表存在时重算100条序列的Hamming、uniqueness及AAR均值；如果没有原表，只能核查目标汇总。B RawQC能量条件性分母与四条技术失败按历史冻结统计核对，不把无界面能量当0。

## 3. ESM-2 专项（先20目标）

旧版构建代码从 graph_metadata.jsonl 的节点 `aa` 构建每条原始链，编码后回填所有节点。推理mask只将设计/CDR位置embedding置零。保留框架embedding可能已经编码天然CDR；必须确认最终数据实际采用了这条路径。

先找**原始构建使用**的metadata和本地ESM权重，不能随意选同名文件：

```bash
find "$ROOT/dataset" -name graph_metadata.jsonl -print
find "$HOME/.cache/torch/hub/checkpoints" /data/lis -name 'esm2_t33_650M_UR50D.pt' -print 2>/dev/null
```

选定后设置：

```bash
META=/实际构建使用的/graph_metadata.jsonl
ESM=/实际缓存/esm2_t33_650M_UR50D.pt
python -B esm_probe.py \
  --graph-root "$ROOT/dataset/processed/sabdab_graph_v4_train" \
  --metadata "$META" --esm-checkpoint "$ESM" \
  --out "$OUT/esm_probe" --n 20 --device cuda:0 --trusted-pt
```

使用原始节点顺序、链分组、原始序列，对照 stored/native/masked 三种embedding。在进入ESM前用其真正的 mask token 遮蔽CDR（不是用X代替）。输出每条包含CDR的链保留节点的RMSE和cosine。若stored-native RMSE远小于stored-masked RMSE，且native-masked明显不同，则说明实际保留的框架embedding含天然CDR上下文。需要同时核查metadata与PT节点身份以及版本。此结果不能量化AAR虚高程度。要获得无天然CDR上下文的结果，需要一致的masked-input特征策略和受控重新评价，必要时重训；当前脚本不会修改既有PT或模型。fair-esm的本地loader若要求同目录contact-regression权重，则补齐原有缓存，不会联网自动下载。

## 4. SKEMPI独立测试和排序

检查 `skempi_inventory.csv`、`skempi_source_hits.txt` 后，使用原始训练/val/test划分和冻结预测表。将字段映射到统一CSV，不改变单位、符号或样本身份：

`split,pdb_id,mutation_id,y_true,y_pred` （可选 `group_id,wt_sequence,mut_sequence`）。mutation_id 应含复合物、链及替换身份以避免不相关的同名突变。训练记录可无预测，但保留split和身份。测试表必须保留失败/缺失记录。检查 reverse mutation/同一复合物/序列同源分组（未提供component身份时不能证明同源隔离）。

排序表：`sample_id,candidate_id,selected,pred_ddg`，selected=0/1；包含整个候选池及最终选择，而非只给Top候选。

```bash
python -B audit.py --root "$ROOT" --out "$OUT/skempi_checked" --sections skempi \
  --skempi-table /实际统一测试及划分表.csv --ranking-table /实际完整排序表.csv
```

输出测试MAE/RMSE/Pearson/Spearman及跨split重叠。没有实测候选Kd/ΔΔG时，排序分析只说明代理指标分布，不证明亲和力改善。确认ΔΔG符号、温度/单位、同源/反向突变隔离及模型选择未使用test，方可在论文中使用结果。

## 5. 实际评分边界处理

从 metrics_source_hits.txt 找到最终调用的函数。若候选分数表含原始接触计数，将原始字段映射为 `n_native,n_pred,n_overlap,fnat,precision,f1`，保留每条原始ID与缺失记录：

```bash
python -B audit.py --root "$ROOT" --out "$OUT/metric_counts" --sections metrics \
  --metric-table /实际标准化计数及评分.csv
```

`boundary_probe.py` 允许用一个极薄的 adapter 调用**真实生产函数**。adapter 文件定义 `score(native_set, predicted_set)` 并返回 `{'fnat': ..., 'precision': ..., 'f1': ...}`，仅做参数/返回格式转换，不能在其中重写评分公式。如果真实函数接收坐标、链映射或PDB路径，则需要针对真实接口构造最小结构fixture，不能假装set适配器已测试实际PDB流程。

```bash
python -B boundary_probe.py --adapter /实际production_adapter.py \
  --out "$OUT/metric_boundary" --trusted-adapter
```

另需检查接触阈值 < / <=、原子缺失、残基映射、对齐、链重排、空预测、RMSD失败、Rosetta错误/无界面，以及 candidate→target→cluster聚合。不统一把不同指标的缺失值填0。

## 6. 其他冻结统计表

`recipe_example.json` 是模板，不是已确认的输入。将真实target-level表整理为长表，至少包含 sample_id,pdb_id,metric,arm,value；如果用原列名，recipe columns 写目标名:原名。统计表可选，提供时应有 metric,contrast,mean,ci95_low,ci95_high。两组比较在同一目标求差后按PDB簇重抽样；不对两个边际CI相减。不要把重复候选先去重；不要把Joint3无法计算条目当失败，需与历史上下界协议一致。

```bash
python -B bootstrap_audit.py --root "$ROOT" --out "$OUT/bootstrap_seed42" --draws 5000 --seed 42
python -B bootstrap_audit.py --root "$ROOT" --out "$OUT/custom_bootstrap" --skip-builtins --recipe /实际配置.json
```

A如无明确PDB mapping可通过 `--pdb-map` 提供两列 sample_id,pdb_id 冻结映射。未确认历史A的CI使用PDB簇前，不要在正文写所有实验均为PDB cluster bootstrap。

## 7. 最先回传的文件

先上传 `main/status.csv`、`bootstrap/status.csv`、`main/graph_mask_audit.csv`、`main/dev4_norm_recomputed.csv`、`main/checkpoint_config.json`、`main/launcher_argument_evidence.csv`、`bootstrap/bootstrap_comparison.csv`、`main/skempi_inventory.csv`（存在时）。若运行出错附两个log及 *_error.txt。原始PT、权重和全部大结果不必上传。源码全文收集可能较大，先提供关键命中、对应的实际 trainer 和报告源码。所有路径/参数需以服务器实际冻结记录为准；本工具在本地仅进行语法及合成测试，并未访问用户服务器。
