# 三模型 Common950 直接结构比较 v1

仅使用已冻结的 28,500 个 candidate occurrences。原目录、PDB 和模型脚本只读。新输出目录由 OUT 指定。该包不重新预测、重新排序或替换候选。所有阶段须使用同一 manifest、同一映射规则。先执行 sample30（每模型同样的前三个目标、每目标十条），再全量审计。所有失败均保留在 candidate_results.csv/failures.csv，不会以成功子集冒充950。不要在未核实真实映射前打开 ALLOW_POSITIONAL_ANTIBODY。

## 运行（5090）
```bash
conda activate xabgen
export ROOT=/data/lis/xabgen_v2
export BREV="$ROOT/outputs/bioinformatics_revision/benchmarkB_three_models"
export MANIFEST="$BREV/manifests/benchmarkB_native_structures_3models.csv"
export PKG="$ROOT/scripts/BenchmarkB_ThreeModels_common950_v1"
export OUT="$BREV/structural_evaluation_v1"
export WORKERS=8
mkdir -p "$OUT/logs"
set -o pipefail
python -B "$PKG/test_synthetic.py"
bash "$PKG/run_benchmark.sh" audit-smoke 2>&1 | tee "$OUT/logs/audit_smoke.log"
bash "$PKG/run_benchmark.sh" audit 2>&1 | tee "$OUT/logs/audit.log"
bash "$PKG/run_benchmark.sh" native-smoke 2>&1 | tee "$OUT/logs/native_smoke.log"
bash "$PKG/run_benchmark.sh" native 2>&1 | tee "$OUT/logs/native.log"
bash "$PKG/run_benchmark.sh" report-native
```
每一阶段均要求 PASS.json。审计 PASS 表示映射/解析通过，不表示全部原子齐全。检查 candidate_results.csv 的 `pred_ab_missing_bb_atoms`、`pred_ag_missing_bb_atoms`、`heavy_antigen_inventory_ok`。若抗原原子清单不一致，全重原子轨道停止，不能直接用不同表示算 Fnat。若参考结构骨架不完整或链覆盖不同，也会停止；不能截断或猜测映射。

## 统一补全与重原子评分
优先使用原先 06_standardize_allatom_fixed_backbone.py，参数沿用已定协议。先真实 smoke：
```bash
export STD="$ROOT/scripts/benchmark_b/06_standardize_allatom_fixed_backbone.py"
python -B -u "$PKG/run_existing_standardizer.py" --manifest "$MANIFEST" --standardizer "$STD" --out "$OUT/smoke/frozen06" --max-per-model 30 --workers 2
ALLATOM_MANIFEST="$OUT/smoke/frozen06/allatom_manifest.csv" bash "$PKG/run_benchmark.sh" heavy-smoke
```
全量：
```bash
python -B -u "$PKG/run_existing_standardizer.py" --manifest "$MANIFEST" --standardizer "$STD" --out "$OUT/frozen06" --workers "$WORKERS"
ALLATOM_MANIFEST="$OUT/frozen06/allatom_manifest.csv" bash "$PKG/run_benchmark.sh" heavy
bash "$PKG/run_benchmark.sh" report-heavy
```
如果 06 不存在，包内有独立重建实现（同样去掉 H/L 侧链、PDBFixer 补全缺失重原子、保留原骨架和抗原、不调用额外 OpenMM 最小化；PDBFixer 内部可能优化新增原子）。它不是已部署 06 的字节级复现，不能混合两种重建流程。需安装已有环境中的 pdbfixer/openmm，addMissingAtoms 必须支持 seed，先真实 smoke：
```bash
bash "$PKG/run_benchmark.sh" rebuild-smoke
bash "$PKG/run_benchmark.sh" heavy-smoke
bash "$PKG/run_benchmark.sh" rebuild
bash "$PKG/run_benchmark.sh" heavy
bash "$PKG/run_benchmark.sh" report-heavy
```
本地只有 numpy/scipy/pandas/matplotlib，无 PDBFixer/OpenMM，未验证真实补全或服务器数据。原 06 的实际源码和输出列未取得，适配器使用文档 CLI；若列名不是 standardized_allatom_pdb，查看输出实际字段，再显式指定 --path-column。重原子 scorer 独立检查每个标准化 PDB 原骨架和原抗原的序列、残基编号与坐标（0.001 Å），不信任文件名或 PASS 即可直接评分。

## 映射及定义
- H/L 由 manifest 明确指定；默认要求两条抗体链各自等长、按顺序的残基编号一致。若编号不同不擅自使用序列对齐（设计区允许突变）。经原始数据/IMGT/生成器映射验证逐位对应后才可用 `ALLOW_POSITIONAL_ANTIBODY=1`，并在新 OUT 重跑审核。不同长度/覆盖需另建明确 residue mapping，不能强开。
- 抗原默认同序列、同长度，先匹配相同链 ID，再匹配唯一完全相同序列的链。显式 `antigen_mapping_csv` 需列 `pred_chain,pred_resseq,pred_icode,reference_chain,reference_resseq,reference_icode`，要求完整一一对应且序列一致，插入码为空时留空。其他实际格式会报告列名并停止。重复序列的对称链改名时不可猜测。
- 每个靶点采用 AbWeave 的参考 PDB 作为共同参考（第一条 AbWeave 记录），其它参考经角色、序列和骨架刚体对齐验证（最大偏差 ≤0.05 Å）。该阈值是本次新协议的保守审核标准，不代表已经验证真实数据。参考需包含完整 N/CA/C/O；原子审计记录实际缺失。重原子比较要求各预测抗原原子集合与共同参考一致（OXT 排除）；原参考的缺失侧链不凭空补写。若参考有大量缺原子须另行处理、报告。
- CA8 Fnat/F1：抗体全 H/L 与抗原跨组 Cα 残基对（≤8 Å），不同于原 E2/E4/E5 的 CDR 限定指标。Heavy5 Fnat/Precision/F1/Epitope F1：跨组重原子残基对≤5 Å；忽略 H/D 与可选末端 OXT。无预测接触时 recall/precision/F1=0；无参考接触停止。Clash 计算跨组重原子对 <2 Å（不等同于 Rosetta clash 或 MolProbity clashscore）。
- iRMSD：参考重原子10 Å界面残基的 N/CA/C/O 刚体拟合；抗原对齐后抗体 N/CA/C/O RMSD。dockq_ab_ag 使用标准公式（1.5、8.5 Å）与分组抗原对齐抗体 RMSD，视 H/L 为一个 partner、所有抗原链为另一个 partner，是明确分组的 DockQ-style 指标，不是已通过官方 DockQ 多链实现交叉验证的全局 DockQ。
- CDR RMSD 可提供 `CDR_MAP`，列 `sample_id,reference_chain,reference_resseq,reference_icode,cdr_label`，在共同参考中标明 H1,H2,H3,L1,L2,L3，框架对齐后计算 all-CDR、HCDR3 N/CA/C/O RMSD。没有实际 CDR 映射时默认不输出，不从 PDB 编号猜测。CDR_MAP 必须覆盖全部目标，六环齐全。设置后用新 OUT 运行相关评分。
- 报告靶点内十候选等权平均、共同950靶点等权平均、5000次 PDB accession cluster bootstrap（按 cluster sum/count，不把大/小聚类等权）；paired differences 为 AbWeave − baseline，按靶点配对，不按 candidate_index 伪配对。绝对值与配对 CI 都输出。零接触、失败率与原子完整性需报告。聚类数由实际 sample_id 提取并核对，不假定493（893为另一队列）。

## 输出
`OUT/{audit,native,heavy}/candidate_results.csv`, `failures.csv`, `PASS.json`；审计另有 `atom_inventory_summary.csv`；`report_native`/`report_heavy` 包含 target_means.csv、paired_statistics.csv、三格式图及 PASS.json。每个成功靶点单独保存 shard，--resume 会校验脚本/清单/输入文件 hash，已完成最终报告不可覆盖。修改协议使用新 OUT。原结构与 reference 数据的独立链映射、冻结候选序列来源和实际抗原覆盖仍需用服务器数据确认。Rosetta/BSA/独立能量指标、官方 DockQ 交叉校验及训练泄漏审核不包含在本包，不应假称已完成。
