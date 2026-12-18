# AbWeave Rosetta fixed-backbone interface benchmark v1

独立脚本，不改旧模型、旧评分或PDB。依赖已经安装的 BenchmarkB_ThreeModels_common950_v1 下 benchmark_b.py、benchmarkB_verified_mapping_v2.py、benchmarkB_verified_mapping_v3.py。使用 xabgen 的 numpy/pandas/scipy/torch，调用实际 RosettaScripts CLI（不要求 PyRosetta）。

## 前置：真实 dyMEAN 导出审核

`run_stage.sh audit-source` 搜索实际导出程序、提交版本、原始命令及可能保存的 X/S；`prepare-b` 复核 v3 PASS、旧缓存哈希、所有原始结构/模板/桥接输入哈希并冻结全部 28500 记录和 10 个不同 PDB 聚类的 pilot。`diagnose-dymean` 对9500原始 dyMEAN 结构计算抗原对齐前后抗原 CA RMSD、抗原对齐抗体 CA RMSD、抗体自身对齐 CA RMSD、抗体质心位移、最近跨界面 CA 距离。仅诊断，不能证明导出无误。

官方 dyMEAN sample() 返回完成 docking 的 gen_X, gen_S。需要实际旧导出代码及真实的 final X/S（不是从现有 PDB 反推的数组）。若保存了每个 occurrence 的数组，使用 `export_official_xs.py` 通过本地对应版本的 generate.to_cplx 独立导出。`--xs-index` CSV 字段：sample_id,candidate_index,xs_pt,input_template,heavy_chain,light_chain,antigen_chains,origin。antigen_chains 是 JSON 字符串列表，origin 只允许 saved_final_XS_official_export 或 exact_replay_final_XS_official_export。xs_pt 是包含 sample_id,candidate_index,X,S 的可信本地 torch 文件；X 为节点×原子×3，S 为节点 token。input_template 是生成时真实的天然输入模板，不能用已生成结构替代。此脚本为已有真实 X/S 设计，不会自动猜测张量字段或重跑生成；若没有保存最终张量，必须先用实际旧运行源码、checkpoint、随机种子、原 batch 顺序及抽样协议精确重放。不能按新10靶点单独重采样后声称为相同候选。若 replay 不可复现，需以新版本冻结全部 dyMEAN 结果并重做三模型骨架比较。

```
# dyMEAN 原始环境
python export_official_xs.py --repo /data/lis/dyMEAN --pilot "$ROUT/dymean_pilot_occurrences.csv" --xs-index /实际路径/xs_index.csv --out "$ROUT/dymean_official"
# xabgen
export DY_EVIDENCE="$ROUT/dymean_official/dymean_evidence.csv"
export DY_EXPORTER_SOURCE=/实际路径/原来的joint_XS_v2导出程序.py
bash run_stage.sh verify-dymean
```

verify-dymean 要求 pilot 的100个 dyMEAN 候选全部原子及残基身份吻合、未对齐坐标最大偏差≤0.002 Å，并验证证据文件和原始源码哈希。证据的实际模型来源必须由操作者确认；程序不能从PDB本身证明X/S出处。B评分在该门禁之前不能运行。E5本身不依赖dyMEAN，可独立进行。

## Rosetta protocol

三模型使用已经验证的跨编号映射及同一靶点共同残基范围，按共同参考顺序重新编号；不添加整颗缺失残基。保留N/CA/C/O，移除所有模型、所有蛋白链的既有侧链。若原始预测缺O，允许Rosetta补O并记录。参考C-N>2 Å断裂处分割成独立链段，三模型一致（防止裁剪抗原被人工连接）；实际预测中的额外骨架断裂记录但不因模型单独切链。仅canonical protein residues，不涉及配体或糖链。原始预测坐标不作刚体拟合。使用ref2015、PackRotamersMover和RestrictToRepacking；不使用FastRelax/OpenMM、骨架最小化或重新对接；Rosetta自动二硫键检测，未用真实全原子模板核验天然二硫键，记录输出SSBOND；如果存在跨界面SSBOND停止。后续发表前仍应检查天然二硫键连通性。primary pack_input=false, pack_separated=true, Sc/packstat开启；sensitivity pack_separated=false（同一已repack构象）。动态接口分组由canonical链映射导出。原始可观测骨架保留误差≤0.002 Å；序列、链、原子完整性均审核。输出结构中加入氢原子；几何统计排除氢、OXT。

对候选按靶点+候选索引使用确定性随机种子（E5 ON/OFF同一UID同种子），记录可执行文件哈希与协议，缓存输入和packed PDB哈希。请固定实际Rosetta安装/数据库版本（数据库没有逐文件哈希）。每个candidate保留独立输入、XML、日志、scorefile、packed PDB和result.json。运行期间不要并发启动同一track的smoke和full（共用缓存）。错误保留失败记录；修复环境后原协议可重试；代码/协议变更用新ROUT，不强行复用。

E5：复核893/493/8930正式PASS及每个 batch repeat 记录，使用 paired_pt 的 bb_coords_pred_on/off；用图PT的node_chain_id_str、node_pos、bb_coords、seq_tokens和共同参考通过链+坐标+原始序列验证节点身份，误差0.05 Å以内。没有验证过真实PT的图坐标是否与共同参考同帧，若失败不能按顺序强行映射。两臂均用 tokens_on 真实候选序列，不使用 OFF 的 mask token 作为氨基酸；检查mask、非设计序列、抗原骨架固定和候选序列。先10个独立PDB靶点×10对×2=200条smoke，再17860。每模型B 10靶点×10=100，共300。全量46,360条，smoke缓存计入全量，不额外生成500条正式样本。

统计：每靶点等权，先在每靶点每arm聚合，5000次PDB-cluster bootstrap，输出配对差异。无界面（没有5Å跨伙伴重原子接触或dSASA<=0）是实际结构结果，不能把0 dG当好结果。dG、Sc、packstat、归一化能量条件于存在界面；B目标均值使用各模型有界面的候选，配对要求两个模型各有≥1个；E5只比较同一UID两臂均有界面的对，报告实际分母及界面覆盖率。BSA和Clash等仍在全部可评分候选中汇总。dG是REU，不等于实验ΔG或亲和力。可使用天然全原子结构补充同一协议的参考/二硫键和原子级恢复验证，但能量本身不需要天然参考完整侧链。

## Run

```
conda activate xabgen
export ROOT=/data/lis/xabgen_v2
export BREV="$ROOT/outputs/bioinformatics_revision/benchmarkB_three_models"
export ROUT="$BREV/rosetta_interface_v1"
export RPKG="$ROOT/scripts/AbWeave_Rosetta_Interface_v1"
mkdir -p "$ROUT/logs"
bash "$RPKG/run_stage.sh" test
bash "$RPKG/run_stage.sh" audit-source
bash "$RPKG/run_stage.sh" prepare-b
bash "$RPKG/run_stage.sh" diagnose-dymean
# 完成上面独立的 dyMEAN X/S 审核后
# export ROSETTA_BIN=实际可执行文件
# export ROSETTA_DB=实际数据库目录（自动发现可留空）
export WORKERS=4
bash "$RPKG/run_stage.sh" B-smoke
bash "$RPKG/run_stage.sh" prepare-e5
bash "$RPKG/run_stage.sh" E5-smoke
# 审核两套 qc_summary.csv, failures.csv, PASS.json 后
bash "$RPKG/run_stage.sh" B-full
bash "$RPKG/run_stage.sh" E5-full
```

`B_smoke/`, `E5_smoke/`, `B_full/`, `E5_full/` 输出 `candidate_results.csv`, `failures.csv`, `qc_summary.csv`, `target_means.csv`, `paired_statistics.csv`, `PASS.json`。E5另有 `source_full` 和 `source_node_only` 分层统计。

本地测试使用实际 v1/v2/v3 解析函数和模拟CLI；没有运行真实 Rosetta、真实模型、真实950/893靶点。真实机器须完成 smoke 后才可继续。若 no-interface 条目导致具体版本Rosetta不输出预期字段，则保留错误并查日志，不自动填分。若未取得实际 dyMEAN 原始生成脚本/X/S，不能认定坐标导出已经通过。
