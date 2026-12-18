# AbWeave E2 Strict893 v3

原始 E2 对每条有真实表位的抗原链要求 `N >= 2k`，还要求 decoy 等大小、每链重叠 <= 0.10、质心距离 >= 8 Å。此版本不改原函数、不放宽门槛、不扩大抗原图。使用真实服务器上的原 E2 helper 函数，不从假数据生成科研结论。

主分析：全部893个冻结靶点、493个PDB聚类 True vs None；次分析：原 `choose_decoy` 成功的实际全部靶点 True vs Decoy，并报告同一子集上的 True vs None 和 decoy-region coverage。对不合格靶点不生成 decoy，也不填零。保持原 epoch82、5个候选、两种序列模式、温度1.0、8Å Cα、seed2026、edge KNN16（原 forward_batch 默认）。新版本采用统一确定性策略，因此将全部893个靶点的新结果独立计算，原100个结果留作历史复核，不拼接。总候选评分行数 17860 + 10*M，其中 M 为严格 decoy 可用靶点数。原协议两个 mode 的 true 序列相同但各自前向；实际前向包含每条件无候选token的 logits 预测。

## 5090

```bash
conda activate xabgen
export ROOT=/data/lis/xabgen_v2
export E2PKG="$ROOT/scripts/AbWeave_E2_Strict893_v3"
export E2OUT="$ROOT/outputs/ablation_strict893/E2_v3"
cd "$ROOT/scripts"
# ZIP上传至scripts；不覆盖旧目录
test ! -e "$E2PKG" && unzip AbWeave_E2_Strict893_v3.zip
python -B "$E2PKG/test_synthetic.py"
mkdir -p "$E2OUT/logs"
set -o pipefail
python -B -u "$E2PKG/e2_strict893.py" audit --root "$ROOT" --out "$E2OUT" 2>&1 | tee "$E2OUT/logs/audit.log"
# 查看 audit/eligibility.csv、audit/chain_counts.csv 及 manifest.json
# GPU空闲后，先运行2个eligible + 1个ineligible smoke
CUDA_VISIBLE_DEVICES=0 python -B -u "$E2PKG/e2_strict893.py" smoke --root "$ROOT" --out "$E2OUT" 2>&1 | tee "$E2OUT/logs/smoke.log"
# smoke通过后，全量推理；逐目标原子提交，已通过目标校验后跳过
CUDA_VISIBLE_DEVICES=0 nohup bash -c 'set -e; python -B -u "$E2PKG/e2_strict893.py" run --root "$ROOT" --out "$E2OUT"; python -B -u "$E2PKG/e2_strict893.py" report --root "$ROOT" --out "$E2OUT"' > "$E2OUT/logs/full.log" 2>&1 &
echo $! > "$E2OUT/logs/full.pid"
tail -f "$E2OUT/logs/full.log"
```

全量重新运行同一命令可按靶点续跑；若已有 report，则不要重复运行 report（先保留/归档）。不修改源脚本、权重、PT及旧结果。若遇到缺文件、无效 true mask、模型异常或哈希不符，停止并诊断，不将其归类为 decoy 不可构造。不要在 E5 占用同一GPU时运行本程序。

## 输出

- `audit/eligibility.csv`：每个目标的真实/抗原节点数、原 decoy 可用性及原因、冻结的 decoy 节点索引、PT hash。
- `audit/chain_counts.csv`：各真实表位所在抗原链的 N/k、最小不可避免重叠率、原 count gate 和更精确的必要条件（仅诊断，未改变选择）。
- `smoke/<sid>/PASS.json`：三个真实测试靶点的完整行数及文件哈希。
- `targets/<sid>/PASS.json`：每个目标的候选表/JS和hash；成功目标自动校验后跳过。
- `report/Table_E2_candidate_epitope_intervention.csv`；`Table_E2_PDBcluster_statistics.csv`（scope区分完整与decoy子集）；`Table_E2_per_target_paired_deltas.csv`；`Table_E2_target_condition_means.csv`；`Table_E2_logit_sensitivity.csv`；decoy选择与排除表；`PASS.json`。

统计按靶点等权，每个PDB cluster整体bootstrap 5000次。Cα接触是计算几何代理，不是结合实验证据。旧 Fig5 绘图程序的100 PDB固定限制不能直接复用；需按 scope 更新。程序基于用户提供的原E2源代码前265行和历史运行说明，使用真实服务器的完整原模块；仅通过本地CPU mock及不等簇统计测试，尚未在真实CUDA/893个PT上执行。若原解析器的edge_knn默认并非16，请在开始audit前核对并调整新脚本（不能与旧协议混用）。
