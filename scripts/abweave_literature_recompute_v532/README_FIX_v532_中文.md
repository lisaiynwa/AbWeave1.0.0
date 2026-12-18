# v5.3.2：修复重复 CDRL1 子串导致 score 报错

## 根因

v5.3.1 的 `score_one()` 曾要求 CDRH3、CDRL1、CDRL3 子序列在 VH/VL 中 `count()==1`。这是不必要的额外限制：CDR 来自 AbNumber 的 IMGT 编号，CDR 模式可能在同一序列中重复。已改为 `CDR in parent_chain`，即至少存在一次；没有重新推断 CDR 位点，也没有改动真实序列、阈值或物化计算公式。

同时改进了对 Eisenberg 指数分母为零的检测与候选级错误说明；新增 `validate` 快速审计全部 62,510 条输入，无需先跑 Bootstrap。

## 在 5090 上运行

```bash
conda activate xabgen
ROOT=/data/lis/xabgen_v2
EVAL="$ROOT/outputs/abweave_nmi_ablation_v1"
PKG="$ROOT/scripts/abweave_literature_recompute_v532"
SEQIN="$EVAL/_literature_v531_inputs/real_vh_vl_cdr_893.csv"
CAND="$EVAL/_dev_joint_strict893_v50/Table_candidate_893_7x10.csv"
STRICT="$EVAL/_dev_joint_inputs_v50/strict893.csv"
OUT="$EVAL/_literature_properties_893_v532"
mkdir -p "$OUT"

python "$PKG/test_synthetic.py"
python "$PKG/test_repeated_cdr_v532.py"
python "$PKG/literature_metrics_v53.py" validate \
 --sequences "$SEQIN" --strict "$STRICT" --outdir "$OUT"

nohup python -u "$PKG/literature_metrics_v53.py" score \
 --sequences "$SEQIN" --candidates "$CAND" --strict "$STRICT" \
 --outdir "$OUT" --bootstrap 5000 --seed 42 \
 > "$OUT/score.log" 2>&1 < /dev/null &
echo $! | tee "$OUT/score.pid"
tail -f "$OUT/score.log"
```

如有非零 `preflight_errors.csv`，停止并进一步核实，不可丢弃候选；重复子串会写入 `preflight_repeated_motifs.csv` 但不会被判定为坏数据。输出在新目录 v532，保留此前 v531 原始日志及 `score_errors.csv`。

## 限制

- `export-mhc` 的 CDRH3 窗口定位仍需要不歧义的定位信息；其原有 `vh.count(h3)==1` 约束未修改。这不影响当前 FvNetCharge/FvCSP/HISum 重算。
- 此版本不解决跨来源序列一致性独立核验、Herceptin FvCSP 参考校准以及 MHC II 测量缺失。使用与文献相同公式 ≠ 已完全复现原论文环境。
- 不得将这次修复作为导致模型指标改变的实验干预；v531 与 v532 成功条目的数值应逐条相同。
