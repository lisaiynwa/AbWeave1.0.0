# AbWeave 文献式 HISum 未定义值审计 / 严格上下界 v5.3.3

此包**不修改 v5.3.2 的任何文献式计算公式**。只有当 44 条失败均来自 Eisenberg 比值分母为零时，才允许用严格的通过率上下界完成 893×7 全队列敏感性分析；如果存在 CDR 缺失、链序列不一致或异常残基，将拒绝计算最终图，必须回到真实 PDB+AbNumber 数据修复。

## 1. 优先排查 44 个真实错误（无须 GPU、约几十秒）

在 5090：

```bash
conda activate xabgen
ROOT=/data/lis/xabgen_v2
EVAL="$ROOT/outputs/abweave_nmi_ablation_v1"
ENGINE="$ROOT/scripts/abweave_literature_recompute_v532/literature_metrics_v53.py"
PKG="$ROOT/scripts/abweave_literature_bounded_v533"
SEQ="$EVAL/_literature_v531_inputs/real_vh_vl_cdr_893.csv"
STRICT="$EVAL/_dev_joint_inputs_v50/strict893.csv"
OUT="$EVAL/_literature_properties_893_v533"
mkdir -p "$OUT"
python "$PKG/literature_bounded_v533.py" diagnose \
 --engine "$ENGINE" \
 --errors "$EVAL/_literature_properties_893_v532/preflight_errors.csv" \
 --sequences "$SEQ" --strict "$STRICT" --outdir "$OUT"
```

输出 `Table_preflight_failure_details.csv` 列出每条候选的 CDR 序列、是否包含于 VH/VL、Eisenberg 分子与分母；直接打印错误类型和靶标分布。**先阅读此结果。**

## 2. 若且仅若所有错误都是 `ZERO_EISENBERG_DENOM`

```bash
CAND="$EVAL/_dev_joint_strict893_v50/Table_candidate_893_7x10.csv"
nohup python -u "$PKG/literature_bounded_v533.py" bounded-score \
 --engine "$ENGINE" --candidates "$CAND" \
 --sequences "$SEQ" --strict "$STRICT" \
 --outdir "$OUT" --bootstrap 3000 --seed 42 \
 > "$OUT/score.log" 2>&1 < /dev/null &
echo $! > "$OUT/score.pid"
tail -f "$OUT/score.log"
```

输出：
- `Table_unscorable_candidate_diagnostics.csv`：所有未定义值及原因；
- `Table_all_62510_candidates_with_missingness.csv`：62,510 条候选**全部保留**，未定义值保留 NaN；
- `Table_893x7_target_property_pass_bounds.csv`：每靶标十候选的下界、上界及 Pass@10 界；
- `Table_variant_rate_bounds_PDB_bootstrap.csv`：七组的严格通过率界和基于 493 个 PDB 聚类的 Bootstrap 不确定性；
- `Table_paired_full_delta_bounds.csv`：Full 相对六种消融的严格成对效应界；
- `Fig_property_rate_bounds_v533.pdf/png`：柱状图，下段是确定通过的候选，上部斜线是不可判定的理论上限，**不是已观测通过率**；
- `audit.json`：参数与源输入的 SHA256、缺失处理原则。

### 特别提醒

- 未定义的 HISum 不能视为 fail 或 pass。严格下界把它作为“未知但不算通过”，上界则作为“若该未知值能满足阈值”的最宽松极限；两者不是人为填值。
- Joint3 只有在任何已知指标不通过时才判定失败，否则若 HISum 未定义，结果也应保持未知。
- 如果存在 CDR 序列不属于真实 VH/VL，则该数据需要从 Level B PDB 重新编号核实，不能用此工具绕过。
- 旧 v5.3.2 的 Herceptin FvCSP ≈4.44 与 AB-Gen 标准 6.61 之间还有校准差异；本分析是历史公式下的**探索性跨框架代理分析**，不能称为已经精确复现 DualGPT-AB。
- 对 62,510 条候选的所有不确定性，应在论文 Methods 和补充材料明示；不能在图中仅展示下界而不声明不能评估的数量。
