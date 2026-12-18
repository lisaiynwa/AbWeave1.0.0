# AbWeave E2/E4 strict893 扩展 v1.2 — 原始代码只读

目标：复用旧100靶点的原始候选级结果，补余793个靶点；E2、E4独立推进。旧脚本及结果不修改。E5不在本包范围。

**重要限制：** 仅获得原始 E2/E4 README 和已知输出 schema，未取得 5090 的实际完整源码。此包采用分批调用原 CLI 的兼容性试验，不是已在真实服务器通过的完整适配。已根据5090真实 traceback 和 grep 确认：E2 的 loader 支持 --expected-targets 和 --expected-clusters（默认893/493）；v1.2 为每个批次传入真实数量。E4 继续读取全893/493的 strict manifest 和完整62,510候选表，只通过 --selected-targets 选择该批。E4 selected-targets loader 仍可能要求额外字段。若失败，必须根据源码生成独立适配器；不得删除检查、伪造 decoy 表或用错误数据凑数。E2 每个目标都必须符合旧 decoy 构造规则；若不可能，应保留原标准并报告覆盖率，另用真/无条件对照完成全893，不以不合格假表位充数。

## 安装和准备

```bash
conda activate xabgen
export ROOT=/data/lis/xabgen_v2
export PKG="$ROOT/scripts/AbWeave_E2_E4_Strict893_v12"
export EXP="$ROOT/outputs/ablation_strict893/E2_E4_v12"
cd "$ROOT/scripts"
# 上传 zip 后；避免覆盖既有同名目录
 test ! -e "$PKG" && unzip AbWeave_E2_E4_Strict893_v12.zip
python -B "$PKG/test_synthetic.py"
python -B "$PKG/strict893.py" prepare --root "$ROOT" --out "$EXP"
```

准备阶段校验893/493、62,510候选、旧E2/E4共同100靶点，分离793个待补靶点。v1.2 保留 v1.1 的 n_targets >=20 分批修复，同时修复 E2 的 loader 期望值：29个靶点的批次传 --expected-targets 29 --expected-clusters 29，30个靶点的批次传30/30；所有检查仍启用。所有批次均为20–30个目标且单批不重复PDB；跨批次允许相同PDB。采用平衡分配，批次数根据实际PDB最大重复数确定；若不能满足条件则停止。第一批000为最小的完整批次。旧 v1 目录和失败日志保留。原程序源代码和主要输入哈希记录于 inputs。`source_interface.txt` 是真实部署 Python 代码的带行号副本，可用于接口核查。

## 从已通过准备的 v1.1 迁移（推荐：不再重新分批）

如果已经完成 v1.1 的 27 个批次规划，则安装新版后不要重复运行 prepare，改为执行：

```bash
export OLD_EXP="$ROOT/outputs/ablation_strict893/E2_E4_v11"
# 确保新目录不存在；复制旧版已经冻结的输入和批次清单，不复制失败推理。
mkdir "$EXP" && cp -a "$OLD_EXP/inputs" "$OLD_EXP/batches" "$EXP/"
python -B "$PKG/strict893.py" verify --root "$ROOT" --out "$EXP"
```

以上命令与重新 prepare 二选一。运行时逐批重新核对 batch_plan、strict manifest 和 selected manifest。旧 v1.1 输出及失败日志不修改。

## E2/E4 真实 smoke

```bash
python -B -u "$PKG/strict893.py" e2 --root "$ROOT" --out "$EXP" --batch 000
python -B -u "$PKG/strict893.py" e4-preflight --root "$ROOT" --out "$EXP" --batch 000
python -B -u "$PKG/strict893.py" e4 --root "$ROOT" --out "$EXP" --batch 000
```

设第一批为 N 个目标（从 batch_plan.csv 查询），E2 smoke 预期 30N 候选级记录，E4 smoke 预期 40N 结构预测。每个阶段成功后写独立 PASS.json。不代表每个其余靶点都可构造 decoy。E2 失败不会影响 E4（E4 的显式 target 列表直接来自 strict893，不依赖 E2 decoy）。E4 原 CLI preflight 不输出实际选择表，正式小批次结果仍须审核。`run.log` 存在对应新目录。不要在已存在的失败目录直接重跑；保留它并使用新的输出版本，或者将失败目录移到同一新实验目录的 quarantine 子目录后重试（只在问题解决后）。

## 全量（仅在真实 smoke 通过、输入语义和 checkpoint/种子核实后）

```bash
mkdir -p "$EXP/logs"
nohup bash "$PKG/run_remaining.sh" e2 > "$EXP/logs/e2.log" 2>&1 &
# 等 E2 完成或停止后再执行 E4（同一5090）：
nohup bash "$PKG/run_remaining.sh" e4 > "$EXP/logs/e4.log" 2>&1 &
```

批次失败即停止，不跳过。只跳过已有 PASS.json 的批次。全量合并重新按候选→目标→PDB cluster bootstrap (5000, seed2026) 统计，不平均各批的 CI。脚本严格要求所有893目标完整、493簇，E2 26790行、E4 35720行。E4输出合并8,930行固定序列清单，供后续 E5 使用。所有输出留在 `$EXP`。旧E2/E4原100需再核对原 audit 的采样参数与输入策略（旧 seed/版本一致）后才可当作同一协议数据合并。旧E4 provenance需包含四checkpoint哈希，新批次须涵盖同样哈希。最终图稿的旧100样本硬编码还需要另行更新，不直接使用旧Fig.5绘图脚本。

## 测试与限制

本地 `test_synthetic.py` 仅验证候选级表校验、793靶点平衡分批（含高重复PDB测试）、分组逻辑及 E2/E4 CLI 参数构造（29/29 和 30/30；E4 保留完整893输入）；实际 E2/E4 源码、真实模型、全部PT、GPU 无法在本地执行。请勿把模拟数据作为研究结果。
