# 论文实验与复现

## 用已有候选检验评测器

下面的实验使用 `ops-ttir-dev` 修订 `91e63d6c` 归档的 H100 LayerNorm 前向源码、最终 TTIR 和 Triton 源码对照。选用原 30 个行宽的两个端点，分别覆盖短行和长行。提案程序核对三个文件的 SHA-256，然后提交已知候选。每个点单独从源码生成文件基线，以相同 ABI、grid 和后端选项实测。CPU oracle 检查 Y、Mean 和 Rstd。归档中的旧耗时不参与选取。

从 harness checkout 执行。两个仓库放在同一父目录，Python 环境已安装 harness、PyTorch 和官方 Triton 3.7.0。`CUDA_VISIBLE_DEVICES` 改为当前空闲的 H100 编号。每个点顺序运行，保留这个目录即可检查实验。

```sh
export CUDA_VISIBLE_DEVICES=1
archive=$(realpath ../ops-ttir-dev)
work=$(mktemp -d)
cp examples/h100_layer_norm_matrix.json "$work/matrix.json"
for width in 1024 15872
do
  ttir-harness optimize --run "$work/n$width" --device cuda \
    --source "$archive/H100/layer_norm/original_triton.py" \
    --case examples/h100_layer_norm_case.py --shape 4096 "$width" \
    --knowledge-mode off --knowledge-dir "$work/kb-$width" --max-rounds 1 \
    --agent python examples/replay_h100_layer_norm.py "$archive" || break
  ttir-harness replay --run "$work/n$width" --seed 1091
done
ttir-harness summarize --manifest "$work/matrix.json" > "$work/summary.json"
```

这个清单在运行前指定 `replay_seed`。最终选取可能回退到较早的候选，所以用新种子在选取完成后再测一次，作为论文汇总值。即使这次测得回退，仍保留实测的比值。每个 run 对该种子只运行一次，保持全部成功和失败的记录。省略 `replay_seed` 的清单用于审计最终选取时的配对数据。

从 `summary.json` 的每行可以找到原始测量文件，核对 TTIR 和机器码哈希、数值校验、顺序及逐对耗时。保留基线时计作 1.0，相同程序反复计时的观测比值另存。缺测、初始化失败、证据损坏、协议不可比时，完整矩阵没有几何平均值。摘要包含清单哈希，实际预注册需要在实验开始前另行保存或发布该哈希。相同 kernel、shape 和 device 存在多种 dtype、布局或调用约定时，用各行的 `contract_sha256` 固定并区分启动签名。

## 检验知识库对搜索的贡献

1. 按算子族划分开发集和测试集。固定测试清单、独立 oracle、初始化形状、优化预算、模型版本和硬件。预先审阅知识卡，将同一测试算子的已知候选、结果和直接衍生的笔记移出起始库。每个 run 使用这份库的独立副本，保留库版本。
2. 在同一批 kernel 上分别运行 `--knowledge-mode off`、`adaptive` 和 `always`。默认 proposer 可用 `TTIR_CODEX_MODEL` 指定模型，三组使用相同的 `--max-rounds`。记录实际提案数、规划调用数、墙钟时间和到达停止条件的原因。提前停止的组可能消耗更少预算。
3. 每组使用独立会话多次运行，预先确定重复次数。同一组中的 `screen`、`confirm` 和 `final` 用于验证一次搜索的选择；对 Agent 随机性的估计需要重新启动搜索。用每次 `summarize` 的完整清单报告覆盖率、回退到基线的比例、各任务相对文件基线的加速比及等权几何平均，再对任务作配对比较。保留每次重复、所有未提升候选和失败原因。
4. 为人工 TTIR、归档回放和自动搜索分别保留来源。复核 `planner/` 的输入和耗时、`proposals/` 的提示词和响应，以及引用卡的快照。自定义 proposer 可自行访问其它数据，复现实验时需记录其版本和输入。设备计时只覆盖 kernel 工作。worker 的 `worker_elapsed_s` 另计进程启动、编译、验证和基准测试耗时；规划调用耗时保存在 `invocation.json`。

## 归档数据与可支持的结论

| 问题 | 可核查的证据与边界 |
|---|---|
| 已知 TTIR 是否在当前平台上加速 | 同一 run 的源/文件基线身份检查、独立 oracle、两次配对筛选、最终留出测量和回放。上面的两点只覆盖指定 FP16 输入和热 graph。 |
| Agent 能独立找到什么优化 | 留出算子上的真实搜索、冻结的知识输入、提案记录、失败及等预算对照。直接提交已发表 TTIR 只验证候选评测链路。 |
| 从 TTIR 搜索是否优于从 Triton 源码搜索 | 两种搜索空间需要同模型、同候选预算、同初始程序、同 oracle 和同一台设备上的独立搜索结果。将胜出的 TTIR 手工翻译回源码仅检验可表达性与执行效果。 |
| 单 kernel 结果能否解释整算子 | 当前 run 固定一个 kernel 的调用契约。归档 H100 Sum 在 1024 元素时的基线有两次 launch，优化可合并成一次。该点的原报告记录完整序列，单独测 stage 1 无法复现其整算子加速比。 |
| 所有 shape 和后端是否都已覆盖 | 两平台的历史报告各声明 13 个算子、379 个 shape。910C 上 LayerNorm dX 和残差 RMSNorm + INT8 均只在 15/30 个点有可配对基线。整理结果时应保留分母、基线编译失败和设备。 |
| 正确性和因果解释能否外推 | 适配器规定的输入、输出、容差、状态重置和边界哨兵决定数值覆盖。压力分布、越界、竞争及硬件瓶颈需要各自的输入、设备检测工具和计数器证据。源码或 case 导入的外部辅助模块也应随实验固定版本。 |

归档中可核对 `H100/layer_norm/report.md`、`H100/sum/report.md`、`ascend/all_report_910c.md` 和 `ascend/contract.md`。各阶段的机器可读记录和接受门槛见[实验协议](../DESIGN.md)。
