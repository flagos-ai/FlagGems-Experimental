# Attention dK/dV、INT4 GEMM、MoE routing 和 partial top-k 的昇腾 TTIR 优化

H100 矩阵的全部 122 个点以原精度、grid、ABI、编译参数和阶段顺序实测。每点交错测量同路径重编译的最初基线、上一轮候选、本轮候选与上一轮候选的 A/A。速度比逐轮配对取中位数，再对 shape 等权取几何平均，保留控制偏差和退步。所有数字为 B 级性能观测。

| 算子 | shape | 上一轮 / 本轮，主测及复测 | 最初基线 / 本轮，主测及复测 | 两轮 A/A 均合格 |
|---|---:|---|---|---:|
| attention_dkdv | 32 | 1.1309× / 1.1286× | 1.1325× / 1.1306× | 32/32 |
| int4_gemm | 30 | 3.6372× / 3.5767× | 5.5601× / 5.4366× | 30/30 |
| moe_routing | 30 | 2.6329× / 2.6352× | 2.6357× / 2.6357× | 30/30 |
| partial_topk | 30 | 1.0348× / 1.0340× | 1.0291× / 1.0285× | 30/30 |

Attention 对所有 query 循环推迟 dV cast 与点积，先得到 dK，保留两个累加器的原始归约顺序。INT4 每轮取 16 个 K 元素，均属于同一 128 元素量化组，缩小 scale/zero 的加载至一行 N 向量后广播给低、高半字节。partial top-k 使用固定 id 并以分数屏蔽已选位置；当 1024 元素 tile 尾部有效分数不足 K 时保留原始耗尽处理。MoE 指定精确 shape 和连续 stride，直接复用 H100 的 8×8 稳定排名与按组 broadcast/reshape 专家选择逻辑。[H100 Attention](../../../H100/attention_dkdv/report.md) · [INT4](../../../H100/int4_gemm/report.md) · [MoE](../../../H100/moe_routing/report.md) · [partial top-k](../../../H100/partial_topk/report.md)

MoE 单独特化整数参数的 v1 增量仅 0.9985× / 0.9993×，一并归档。[四项 v1 样本](../round3/results/h100_selection_v1) · [MoE v2 样本](../round3/results/h100_moe_groups_v2)

int4_gemm 在物理设备 15 用相同复测种子额外重跑 30 个点，相对上一轮 3.5593×，相对最初基线 5.3830×，A/A 合格 30/30。[逐点复测](../../int4_gemm/tmp/round3/second_card/h100_selection_v1/repeat)

moe_routing 在物理设备 2 用相同复测种子额外重跑 30 个点，相对上一轮 2.7177×，相对最初基线 2.7179×，A/A 合格 30/30。[逐点复测](../../moe_routing/tmp/round3/second_card/h100_moe_groups_v2/repeat)

## Ascend Profiler 与正确性

代表 shape 的 kernel_details.csv 按采集的 5 次启动逐阶段取耗时中位数，单位 µs。两阶段按原始启动顺序列出。相对速度统计采用上表的独立设备图计时。

| 算子 | shape | 前轮各阶段 | 本轮各阶段 | 额外压力通过 | MindStudio 严格通过 / 目标命中 |
|---|---|---|---|---:|---:|
| attention_dkdv | [4, 8, 2048, 64, False] | 14900.92 | 12760.48 | 16/16 | 1/2 |
| int4_gemm | [4, 1024, 1024] | 17639.45 | 4573.79 | 30/30 | 0/2 |
| moe_routing | [32, 512] | 20.92 / 86.62 | 19.68 / 12.74 | 24/24 | 0/4 |
| partial_topk | [1, 131072, 8] | 21.22 / 6.50 | 20.96 / 5.94 | 36/36 | 1/2 |

INT4 代表点的 AIV MTE2 活跃时间中位数从 7572.529 降到 237.112 µs，AIV vector 从 6554.615 降到 3190.559 µs，AI Cube MAC 两侧均为 6.933 µs。MoE 第二阶段的 AIV scalar 从 59.500 降到 7.100 µs，AIV vector 从 24.203 降到 4.204 µs。这些管线计数可重叠，单点采样不能据此分摊全矩阵收益。

额外压力覆盖 Attention 的 4 个 head_dim/因果组、4 种输入，INT4 的 6 个 shape、5 种权重/激活分布，MoE 的 4 个 shape、6 种含稳定 ties 的分布，partial top-k 的 6 个 shape、6 种分布，包含单元素尾块、正负 subnormal 与 signed zero。父版本及候选均通过数值、输入保存和 canary。MindStudio 中，INT4 racecheck 报告潜在片上 UB 写后写竞争；MoE 部分插桩阶段数值未通过。四项均保留为性能候选。[压力结果](stress) · [工具报告](../round3/sanitizer) · [Profiler 数据](../round3/profiles)

从 `ascend/experiments/` 目录运行，将 OP 替换为表中的算子名。MoE v2 使用 h100_moe_groups_v2，其他使用 h100_selection_v1。使用空闲设备，主、复测分开启动。

~~~bash
export ASCEND_RT_VISIBLE_DEVICES=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python round3_run.py main OP round3_selection.edits h100_selection_v1 --output /tmp/selection-replay
python round3_run.py repeat OP round3_selection.edits h100_selection_v1 --output /tmp/selection-replay
~~~

压力测试用 python -m round3_selection.stress OP VARIANT --indices ...，四组的性能索引分别为 attention 0 8 16 24、INT4 0 2 4 6 9 11、MoE 0 1 2 3、partial top-k 0 1 2 3 4 5。[输入生成与检查](stress.py) · [TTIR 改写](edits.py) · [冻结计划](plan.md)
