# 第三轮：910C 上的 13 个 TTIR 算子

按原 H100 矩阵重跑 379 个 shape。每点对原始基线（可运行时）、上一轮、本轮先做数值及保护区检查，再用 NPU graph 交错计时，另设父版本 A/A。各 shape 取同轮耗时比的中位数，再等权取几何平均。主测、复测是两个独立进程；379/379 个点的两次 A/A 均落在 [0.97, 1.03]。表中为 B 级性能观测。[冻结计划](plan.md) · [逐点 CSV](by_shape.csv) · [逐轮耗时和 TTIR 路径](results)

| 算子 | 相对上一轮，主测 / 复测 | 相对最初昇腾基线，主测 / 复测 | 原始基线配对 / 全部 shape |
|---|---:|---:|---:|
| mm | 738.7559× / 739.6788× | 765.1949× / 766.1270× | 31/31 |
| norm_quant | 11.5589× / 12.0261× | 8.4527× / 9.0386× | 15/30 |
| int4_gemm | 3.6372× / 3.5767× | 5.5601× / 5.4366× | 30/30 |
| mean | 1.7462× / 1.7459× | 3.5369× / 3.5441× | 30/30 |
| moe_routing | 2.6329× / 2.6352× | 2.6357× / 2.6357× | 30/30 |
| layer_norm | 1.0462× / 1.0860× | 1.2500× / 1.3577× | 30/30 |
| logsumexp | 1.2690× / 1.2643× | 1.2682× / 1.2612× | 30/30 |
| attention_dkdv | 1.1309× / 1.1286× | 1.1325× / 1.1306× | 32/32 |
| var_mean | 1.0690× / 1.0934× | 1.0820× / 1.0826× | 30/30 |
| partial_topk | 1.0348× / 1.0340× | 1.0291× / 1.0285× | 30/30 |
| vector_add | 1.0160× / 0.9995× | 1.0150× / 1.0237× | 16/16 |
| sum | 1.0001× / 1.0002× | 1.0006× / 0.9993× | 30/30 |
| layer_norm_backward_dx | 1.0094× / 1.0116× | 0.9985× / 0.9969× | 15/30 |

累计列共覆盖 349 个可配对点。dX、NormQuant 各有 15 个宽行 shape 的原始内核编译超出 UB；这 30 点通过分块代码获得上一轮和本轮的增量实测。增量及累计均来自同次直接配对。LogSumExp、VarMean 和 VectorAdd 的配置组选择使用过该矩阵的测量结果。消融版本及失败记录一并存档。[归约报告](../round3_reductions/report.md) · [矩阵、量化及向量报告](../round3_linear/report.md) · [选择、注意力及 INT4 报告](../round3_selection/report.md)

## MM 的基线及 PyTorch 对照

**复核结论：表内约 766× 表示恢复教程基线在此后端的严重退化，不能解读为相对成熟 GEMM 的加速。** 中大矩阵候选仍慢于 torch.mm；新增设备复测、graph 大小敏感性和其他验收缺口见[实验复核](../audit_report.md)。

MM 将 A/B 的循环内指针张量改为二维块指针。三种配置的编译产物均把离散的逐元素读取改为块拷贝，保留矩阵乘与累加。766.1270× 的复测几何平均以本项目最初教程在 910C 上的编译产物为基线。为定位其绝对性能，另选 3 个 shape，用同卡、同输入、同输出预分配、相同 graph 大小和交错采样直接比较本轮内核与 PyTorch NPU 的 torch.mm；每侧均通过独立数值参考。[编译产物对照](../../mm/tmp/round3_linear/lowering) · [PyTorch 配对的原始样本](../../mm/tmp/round3/torch_mm)

| 方阵维度 | torch.mm 中位数，µs | 本轮候选中位数，µs |
|---:|---:|---:|
| 256 | 16.14 | 11.77 |
| 2048 | 71.93 | 244.23 |
| 4096 | 429.97 | 1729.37 |

## 性能分析与验收

13 个算子均取得 Ascend Profiler Level1 采样。每个采样对象独立采集至少 5 次目标 kernel，列出阶段耗时及 AI Vector、MTE2/MTE3 和 AI Cube MAC 时间的中位数；管线时间可以重叠。CANN 部分导出提示可能截断，汇总脚本对导出的实际 kernel 次数做检查。正式加速比来自上面的无插桩配对图计时。[逐阶段计数和原始 CSV 路径](kernel_profiles.csv)

- MM 在 1152³ 的采样中，由 42404.56 µs 降到 53.70 µs；INT4 在 (4,1024,1024) 的 MTE2 活跃时间由 7572.53 µs 降至 237.11 µs。
- MoE 在 (32,512) 的第二阶段由 86.62 µs 降至 12.74 µs。Mean 在 (4,1024,8192) 由 162.84 µs 降至 48.06 µs。
- NormQuant 以两条 FP32 运算实现有限量化区间的近偶舍入。额外的 1018 个舍入边界值符合 FP64 参考，240 个端到端用例的全部 3,541,200 个 INT8 码逐位一致。
- LayerNorm 前向在精确列宽的快路径复用 X 块，共 263 项压力及回退用例通过；dX 的 225 项压力用例通过。前向仍有 memcheck 告警及潜在 UB 竞争，INT4 的代表配置有潜在 UB 写后写竞争。MM 新候选的一个代表配置同时通过 memcheck 和 racecheck。其余工具结果按实际命中阶段和配置解读。[前向验证](../../layer_norm/tmp/ln_specialize/sanitizer/reuse) · [dX 压力用例](../../layer_norm_backward_dx/tmp/round3/stress) · [各候选工具结果](sanitizer)

第二设备重跑的 30 点几何平均增量分别为前向 1.0786×、Mean 1.7438×、MoE 2.7177×、INT4 3.5593×、NormQuant 11.5881×。VectorAdd 的增量全矩阵复测为 0.9995×，14 个点的候选与父版本机器码相同；两个自动分块大输入约 1.09×。Sum 的增量约为 1.00×。[跨卡逐点记录](second_card)

## 复现

从 `ascend/experiments/` 目录运行，选择空闲设备，主测和复测分别运行一个 Python 进程。正式证据按算子、候选版本和 shape 保留；要重新计时可指定新输出目录。

~~~bash
export ASCEND_RT_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python round3_run.py main mm round3_linear.edits block_loads_v2 --output /tmp/r3-replay
python round3_run.py repeat mm round3_linear.edits block_loads_v2 --output /tmp/r3-replay
python round3/summarize.py | cmp - round3/by_shape.csv
python round3/profile_summary.py | cmp - round3/kernel_profiles.csv
~~~
