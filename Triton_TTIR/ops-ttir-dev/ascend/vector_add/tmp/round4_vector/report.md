# VectorAdd 的紧凑 grid 与连续分块

对固定 16 个 H100 长度，v4_aligned 相对第三轮 wide_auto_only 的几何平均增量为主测 **2.8536×**、独立复测 **2.8126×**。相对最初昇腾教程基线为 **2.8693× / 2.8552×**。在另一张卡上以相同复测种子重跑，增量为 **2.7879×**，累计 **2.8419×**。主复测使用设备 10，跨卡复测使用设备 12，三个完整矩阵的 48 次 A/A 及随机完整输入数值检查全部通过。工具仍有告警，本轮速度为 B 级观测。[逐点对照](by_shape.csv) · [第二张卡的独立进程记录](second_card/v4_aligned/repeat/vector_add)

短向量不足 65536 个元素时沿用原 1024 宽块及原 grid，按运行时 N 是否 16 对齐选择整数属性。中等向量将 tile 分成 64 段，每个 program 顺序处理连续的完整 tile，仅最后一段按需掩码。大输入的原 auto_blockify 配置族使用 8192 个 FP32 元素的 tile，按 ceil(N/8192) 实际启动 program。三个分支都验证了输入和输出连续、非别名、起始指针对齐下的任意正整数尾部，输入长度范围不超过原合同上限 2²⁷。输出计算仍是直接 FP32 x+y。Grid 已改变，编译选项、入参和输出 ABI 与同点原始版本一致。[候选实现](edits.py) · [冻结计划](plan.md)

| 候选 | 主测增量 | 独立复测增量 | 计算范围 |
|---|---:|---:|---|
| v4_compact | 1.6055× | — | 6 点初筛 |
| v4_stream128 | 1.5454× | — | 6 点初筛 |
| v4_chunk16k | — | — | 6 点初筛有两点 UB 超限（需 256 KiB，可用 192 KiB） |
| v4_stream64 | 2.2673× | 2.3423× | 16 点 |
| v4_dispatch | 2.8463× | 2.8496× | 16 点，短向量合同含 N%16=0 |
| v4_general | 2.5982× | 2.6024× | 16 点，短向量统一去掉 N 的整数对齐属性 |
| v4_aligned | 2.8536× | 2.8126× | 16 点，短向量按实际整数对齐属性分派 |

设备 12 的 Ascend Profiler Level1 在 N=2²³ 记录了父版本和候选各 5 次 add_kernel。Block Num 从 8192 降为 64，Duration 中位数从 **305.66 µs** 降至 **22.62 µs**，aiv_vec_ratio 中位数从 0.025 升至 0.239。较少 program 及单 program 连续读取多块与这些计数相符。此处只覆盖一个长度。[原始 profiler 路径及读数](profile.json)

最终候选额外运行 82 项 CPU FP32 逐元素检查。比较非 NaN 输出的 FP32 位模式及 NaN 分布，覆盖 ±0、非有限值、恒定、抵消模式、原边界以及新分块/选项边界两侧的奇数和非 16 倍数。82/82 检查通过，包括源输入未修改及前后 canary。前期 v4_general 另通过同一套 82 项。[最终压力证据](stress_v4_aligned)

MindStudio 在 N=1024、1025、65537、1048577、67106817 实际检查目标。所有 10 次插桩均通过数值检查；5/5 个 memcheck 有 VECTOR_MASK 未复位告警。racecheck 4/5 无告警，最大的不规则宽块案例报告 GM 潜在 WAW。另以 v4_stream128 在同一宽度做对照也复现 GM WAW。这些证据不足以判定根因，保留风险并不作最终晋级。[最终工具日志](sanitizer_v4_aligned) · [大输入对照](sanitizer_v4_stream128)

复现时从 `ascend/experiments/` 目录运行，每卡仅执行一个设备作业。每个模式重新启动 Python 进程；已有原始记录会跳过，复测可通过 --output 选择空目录。

~~~bash
export ASCEND_RT_VISIBLE_DEVICES=10 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$PWD
for mode in main repeat; do
  python round3_run.py "$mode" vector_add round4_vector.edits v4_aligned --round4 --output /tmp/vector4-replay
done
TTIR_VECTOR_VARIANT=v4_aligned python round4_vector/validate.py stress
TTIR_VECTOR_VARIANT=v4_aligned python round4_vector/sanitize.py
python round4_vector/summarize.py
~~~
