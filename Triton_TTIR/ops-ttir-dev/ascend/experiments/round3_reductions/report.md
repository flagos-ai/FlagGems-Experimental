# 昇腾上的四项归约实验

均使用原 H100 矩阵的 30 个性能 shape。每点先验证原始 Ascend 基线、上一轮候选及本轮候选，再获取 7 轮、目标 20 ms、16 次 launch/graph 的配对样本。下表是 B 级观测，各 shape 等权；加速比为配对耗时比的中位数，再求几何平均。两次独立 Python 进程种子分别为 42、123 加 shape 索引。保留所有退步。四项的主测和复测均为 30/30 A/A 合格。[冻结与修订记录](plan.md) · [TTIR 生成器](edits.py)

| 算子及本轮候选 | 主测 / 复测，相对上一轮 | 主测 / 复测，相对原始基线 | 有效性能点 |
|---|---|---|---:|
| Mean，reduce_h100_v1 | 1.7462× / 1.7459× | 3.5369× / 3.5441× | 30/30 |
| LogSumExp，lse_dispatch_v3 | 1.2690× / 1.2643× | 1.2682× / 1.2612× | 30/30 |
| VarMean，var_short_v2 | 1.0690× / 1.0934× | 1.0820× / 1.0826× | 30/30 |
| Sum，reduce_h100_v1 | 1.0001× / 1.0002× | 1.0006× / 0.9993× | 30/30 |

- **Mean**。H100 将 128×8 地址展平，并提前读取多行。本轮保留上一轮 i32 索引，按 4 行预加载、原顺序累加，运行时守卫保护尺寸特化。后 18 个向量路径点对父版本的复测几何平均为 2.5343×，前 12 点为 0.9983×。[H100 方法](../../../H100/mean/report.md) · [复测](../../mean/tmp/round3/results/reduce_h100_v1/repeat)
- **LogSumExp**。H100 的单指数在线更新在初版已完成的 27 点仅约 0.96×，其余 3 点编译超出 UB。下一版将流式更新改为两次扫描，先求最大值，再累积居中指数，补足全矩阵并收窄短 N 的 tile。该版在多列跨步读取时退步，最终按编译组回退这些流式配置。其余短内层 tile 在 FP16 中完成最大值归约。在最终候选中，7 点与上一轮机器码完全相同。最终选择用到了本矩阵的测量结果。[H100 方法](../../../H100/logsumexp/report.md) · [初版](../../logsumexp/tmp/round3/results/reduce_h100_v1/main) · [两遍扫描消融](../round3/results/lse_twopass_v2) · [最终样本](../round3/results/lse_dispatch_v3)
- **VarMean**。宽度至 4096 时一次读取 FP32 输入，复用到均值及中心化平方和，两次归约保留。首版对 8192/16384 的宽行改为 1024 的整块无掩码加载，该组复测增量仅 0.9681×，最终版整个宽行组采用上一轮实现。较短 20 点与首版候选、较长 10 点与上一轮候选的机器码逐项相同。[H100 方法](../../../H100/var_mean/report.md) · [初版](../../var_mean/tmp/round3/results/reduce_h100_v1/repeat) · [最终样本](../round3/results/var_short_v2)
- **Sum**。保留两阶段及其外部可见的中间结果，测试完整 tile 去除加载 mask、单元素简化为标量拷贝。全矩阵没有一致收益，继续采用父版本。[H100 方法](../../../H100/sum/report.md) · [复测](../../sum/tmp/round3/results/reduce_h100_v1/repeat)

## 校验与 Profiler

| 算子 | 额外输入验证 | 代表配置 memcheck / racecheck |
|---|---|---|
| Mean | 30 个性能 shape × 8 类输入，父/候选 240/240；另 12 个归档边界 shape × 8 类，候选 96/96，父版本 92/96 | 0/1、1/1 |
| LogSumExp | 全部 30 个 shape × 8 类含负无穷及稀疏输入，父/候选均 240/240 | 0/2、2/2 |
| VarMean | 全部 30 个 shape × 7 类输入，correction=1，父/候选均 210/210 | 0/1、1/1（与最终版同一短行机器码） |
| Sum | 全部 30 个 shape，加归档指定长度的非有限或稀疏输入；父/候选均 83/83，包含两级输出 | 0/2、2/2 |

表中的工具计数要求命中目标 kernel、输出正确且无告警。Mean 的额外边界检查使用 H100 测试里的 FP64 和设备原生参考，输出预填 123；本次父版未过的是 (3,17,1025) 的零、常数和全负无穷，及 (3,255,2049) 的 outlier。额外边界用相同生成器从对应组父 TTIR 生成，不能据此保证原先间歇性边界问题已完全消失。上一轮同类问题也有记录。各算子的代表 memcheck 均出现向量掩码寄存器未复位告警，保留为实验候选。[数值记录](stress) · [Mean 边界](../../mean/tmp/round3_reductions/extra_mean/results) · [LogSumExp 工具报告](sanitizer/lse_dispatch_v3) · [其他三个算子的工具报告](../round3/sanitizer/reduce_h100_v1)

Ascend Profiler Level1（PipeUtilization）独立于 graph 计时，每个变体各抓 5 次实际 kernel launch。Mean (4,1024,8192) 的 kernel duration 中位数从 162.843 降到 48.061 µs。LogSumExp (1,32768,1) 从 15.120 降至 11.040 µs，(1,128,64) 从 108.782 降至 18.300 µs。分别对应四行预加载、流式两遍扫描、短 N 从 2048 缩至 128 列的改写。局部计数器随改写变化，不能独立分摊组合优化的因果收益。[Mean profile](../../mean/tmp/round3/profiles/reduce_h100_v1/26) · [LogSumExp profiles](../../logsumexp/tmp/round3/profiles/lse_dispatch_v3)

## 复现

从 `ascend/experiments/` 目录选择空闲卡。将示例中的算子和版本替换为上表对应值。

~~~bash
export ASCEND_RT_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD"
python round3_run.py main logsumexp round3_reductions.edits lse_dispatch_v3 --output /tmp/lse-r3-replay
python round3_run.py repeat logsumexp round3_reductions.edits lse_dispatch_v3 --output /tmp/lse-r3-replay
python round3_reductions/checks.py logsumexp lse_dispatch_v3
python round3_reductions/mean_boundaries.py
python round3_reductions/lse_sanitizer.py
~~~

压力、边界和工具入口跳过已有归档记录。如需从头复核，请在独立工作副本中移出对应的输出目录。MindStudio 首次运行因把工具子进程参数识别成自身命令行选项而退出，该次日志另存于 rejected_sanitizer_cli；工具计数来自改用位置参数后的实际重跑。
