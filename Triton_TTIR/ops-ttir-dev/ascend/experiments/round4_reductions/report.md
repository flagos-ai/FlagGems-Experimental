# 第四轮 Sum 和 VarMean

相对第三轮同 shape 父版和原始 Ascend 基线分别配对，保持 shape、dtype、输入、显式输出、候选编译选项和计时参数。此轮在 Sum 的小输入改变启动阶段、候选签名和 grid，在 VarMean 的短行改变 grid。所有测试点先对 FP64 参考及输出保护区做数值验证，再用 16 次完整算子/graph、7 轮、20ms 目标预算计时。表中 B 级观察值按 shape 等权取配对中位数的几何平均，各算子两进程的 A/A 均为 30/30 合格。[计划](plan.md) · [TTIR 生成](kernels.py)

| 算子 | shape | 主测 / 复测，相对第三轮 | 主测 / 复测，相对最初基线 |
|---|---:|---:|---:|
| Sum，sum_dual_output | 30/30 | 1.5388× / 1.5186× | 1.5369× / 1.5198× |
| VarMean，rows_group_v2 | 30/30 | 1.6075× / 1.5788× | 1.7389× / 1.7093× |

**Sum** 延伸 H100 的单次启动方法。当 N≤16384 时，单 program 将连续输入 reshape 为与原版分块一致的二维矩阵，先沿块宽归约，得到每块 partial，再归约这些 partial 写最终值。单核写出完整中间数组和最终标量，3 个指针 ABI。15 个小输入对第三轮父版的主测/复测增量为 2.3731× / 2.3177×。较大 15 点完全复用第三轮的两阶段机器码，增量 0.9978× / 0.9950×。记录中的 executions 分别保存原始、父和候选真实执行序列的 grid、ABI、文件及哈希。[逐点计时](../round4/results/sum_dual_output) · [H100 方法](../../../H100/sum/report.md)

**VarMean** 将多行打包到同一 program，在片上复用同一份输入做 FP32 均值和中心化平方和，按行归约并写两个输出。每组最多 16 行、4096 个逻辑元素，不满一组时对行及列分别加 mask。最终版在有多行可合并且行宽小于 4096 档时使用新实现，改动的 12 个点增量 3.2980× / 3.1556×；其他 18 点复用父版。首版还测试了长行一次读入 2048 列的子块并用 Chan 公式合并均值/二阶矩；首版整矩阵增量 1.5055× / 1.5199×，整组回退后另跑全矩阵。最终规则使用过测试矩阵。[首版](../round4/results/rows_chan_v1) · [最终版](../round4/results/rows_group_v2)

## 独立精度审计

| 算子 | H100 原案例及参考 | 最终候选实际覆盖与误差 |
|---|---|---|
| Sum | 30 个性能长度，指定边界附加零、常数、交替、偏置、微小值、脉冲、NaN / ±∞。CPU FP64 验证 partial 及最终值，另验证原生 NPU FP32 sum。有限输出每元素上限为 2e-5 + 2e-6 × 对应输入绝对值和，单独比较非有限值类别。 | 83/83。最大误差占各自允许上限的比例为 partial 0.0441、最终输出 0.0268、原生对照 0.0305。原始、父版均逐项通过。 |
| VarMean | 30 个性能 shape 的 normal，加 M∈{1,17}、18 个边界 N、7 种分布，含常数、10000 偏置、低方差、交替与离群值；每一项分别取 correction 0 和 1。CPU torch.var_mean(FP64) 为判定依据，记录原生 NPU FP32 误差用于诊断。 | 282 个输入 × 2 = 564/564。方差 rtol=2e-4、atol=2e-6；均值 rtol=2e-5、atol=2e-5。最大误差占对应元素上限的比例为方差 0.0096、均值 0.0070。父版和未采用的 Chan 试验也分别 564/564，后者方差最大占比 0.1269。 |

两套验证逐项检查输入不变和输出 canary。VarMean 的 30 个性能配置按实际机器码与计时样本核对，额外边界按相同分派规则、同一生成器生成。只在上述数值域与已测分布内得出结论。[审计脚本](precision.py) · [Sum 全部观测](../../sum/tmp/round4_reductions/precision) · [VarMean 全部观测](../../var_mean/tmp/round4_reductions/precision)

## 昇腾工具

Ascend Profiler Level1 PipeUtilization 单独观察每版本 5 次执行。Sum 的 N=1024 上，父版两阶段各自 kernel duration 中位数为 2.580、1.160 µs，候选单核 1.760 µs。VarMean 的 (1024,128) 从 77.282 降至 6.760 µs。这些是单点分析器采样，表内加速比使用 NPU graph 的完整算子设备序列。[Profiler 采样](profiles)

MindStudio 对 Sum 的 N=15、16384 及 VarMean 的 (17,128)、(17,1040) 检查。四次 racecheck 均命中目标并干净，四次 memcheck 均命中目标且数值正确，但报告 VECTOR_MASK 未复位告警。继续保留为 B 级性能观测。[MindStudio 原始日志](sanitizer)

## 复现

从 `ascend/experiments/` 目录，选择空闲设备并让同一设备的任务串行执行。

~~~bash
export ASCEND_RT_VISIBLE_DEVICES=1 PYTHONPATH="$PWD" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python round3_run.py main var_mean round4_reductions.kernels rows_group_v2 --round4 --output /tmp/var-r4-replay
python round3_run.py repeat var_mean round4_reductions.kernels rows_group_v2 --round4 --output /tmp/var-r4-replay
python round4_reductions/sum.py main
python round4_reductions/sum.py repeat
python round4_reductions/precision.py sum
python round4_reductions/precision.py var_mean
python round4_reductions/diagnostics.py profile sum 12 candidate
python round4_reductions/diagnostics.py sanitizer var_mean 8
~~~

Sum 与 precision 入口会跳过同目录已有记录，从头运行请在独立工作副本中移出对应结果目录。
