# 昇腾归一化算子的第二轮 TTIR 优化

本轮从上一轮昇腾候选出发，迁移 H100 报告中的三项改写。每项覆盖原 H100 的全部 30 个性能 shape，dtype、grid 和 ABI 与各自父版本一致。计时和正确性只覆盖各算子的 kernel，dX 计时不包含前向、统计量计算或其他梯度。[冻结计划](plan.md) · [上一轮 13 算子报告](../report.md) · [实验契约](../../contract.md)

| 算子 | 本轮 TTIR 改写 | 对上一轮主测 | 对上一轮独立复测 | 对最初可运行的昇腾基线，主测 / 复测 |
|---|---|---:|---:|---|
| LayerNorm 前向 | 在 2048 列分块上，按 N 上界展开均值、方差、输出三遍循环 | 1.1251× | 1.0817× | 1.2599× / 1.1670×（30 点） |
| LayerNorm dX | 折叠 xhat 和 wdy 上的重复 select，保留访存掩码 | 1.0737× | 1.0735× | 0.9862× / 1.0034×（15 点） |
| NormQuant | 每行计算一次 FP32 scale 倒数，量化阶段复用 | 1.0008× | 1.0009× | 1.0014× / 1.0011×（15 点） |

表中均为 **B 级性能观测**。每点在同一设备上随机交错运行父版本、新候选、父版本 A/A 及可运行的原始基线。用同轮耗时比的中位数作为该点结果，再对 shape 等权取几何平均。主测和独立进程复测的 A/A 均为 90/90 合格（0.97–1.03）。dX 和 NormQuant 各有 15 点的原始基线超出片上缓冲区容量，这些点的增量对照为上一轮可运行的 1024 列分块版本。最后一列来自同次配对实测。[逐点结果及候选路径](performance.csv) · [主测原始样本](main) · [复测原始样本](repeat)

后续在四块 910C 板卡上对 LayerNorm 前向做了 12 次完整复测。相对最初昇腾基线，跨卡几何平均为 **1.2046×**，各进程为 1.1675×–1.2533×。[四卡逐次结果](multicard/report.md)

## 收益分布

- **LayerNorm 前向**。对 N=8704–15872 的 15 个宽行点，主测和复测分别为 1.1872× 和 1.1516×。较窄的 15 点分别为 1.0663× 和 1.0161×。因两轮有差距，用第三个种子在同一设备上重新跑了全部 30 点，得到增量 **1.1264×**，其中宽行 1.1900×，A/A 为 30/30。三轮的离散保留在表内及逐点记录中，设备频率未逐点采集。[H100 展开方法](../../../H100/layer_norm/report.md) · [第三次原始样本](../../layer_norm/tmp/h100_port/confirm)
- **LayerNorm dX**。N=8704–15872 的 15 个宽行点增量为 **1.1484× / 1.1478×**，每点两次都超过 1.03×。N=1024–8192 的 15 点为 1.0038× / 1.0040×。在有限输入及保存统计量的合同内，填零加载使无效 lane 的 wdy 为零，xhat 与 wdy 的乘积和 wdy 对归约的贡献均为零。例：shape (4096, 15872) 的复测中，父版本耗时中位数 927.99 µs，候选 810.66 µs。[H100 掩码折叠方法](../../../H100/layer_norm_backward_dx/report.md) · [该点配对数据](../../layer_norm_backward_dx/tmp/h100_port/repeat/29.json)
- **NormQuant**。两轮均无单点超过 1.01×，在本次对照精度下维持上一轮实现。初版使用标量 `tt.precise_divf`，在 FlagTree 的 TritonToLinalgIncubated 阶段触发类型断言。修订版改用标量 `arith.divf` 后完成全矩阵。量化后按原容差检查 INT8 code、scale 及反量化误差。[H100 倒数复用方法](../../../H100/norm_quant/report.md) · [失败版与实测版逐点对照](rejected/norm_quant_precise/README.md)

## 正确性与 MindStudio

| 算子 | 压力和边界结果 | memcheck 无告警 | racecheck 无告警 |
|---|---|---:|---:|
| LayerNorm 前向 | 262/262 个 H100 用例，另加 1 个强制单块候选走动态回退的 padded 用例 | 0/8 | 5/8 |
| LayerNorm dX | 225/225，含完整性能 shape、非连续行跨度、抵消敏感输入、FP64 与 ATen 参考 | 0/5 | 5/5 |
| NormQuant | 210/210 个父版本和候选配对，按全部 30 个 shape 的列宽运行 7 类输入，每例最多 3 行 | 0/2 | 2/2 |

各性能 shape 在完整行数上单独验证数值与尾部保护区。工具列是每个代表配置各运行一次该模式，LayerNorm 前向和 dX 分别覆盖全部 8 个和 5 个编译组，NormQuant 取索引 0 和 29。所有 30 次候选工具检查均命中目标 kernel 并通过对应数值验证。所有 memcheck 均报告 VECTOR_MASK 寄存器未复位。dX 两个同设备对照宽度（1008、15872）上，父版本和候选各自的六条告警相同，两侧 FP16 输出逐位相同。[压力记录](stress) · [额外回退用例](../../layer_norm/tmp/h100_port/fallback/one_tile.json) · [工具日志](sanitizer) · [dX 父版本对照](../../layer_norm_backward_dx/tmp/h100_port/memcheck_controls)

前向的 N=6656 和 12800 报告潜在 UB WAW、WAR，N=15872 报告潜在 WAR。同一宽度 15872 的父版本也出现 WAR，工具定位的操作不同。本轮保留前向和 dX 的性能候选，三个算子均未通过原合同的全部晋级条件。[前向工具报告](../../layer_norm/tmp/h100_port/sanitizer) · [父版本对照](../../layer_norm/tmp/h100_port/parent_sanitizer/29)

## 复现

在本项目已配置的 Ascend 环境，从 `ascend/experiments/` 目录运行。选择空闲设备，主测、复测分别启动 Python 进程。下面的计时写入新目录。每点先检查归档父版本和可运行原始基线的 TTIR 与机器码 SHA256，再测量新候选。三个算子每个 graph 都有 16 次 launch，每点预算分别为前向 5 轮 × 10 ms、dX 3 轮 × 10 ms、NormQuant 7 轮 × 20 ms。[改写实现](../h100_rewrites.py) · [计时入口](../h100_port.py)

~~~bash
export ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
for op in layer_norm layer_norm_backward_dx norm_quant; do
    python h100_port.py main "$op" --output /tmp/ascend-h100-replay
    python h100_port.py repeat "$op" --output /tmp/ascend-h100-replay
done
python h100_port.py confirm layer_norm --output /tmp/ascend-h100-replay
python h100_port/metrics.py > /tmp/archived-performance.csv
cmp /tmp/archived-performance.csv h100_port/performance.csv
~~~

压力入口为 `python stress.py layer_norm --h100-port`、`python h100_dx_checks.py stress` 和 `python h100_nq_stress.py`。工具入口为 `python sanitizer.py layer_norm --h100-index 29`（可换算子和索引）、`python h100_dx_checks.py sanitizer` 及 `python h100_dx_checks.py control`。压力和工具入口会跳过已有记录；重做时请在独立工作副本中移走对应输出目录。每次工具调用的实际命令和检查结果保存在对应 JSON 中。
