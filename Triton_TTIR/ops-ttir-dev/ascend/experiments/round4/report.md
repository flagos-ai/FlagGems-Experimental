# 第四轮：五个昇腾 TTIR 算子的性能与精度

同一份 H100 矩阵上完成 136 个 shape 的主测和独立复测。三种实现共享输入、输出约定和精度门槛。按算子修改了候选的启动网格；Sum 的 15 个小输入还将两个内核融合为一个内核，仍写出所有分块和及最终标量。每点先检查数值和保护区，再对同轮耗时比取中位数，对 shape 等权取几何平均。全部 136 个点的两轮 A/A 均通过 [0.97, 1.03]。计时证据等级为 B。[逐点结果](by_shape.csv) · [真实序列、各阶段哈希和全部计时样本](results)

| 算子 | 相对第三轮，主测 / 独立复测 | 相对最初昇腾基线，主测 / 独立复测 | 可与原始基线配对 |
|---|---:|---:|---:|
| VarMean | 1.6075× / 1.5788× | 1.7389× / 1.7093× | 30/30 |
| Partial Top-K | 1.0106× / 1.0095× | 1.0395× / 1.0384× | 30/30 |
| VectorAdd | 2.8536× / 2.8126× | 2.8693× / 2.8552× | 16/16 |
| Sum | 1.5388× / 1.5186× | 1.5369× / 1.5198× | 30/30 |
| LayerNorm dX | 1.6005× / 1.7079× | 1.8607× / 2.0578× | 15/30 |

dX 的增量列覆盖全部 30 点；累计列覆盖可运行原始基线的 15 个较窄点。其余 15 个宽行的原始基线编译超出 UB，宽行单独对第三轮的增量复测为 1.4225×。同种子在另一张卡重复全 30 点为 1.6199×。此前的总表可通过[第三轮报告](../round3/report.md)查询。

## 数值与边界精度审计

| 算子 | 新候选专项用例 | 实际校验范围 |
|---|---:|---|
| VarMean | 564/564 | 282 组数据分别用 correction=0 和 1，对照 CPU FP64 的方差和均值 |
| Partial Top-K | 270/270 | 全部 30 个 shape × 9 类有限输入；检查两阶段全部 FP32 位、稳定索引、输入不变及尾部保护区 |
| VectorAdd | 82/82 | 原 shape、额外非整块长度、±0 等的逐位对照和输入输出保护检查，特殊值口径见分项报告 |
| Sum | 83/83 | 两个公开输出均核对 FP64 参考，并检查 NPU FP32 结果及 NaN/±∞ 类别 |
| LayerNorm dX | 465/465 | 225 个归档及消减敏感用例，另加 240 个实际触发多行网格的 padded 用例；FP64 公式、ATen 反向、输入和保护区均检查 |

第三轮原本的两组 379 个随机 shape 数值检查都通过。额外用逐位判据审计第三轮 Partial Top-K 后，在六个混合正负零用例中观察到 8,220 处符号位差异，数值及稳定索引仍正确。第四轮所列版本 tier_sign_v2 在所有 270 个新用例中，同时满足数值、索引、原始位模式与保护区要求。失败消融保留，例如早期 signed_id 在负数压力输入上有真实数值和索引错误。独立的三阶段修复候选 signed_zero_epilogue_v2 在 54/54 个专项用例中也能保留符号，但全矩阵增量复测为 0.7114×。[第三轮十三项精度审计](round3_accuracy.md) · [新 Top-K 逐项对照](../../partial_topk/tmp/round4_topk/precision/tier_sign_v2) · [旧 Top-K 逐项对照](../../partial_topk/tmp/round4_topk/precision/round3_parent)

## 改写与 Ascend Profiler

- VarMean 在短行组内一次读取多行，复用数据计算两遍中心化统计。(1024,128) 的采样中位数 77.28 → 6.76 µs。Sum 的融合内核在 N=1024 从两个阶段 2.58 + 1.16 µs 变为一个 1.76 µs 的阶段。[两项实现、压力及工具结果](../round4_reductions/report.md)
- VectorAdd 改变每个 program 负责的连续分块数，在 N=2²³ 上实际启动块数由 8192 降到 64，采样为 305.66 → 22.62 µs。跨卡增量复测为 2.7879×。[VectorAdd 报告](../../vector_add/tmp/round4_vector/report.md)
- dX 将 4 或 8 行归入一个 program，共用 W 的列分块。N=1024 的采样为 306.69 → 45.88 µs，N=15872 为 798.38 → 576.23 µs。[dX 报告及精度链接](../../layer_norm_backward_dx/tmp/round4_dx/report.md)
- Top-K 以 1、4 或 8 个局部块一组，将所选元素的符号带入稳定索引的选择过程。索引 22 的局部阶段采样为 3434.06 → 3069.10 µs，归并阶段为 37.92 → 38.46 µs。该候选按结构组使用了本矩阵上的探索结果。[设计与失败消融](../../partial_topk/tmp/round4_topk/plan.md) · [阶段级采样](profiles/tier_sign_v2)

Ascend Profiler 采样与正式计时分开。MindStudio 检查的代表配置中仍有 memcheck 的 VECTOR_MASK 未复位告警，VectorAdd 某个额外大尾部在 racecheck 报告潜在全局内存写后写冲突。精度全过是上述输入和判据下的结果，实验候选仍受工具验收条件约束。[Top-K 工具原始日志](sanitizer/tier_sign_v2) · [dX 工具原始日志](../../layer_norm_backward_dx/tmp/round4/validation/dx_batch_v3/sanitizer) · [VectorAdd 检查](../../vector_add/tmp/round4_vector/sanitizer)

## 复现

从 `ascend/experiments/` 目录运行。下例使用已确认空闲的设备和新的计时目录。Sum 的不同启动序列使用 round4_reductions/sum.py 的专用计时入口。

~~~bash
export ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python round3_run.py main layer_norm_backward_dx round4_dx.edits dx_batch_v3 --round4 --output /tmp/ln4
python round3_run.py repeat layer_norm_backward_dx round4_dx.edits dx_batch_v3 --round4 --output /tmp/ln4
python round4/summarize.py | cmp - round4/by_shape.csv
~~~
