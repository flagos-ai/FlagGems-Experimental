# LayerNorm backward dX TTIR

当前统一展示见[完整结果](../../report.md)：每个shape只列基线时间、优化时间、加速比，保留算术/几何平均和方法收益。

本目录独立于上一轮前向实验。baseline来自官方Triton3.7.0教程`_layer_norm_bwd_dx_fused`的**dX计算段提取**：保留该段的加载、两次规约和dX写出语句，双方均不计算dW/dB、不使用梯度累加锁。不是完整原版fused backward的性能测试。

- [首轮结果报告](../../report.md)：有限组级收益，中间两组保留baseline。
- 契约、候选预算及验收：[optimization_plan.md](optimization_plan.md)。
- 原始语句来源：[upstream/provenance.json](../upstream/provenance.json)。
- 源码/TTIR下游一致性：[results/pipeline_baseline.json](../results/pipeline_baseline.json)。
- 提取版dX与未修改完整fused教程dX逐位一致：[results/extraction_check.json](../results/extraction_check.json)。
- 五组基线：`ir/b1024`、`b2048`、`b4096`、`b8192`、`b16384`；按N的next-power-of-two选择（最小1024）。组内baseline和候选同options、grid、ABI、加载和launcher。

## 测试入口

从仓库根目录运行，先用nvidia-smi选空闲GPU，结果目录必须是新目录：

```bash
CUDA_VISIBLE_DEVICES=7 bash layer_norm/backward_dx/test_accuracy.sh
CUDA_VISIBLE_DEVICES=7 bash layer_norm/backward_dx/test_performance.sh
```

Python固定`/root/venvs/ir-ops-dev/bin/python`（upstream Triton3.7.0，无FlagTree）。FP16 X/DY/W/DX，FP32保存统计量，N与stride为16倍数且N≤16384。计时只包括dX kernel的CUDA graph replay，不计计算保存统计量、前向、autograd、分配/编译/加载或dW/dB。

对照native ATen autograd和基于实际保存统计量的FP64公式；小用例额外CPU FP64 autograd，记录误差、有限性、canary和输入不修改。135个用例/版本。数值容差与前向不同，详见契约，不把梯度大绝对值误差直接称失败或放宽容差以接受候选。

候选名不可变，`optimized.ttir`是验收后选择的便捷副本；未达到组内主/复测至少1.02×及最差0.95×条件则保留该组baseline。失败或未采用候选均保留。固定family不同于每个shape重新autotune，不外推任意dtype/layout/行宽。


首轮候选与原始证据位于`results/`；完整主测`full.json`、独立复测`repeat.json`、A/A控制、NCU和失败日志均保留。`finalize.py`按主测冻结组级候选，复测与sanitizer只负责验收，不重新选择复测中最有利的候选。

## 第二轮瓶颈与负结果

[第二轮报告](report_round2.md)：新增8个候选均未优于第一轮parent，保留当前分组选择。报告包含同条件NCU、实际DRAM读写字节数、寄存器/同步反汇编、完整30点和独立复测；原始证据位于`results/round2/`。

## 第三轮：中心化代数与联合规约

[第三轮报告](report_round3.md)记录6个新候选、完整矩阵与独立复测、数值抵消反例和NCU资源/访存分析。最终分组选择以`results/selection.json`为准；本轮决策在`results/round3/selection_final.json`，候选在各`ir/b*/r3_*.ttir`。跨算子经验见[knowledge复盘](../../../knowledge/layernorm-backward-round3.md)。

## 第四、五轮：整体平均 1.10× 目标

[第四、五轮报告](report_round45.md)记录12种缓存/规约/掩码候选和4种内部多行调度候选，区分局部收益与整个30点矩阵是否达到目标。原始数据在`results/round4/`、`results/round5/`；[经验与负结果](../../../knowledge/layernorm-backward-round45.md)保留数值失败、布局转换和多行循环反例。

目前最终组合的全30点几何均值：主测1.0359×、独立复测1.0379×原baseline；最终入口直接复核1.0373×。已晋升b1024/b2048的`r4_center_maskfold`、b4096的`r4_evict`；**尚未达到整体平均1.10×目标**。
