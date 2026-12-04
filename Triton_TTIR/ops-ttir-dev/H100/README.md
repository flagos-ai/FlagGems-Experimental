# H100 TTIR 算子实验

**[H100 实验总报告](all_report_h100.md)** 汇总 13 个算子、379 个 shape 的性能和优化方法。各算子目录收录原始 Triton 源码、基线和优化后的 TTIR，以及逐项结果。

```text
<算子>/
├── original_triton.py
├── baseline.ttir
├── optimized.ttir
├── report.md
├── ttir/                 # 多配置或多阶段算子的全部分组及 shape 索引
└── tmp/
```

前三个文件是指向本算子归档文件的相对符号链接。`report.md` 开头列出所选 kernel、适用的 shape 或配置族、文件来源和 SHA256。多配置或多阶段算子的顶层两份 TTIR 仅作为示例。查看完整基线时打开该算子的 `ttir/README.md`，按 shape 找到实际使用的配置和 kernel。`tmp/` 保存冻结输入、上游快照、脚本、历轮候选、原始计时和可再生成的编译产物。复现实验时保留整个目录。

**分组 TTIR 快速入口**：[MM](mm/ttir/README.md)（31 个 shape、6 个 autotune 获选配置族）、[Mean](mean/ttir/README.md)（26 组）、[LogSumExp](logsumexp/ttir/README.md)（29 组）、[Sum](sum/ttir/README.md)（两阶段共 39 份基线）、[LayerNorm dX](layer_norm_backward_dx/ttir/README.md)（5 组）、[INT4 GEMM](int4_gemm/ttir/README.md)、[MoE routing](moe_routing/ttir/README.md)、[Norm＋量化](norm_quant/ttir/README.md)、[Attention dK/dV](attention_dkdv/ttir/README.md)、[Partial Top-K](partial_topk/ttir/README.md)。Vector Add、LayerNorm 前向和 VarMean 的报告矩阵各使用一份基线，可直接查看顶层文件。

基础算子报告：[Vector Add](vector_add/report.md)、[LayerNorm 前向](layer_norm/report.md)、[LayerNorm 反向 dX](layer_norm_backward_dx/report.md)、[MM](mm/report.md)、[Mean](mean/report.md)、[VarMean](var_mean/report.md)、[Sum](sum/report.md)、[LogSumExp](logsumexp/report.md)。五个复杂算子的报告见下表。

跨算子的统一实验要求见 [TTIR_EXPERIMENT_REQUIREMENTS.md](TTIR_EXPERIMENT_REQUIREMENTS.md)，包含环境、baseline 冻结、Triton 原生编译/加载/启动链及验证规范。

跨算子复用的优化知识见 [knowledge/README.md](knowledge/README.md)：TTIR 的表达力边界、已验技术目录、失败模式、诊断读法，以及每个数字的证据索引。

## 五个复杂算子的扩展实验

五项实验各自在独立算子目录组织，统一沿用LayerNorm的“契约→验证→主复测→优化→逐项消融→完整shape→复现”形式。

| 算子 | 实验入口 | 当前完整结果 | 最终版消融 | 契约 |
|---|---|---|---|---|
| INT4 反量化 GEMM | [README](int4_gemm/tmp/history/README.md) | [30点](int4_gemm/report.md) | [逐项加入/移除、2×2](int4_gemm/tmp/history/report_ablation.md) | [消融计划](int4_gemm/tmp/history/ablation_plan.md) |
| MoE routing | [README](moe_routing/tmp/history/README.md) | [30点](moe_routing/report.md) | [逐项加入/移除、阶段交叉](moe_routing/tmp/history/report_ablation.md) | [消融计划](moe_routing/tmp/history/ablation_plan.md) |
| Residual RMSNorm＋INT8 | [README](norm_quant/tmp/history/README.md) | [30点](norm_quant/report.md) | [逐项加入/移除、2×2](norm_quant/tmp/history/report_ablation.md) | [消融计划](norm_quant/tmp/history/ablation_plan.md) |
| Attention dK/dV | [README](attention_dkdv/tmp/history/README.md) | [32点](attention_dkdv/report.md) | [D64/D128和结构交互](attention_dkdv/tmp/history/report_ablation.md) | [消融计划](attention_dkdv/tmp/history/ablation_plan.md) |
| Partial Top-K | [README](partial_topk/tmp/history/README.md) | [30点](partial_topk/report.md) | [逐项链和两阶段2×2](partial_topk/tmp/history/report_ablation.md) | [消融计划](partial_topk/tmp/history/ablation_plan.md) |

每个目录都有独立运行与报告生成入口、冻结IR、原始样本、哈希和CSV；`complex_suite/`保留共用基础设施与跨算子历史。完整的第六轮 TTIR 在各目录的 `tmp/multiround/r6/ir/`，各报告标明顶层选用的配置和阶段。跨算子对照见[总览](all_report_h100.md)，逐轮搜索、源码回写及负结果见[历史索引](complex_suite/README.md)。

[本次152点最终版消融结果](complex_suite/final_ablation_report.md) · [机器可读汇总](complex_suite/final_ablation_summary.json)。

[总报告](all_report_h100.md)按13项实验分别展开，覆盖379个shape。每个shape统一只列基线时间、优化时间、加速比三项性能数据，并保留基线来源、优化方法增益和最终算术/几何平均。详细数据见[CSV](complex_suite/operator_details.csv)和[JSON](complex_suite/operator_details_summary.json)。

## 从论文附录复测设备性能

在仓库根目录按[环境说明](../docs/environment.md)准备 Python 3.12 独立虚拟环境、官方 Triton 3.7.0、PyTorch 2.12.0+cu130，并在空闲的 NVIDIA H100 80GB HBM3（SXM）上运行根入口。单算子和全平台的命令见[仓库首页](../README.md)。正式计时会重编冻结 TTIR，在预分配输入输出上先核对数值，再执行报告对应的 CUDA graph 计时。每个 shape 的加速比取各轮配对比值的中位数。复测输出单独保存，包含验证记录、原始计时、A/A 控制以及与报告的逐行比较。

八个基础算子保留原主测的轮数、随机种子和对照候选。LayerNorm dX 原始记录为 3 轮、每次 10 ms。MM 逐配置使用匹配 ABI 的基线及 `host_pid`，复跑完整 31 点和原先固定的修补子集，再按原规则替换该子集。VarMean 的 A/A 和双重启动对照独立运行三种代表形状，复现入口对两组几何平均分别使用以 1 和 0.5 为中心的 3% 相对误差。Sum 对小输入核对实际单阶段路径，对大输入核对两个 kernel 的顺序。每个复杂算子用报告的最终版消融主测驱动。冻结路径之外的候选搜索过程见各算子历史记录。

设备工作进程从本次导出的 `h100-ir/ttir/` 读取已重建文件，以 SHA256 匹配并物化为临时实验目录中的启动路径和同内容别名。基础算子的 `raw/kernel-identities.json` 记录每个 shape 实际执行的基线、候选各阶段的输入 TTIR SHA256、完整 cubin SHA256 和 ELF 可执行节 SHA256。仓库[原机器指令摘要](executable-sections.json)以报告里的 117 个原始 cubin SHA256 为键，[对应 ELF](../reference/h100-basic-cubins.zip)可直接审计；新编译核对每个输入与每个可执行节。带行信息的 PTX 经 ptxas 汇编时会把源码文件大小、修改时间写进 DWARF，因此移动目录可能改变整个 ELF 的哈希。公开入口以临时工作目录恢复历史相对结构，在源码编译时映射历史调试路径。Python 源码、TTIR 及报告原始样本保留在归档位置。

## 复现归档实验

报告生成器从已归档的配对样本重建总报告。从仓库根目录运行以下命令。

```bash
cd H100
python complex_suite/report_operator_details.py
```

归档的 Python 和 shell 脚本保留了实验时的路径和哈希。运行这些脚本时，在原命令前加 `./replay.sh`。它使用 Linux 的私有挂载命名空间，只为该命令还原旧目录；写入已有 `results/` 目录的结果会落在对应算子的 `tmp/results/` 中。需要系统允许 `unshare` 和 bind mount，普通用户还需要启用用户命名空间。示例中的设备号应替换为空闲 GPU，输出文件应使用新路径。

```bash
CUDA_VISIBLE_DEVICES=3 ./replay.sh /root/venvs/ir-ops-dev/bin/python \
  vector_add/verify_pipeline.py --names optimized --output /tmp/vector-add-pipeline-new.json
```
