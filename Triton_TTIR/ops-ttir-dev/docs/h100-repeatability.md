# H100 逐点计时的重复性

以下使用与论文相同的配对统计量。每个形状、每次运行分别计算基线延迟中位数、优化延迟中位数、同轮基线 / 优化的中位数。表中百分数为 `100 × (复测值 / 报告主测值 − 1)`；延迟的负值表示运行更快。比较三个指标时，分别以各自的原主测值作分母。[H100 总报告](../H100/all_report_h100.md) · [可机读主测索引](../reference/cases.csv)

## 论文归档中的独立复测

设备号是原机的物理索引，同号的主测和复测在同一张卡上运行。三列区间分别给出同一算子所有可配对形状中的最小和最大偏差。各行的链接指向原始复测样本，主测文件由参考索引的 `timing_record` 定位。末列仅统计三个数值均在 ±5% 内的形状；数值正确性和计时控制另见原报告。

| 算子 | 主测 / 复测 GPU | 基线延迟变化 % | 优化延迟变化 % | 加速比变化 % | 三项均在 ±5% |
|---|---|---:|---:|---:|---:|
| [LayerNorm](../H100/layer_norm/tmp/results/ablation/repeat.json) | 7 / 7 | −0.35 … +0.20 | −0.22 … +0.29 | −0.34 … +0.28 | 30/30 |
| [Mean](../H100/mean/tmp/results/runs/round2/final/repeat.json) | 5 / 5 | −0.60 … +3.38 | −1.35 … +1.82 | −1.34 … +3.46 | 30/30 |
| [VarMean](../H100/var_mean/tmp/results/runs/promotion_ac_v1/repeat.json) | 4 / 4 | −0.90 … +0.67 | −1.31 … +1.85 | −2.00 … +1.88 | 30/30 |
| [MM 复测](../H100/mm/tmp/host_allshape_v1/results/repeat.json)及[修补记录](../H100/mm/tmp/host_allshape_v1/results/repair_repeat.json) | 7 / 7 | −1.48 … +2.27 | −1.21 … +3.31 | −2.58 … +3.11 | 31/31 |
| [Sum](../H100/sum/tmp/ablation/results/repeat.json) | 3 / 3 | −0.98 … +1.31 | −0.56 … +1.12 | −1.76 … +1.73 | 30/30 |
| [LogSumExp](../H100/logsumexp/tmp/results/runs/r4_final/repeat_baseline.json) | 0 / 0 | −1.67 … +2.01 | −1.71 … +0.87 | −1.40 … +2.83 | 30/30 |
| [Vector Add](../H100/vector_add/tmp/results/runs/promote_cs_20261119/repeat.json) | 0 / 0 | −5.05 … +2.02 | −6.96 … +1.72 | −0.83 … +3.65 | 15/16 |
| [LayerNorm dX](../H100/layer_norm_backward_dx/tmp/history/report_round45.md) | 主测 7 | — | — | — | 所选别名缺少对应复测 |
| [INT4 GEMM](../H100/int4_gemm/tmp/ablation/results/v2_repeat/results.json) | 0 / 1 | −0.30 … +1.30 | −0.36 … +1.20 | −2.36 … +0.95 | 30/30 |
| [MoE Routing](../H100/moe_routing/tmp/ablation_v1/results/repeat/measurement/performance.json) | 2 / 3 | −1.20 … +0.25 | −0.40 … +0.77 | −1.21 … +0.36 | 30/30 |
| [Residual RMSNorm + INT8](../H100/norm_quant/tmp/ablation_v1/results/split_20261124_repeat/results.json) | 6 / 6 | −1.38 … +3.55 | −0.73 … +2.61 | −3.03 … +3.19 | 30/30 |
| [Attention dK/dV](../H100/attention_dkdv/tmp/results/ablation_v2/repeat/measurement/benchmark.json) | 4 / 5 | −1.68 … +1.29 | −1.96 … +1.33 | −2.50 … +0.74 | 32/32 |
| [Partial Top-K](../H100/partial_topk/tmp/ablation_v1/results/split_v2_20261124_repeat/results.json) | 7 / 1 | −7.50 … −5.63 | −7.25 … −5.53 | −1.21 … +0.04 | 0/30 |

LayerNorm dX 的 R4 主测对所选 `optimized` 别名直接启动 30 个形状。该轮 `repeat.json` 单独测量 `r4_parent`、`r4_evict` 和 `r4_center_maskfold`，没有该别名的直接对照。MM 以各自修补记录替换相同配置、候选和形状的原记录。其 31 点仍含报告标注的 7 个主测控制无效形状。以上可直接配对的 349 个形状中，349 个加速比落入 ±5%，318 个形状的三个数值同时落入 ±5%。[dX 主测](../H100/layer_norm_backward_dx/tmp/results/round4/selected_benchmark.json) · [dX 轮次复测](../H100/layer_norm_backward_dx/tmp/results/round4/repeat.json) · [MM 主测修补](../H100/mm/tmp/host_allshape_v1/results/repair_main.json)

## 首轮五个复杂算子回放

下表保留 2026-12-04 首轮 152 个形状的设备与结果，便于和后续实验逐次比较。数值为跨形状**有符号偏差中位数**。逐轮计算所用的 seed、轮数、每轮目标时长、候选的测量次序均与原主测吻合。152 个形状通过数值验证和 A/A 检查，152 个加速比在 ±5% 内，同时满足三项数值偏差的为 95 个。

| 算子 | 原主测 → 回放 GPU | 基线延迟 % | 优化延迟 % | 加速比 % | 三项均在 ±5% |
|---|---|---:|---:|---:|---:|
| INT4 GEMM | 0 → 3 | +2.47 | +2.71 | −0.20 | 25/30 |
| MoE Routing | 2 → 6 | −5.94 | −3.30 | −1.64 | 10/30 |
| Residual RMSNorm + INT8 | 6 → 2 | −0.03 | −0.17 | +0.27 | 30/30 |
| Attention dK/dV | 4 → 4 | +0.00 | −0.01 | −0.02 | 30/32 |
| Partial Top-K | 7 → 5 | −7.27 | −6.92 | −0.33 | 0/30 |

**Partial Top-K** 的历史独立复测已经出现同方向的耗时差异。相对历史主测，原 GPU 1 复测的基线和优化延迟中位变化为 −6.98%、−6.64%。首轮 GPU 5 相对历史 GPU 1 复测，30 个形状的逐点最大绝对偏差分别为基线 0.91%、优化 1.05%、加速比 0.63%。例如 `[1,65536,8]` 的基线 / 优化延迟在历史主测是 7.6571 / 6.4629 µs，在历史复测是 7.1842 / 6.0593 µs，首轮回放为 7.1766 / 6.0617 µs。所有形状的输入哈希及基线、最终版各阶段 cubin 哈希都与主测相符。[主测](../H100/partial_topk/tmp/ablation_v1/results/split_v2_20261124_main/results.json) · [独立复测](../H100/partial_topk/tmp/ablation_v1/results/split_v2_20261124_repeat/results.json)

**MoE Routing** 历史 GPU 2 与 GPU 3 主、复测的延迟逐点差异至多 1.20%。GPU 6 首轮回放中，30 个基线延迟全部低于主测，偏差为 −7.33% 至 −4.21%，优化延迟偏差为 −6.39% 至 −2.58%。这组差异超过原有两次测量所见范围。30 个输入的哈希相符，两个专家数组大小、两阶段、基线与最终版共 8 个 cubin 哈希均相符。随后在原主测 GPU 2 上重新运行同一矩阵，30/30 个形状的三个数值均在 ±5% 内。相对主测，基线延迟偏差为 −0.53% 至 +0.13%，优化延迟为 −0.31% 至 +0.15%，加速比为 −0.27% 至 +0.27%，几何平均为 1.541952×（报告 1.542132×）。该次对照支持按物理 GPU 复现对绝对延迟的重要性。两次测量分属不同时段，无法仅由此确定设备差异的具体物理原因。[主测](../H100/moe_routing/tmp/ablation_v1/results/main/measurement/performance.json) · [编译记录](../H100/moe_routing/tmp/ablation_v1/results/main/measurement/compile.json)

**Attention dK/dV** 原主测和首轮均在 GPU 4 使用 1200 MHz 锁频协议。四个配置族的基线与最终版 cubin 全部一致。两个越界形状均在原始轮次中出现间歇性延迟增长。例如 `[2,8,2048,64,true]` 的七轮基线从历史 104.70–104.89 µs 扩大到首轮 105.02–219.41 µs，其中一次独立同程序控制达 224.41 µs。`[2,8,2048,128,false]` 的基线历史最大值为 765.82 µs，首轮最大值为 1579.97 µs。通过 A/A 的中位数检查仍可能伴随个别轮次大幅波动。[主测逐轮样本](../H100/attention_dkdv/tmp/results/ablation_v2/main/measurement/benchmark.json) · [编译资源记录](../H100/attention_dkdv/tmp/results/ablation_v2/main/measurement/resources.json)

**INT4 GEMM** 在 GPU 3 上的 5 个越界形状各有至少一项基线或优化时延超出 ±5%；所有加速比偏差均在 −1.29% 至 +3.69% 内。30 个形状的基线及最终版 cubin 与主测相同。**Residual RMSNorm + INT8** 跨 GPU 6 和 2 的 30 个形状均通过三项数值检查。[INT4 主测](../H100/int4_gemm/tmp/ablation/results/v2_main/results.json) · [NormQuant 主测](../H100/norm_quant/tmp/ablation_v1/results/split_20261124_main/results.json)

原始文件的设备快照记录采样时刻的设备状态。缺少与每一轮计时同步的时钟、功率及其他活动遥测时，它们无法说明逐点频率或确定一次波动的物理原因。复核上述异常时，可用原 GPU 的 UUID 确定设备，按原实验是否锁频、相同 seed 和次数运行，保留所有新旧轮次，再分别报告两项延迟与配对加速比。[环境与驱动快照](environment.md)

### 首轮原始计时文件指纹

首轮文件位于该次运行的 `<operator>/raw/` 下。SHA-256 标识用于上述五项分析的测量批次。另一次在原 GPU 2 上进行的 MoE 对照，其 `performance.json` 的 SHA-256 为 `539e13b423026a7b16087dacb4dc25ce70b242c84182268186a4a32ca4ec911e`。

| 算子 | 文件 | SHA-256 |
|---|---|---|
| INT4 GEMM | `results.json` | `218ff6aa45525a31f3c1d97853ea693cc4c95b9b89546e8df59d7730982acb62` |
| MoE Routing | `performance.json` | `58522f0cfb099d69dce15d20112f6d7d636698d7fd3806f387171058d395bf49` |
| Residual RMSNorm + INT8 | `results.json` | `98c73c450ad00fbe4b895fe9a4bb8d371c6cdc54d347e1279e3e7b7aecad0fb0` |
| Attention dK/dV | `benchmark.json` | `ea074de3c87ffb10a58eb51fb1f5d288ee38045bdb22164164376f7f5a8696b9` |
| Partial Top-K | `results.json` | `535fc5a6d259ddbcfc27c9316206512fff56417bb1cd3313fdf302929fef7a69` |

## 可选的实测频率对照

`python reproduce.py --platform h100 --device original --operator mean --match-recorded-clocks` 在分配的空闲 H100 上运行独立时钟对照。默认回放遵循历史驱动。补充对照按主测 GPU UUID 提取遥测，保留全体样本，以利用率大于零的样本判定运行频率。程序要求有效样本数至少等于矩阵形状数、所有有效样本的 SM 和显存频率分别只有一个取值，然后以该 SM 频率回放并核对显存频率。Mean 和 LogSumExp 使用主测 JSON 中 SHA-256 固定的连续采样 CSV，VarMean 和 Sum 使用主测 JSON 内的时间序列。

| 算子 | 有负载时观测 SM / 显存频率（MHz） | 采样数 / 利用率大于零的采样数 | 补充对照 |
|---|---|---:|---|
| Mean | 1830 / 2619 | 1348 / 941 | SM 锁定 1830 |
| VarMean | 1830 / 2619 | 65 / 64 | SM 锁定 1830 |
| LogSumExp | 1680、1785、1815、1830 / 2619 | 1356 / 967 | SM 在有负载时变化，沿用原驱动 |
| Sum | 1830 / 2619 | 432 / 422 | SM 锁定 1830。另有 1 个空闲样本记录 345 MHz |
| Attention dK/dV | 原驱动锁定 1200 | — | 继续由 Attention 驱动管理 |
| 其余算子 | — | — | 使用原驱动 |

该对照需要能独占设备并管理 SM 时钟的环境。若所选卡已有外部时钟策略，设置 `TTIR_H100_PRESERVE_SM_LOCK=1` 可保留该策略，仅观测和核对频率。预检时已处于目标 SM 频率也会直接观测。需要设置锁频时使用 `nvidia-smi -lgc`，工作进程结束或抛出异常时使用 `-rgc` 恢复自动 SM 调频。NVML 的 SM 锁频接口提供设置和复位操作，当前路径无法读取或重建任意管理员预设的频率区间。

各算子的时钟决策、原始文件指纹、空闲和有负载采样分布、实际卡 UUID、调频与复位结果，以及本次取得的运行中频率分布记录在 `clocks/<算子>.json`。这一补充对照在 `run.json` 中标记为 `supplemental_recorded_sm`。遥测采用离散采样，读者可在原始文件核对采样间隔和采样期间的设备状态。

上述五项首轮实测、原卡 MoE 以及下列两个频率对照均有逐轮耗时摘录。压缩包中的每个成员对应一次独立测量；索引给出完整原始文件和公开摘录各自的 SHA-256。[逐轮样本](../verification/diagnostics/paired-samples.zip) · [索引](../verification/diagnostics/index.json)

在同一张原卡上，Mean 按自动频率运行时记录到 1980 MHz，30 个形状中 23 个通过三项 ±5% 检查。锁定原测观测到的 1830 MHz 后，29 个通过，几何平均为 1.416179×（论文 1.410628×）。剩余形状 `(64,256,1024)` 的加速比偏高 10.79%。VarMean 按同样方法锁定 1830 MHz 后，三项检查从 24/30 提高到 30/30，几何平均为 1.339941×（论文 1.341165×）。两次补测单独列出；正式矩阵采用原驱动的计时设置。[Mean 逐点对照](../verification/diagnostics/mean-clock-comparison.csv) · [VarMean 逐点对照](../verification/diagnostics/var-mean-clock-comparison.csv) · [VarMean 原测和补测的频率分布](../verification/diagnostics/var-mean-clock.json)
