# 第三轮 13 算子的精度复核

**按第三轮无插桩的实际数值标准，选中的 13 个候选全部通过。** 冻结矩阵共 379 个 shape，主测和独立复测各 379/379。两个种子下候选和父版均有完整数值记录，输出保护区全部通过；原始基线两次各能核验 349 个 shape，另外 30 个是 dX、NormQuant 各 15 个原始基线编译超出 UB 的宽行点。已从原始 JSON 重算逐点表并核验选中 TTIR 的哈希。数值参考和容差见 [accuracy.py](../accuracy.py)，选中版本、两轮结果和输出检查见 [第三轮汇总校验](../round3/summarize.py) 和 [逐点记录](../round3/by_shape.csv)。

**“在第三轮容差内通过”不能替代所有浮点输出的位级一致。** 第四轮对第三轮 PartialTopK 机器码做了补查：6 个 shape × 9 类输入，按原数值/索引标准 54/54，通过严格 FP32 位型标准 48/54。6 个混合正负零用例在 local/final 合计出现 8,220 个零符号位差异，数值、稳定索引、输入位和 canary 都正确。第三轮的 torch.equal 把 +0 和 −0 作为数值相同。上述统计针对第三轮二进制，第四轮新候选的验收另行计算。[逐例严格对照](../../partial_topk/tmp/round4_topk/precision/round3_parent)

## 各算子的覆盖范围

每行“点数”均为主测、复测分别通过的 shape 个数。浮点容差写作 (atol, rtol)，未指定逐位时只表示相应数值判据。

| 算子 | 点数 | 第三轮校验与额外测试 |
|---|---:|---|
| attention_dkdv | 32 | dK/dV 对 CPU FP64 显式参考，(0.008, 0.03)。额外 4 个配置 × 4 分布，共 16/16。[记录](../../attention_dkdv/tmp/round3_selection/stress/h100_selection_v1) |
| int4_gemm | 30 | INT4 解包/反量化后对 FP64 matmul、再舍入 FP16 的参考，(0.035, 0.003)。额外 6 个配置 × 5 分布，共 30/30。[记录](../../int4_gemm/tmp/round3_selection/stress/h100_selection_v1) |
| layer_norm | 30 | 输出绝对误差 ≤0.01，mean、rstd 按 FP64 参考分别用 (1e−5,2e−5)、(1e−5,2e−4)。262 个 H100 压力用例及 1 个额外回退共 263/263。[记录](../../layer_norm/tmp/ln_specialize/stress/reuse) |
| layer_norm_backward_dx | 30 | dX 对保存统计量的 FP64 参考 (0.01,0.01)，并要求归一化 RMS <0.003。225/225 个额外边界/抵消等用例，检查 canary、输入不变并记录原生误差。[记录](../../layer_norm_backward_dx/tmp/round3/stress) |
| logsumexp | 30 | FP64 logsumexp 参考 (0.002,0.001)。30 个性能 shape × 8 类（含全负无穷、稀疏），240/240。[记录](../../logsumexp/tmp/round3_reductions/stress/lse_dispatch_v3) |
| mean | 30 | FP64 mean 参考 (0.002,0.002)。性能 shape 的 240/240、额外 12 个边界 shape 的 96/96 均由选中候选通过。相同附加边界上父版本 92/96，4 个失败涉及 (3,17,1025)、(3,255,2049)；更早轮次出现过 10 次边界失败。[性能 shape 的压力记录](../../mean/tmp/round3_reductions/stress/reduce_h100_v1) · [额外边界](../../mean/tmp/round3_reductions/extra_mean/results) |
| mm | 31 | CPU FP32 matmul 后舍入 FP16，(0.01,0.001)。3 个配置族，含矩形、padded stride、零和抵消输入，36/36。[记录](../../mm/tmp/round3_linear/stress/block_loads_v2) |
| moe_routing | 30 | 分组分数 (2e−6,1e−5)，归一化权重 (1e−6,1e−5)，专家索引精确相等。4 个 shape × 6 类（含稳定 ties），24/24。[记录](../../moe_routing/tmp/round3_selection/stress/h100_moe_groups_v2) |
| norm_quant | 30 | 残差对 FP32 数值精确；scale (1e−9,3e−5)；Q 对 FP64 参考允许误差 1 code，另约束重构误差。附加 240 个父/候选配对（每例最多 3 行），3,541,200 个 INT8 code 零差异；浮点输出用 torch.equal；独立近偶舍入微测 1018/1018。[配对](../../norm_quant/tmp/round3_linear/compared/bounded_rne) · [微测](../../norm_quant/tmp/round3_linear/rounding/result.json) |
| partial_topk | 30 | 中间和最终值数值相等，稳定索引完全相等。6 个 shape × 6 类的第三轮原标准为 36/36；正负零位型的更严格结果见上文。[原压力记录](../../partial_topk/tmp/round3_selection/stress/h100_selection_v1) |
| sum | 30 | 最终值和各分块 partial 均对 FP64 检查，容许 2e−5 + 2e−6 × 对应输入绝对值和。83/83 个压力用例含部分长度的边界及非有限值。[记录](../../sum/tmp/round3_reductions/stress/reduce_h100_v1) |
| var_mean | 30 | 对 CPU FP64，方差 (2e−6,2e−4)，均值 (2e−5,2e−5)。第三轮 30 个 shape × 7 类输入，correction=1，210/210。[记录](../../var_mean/tmp/round3_reductions/stress/var_short_v2) |
| vector_add | 16 | 全部元素用 torch.equal 对 FP32 参考加法。store_cs、wide_vector 各有 48 个边界检查；逐份查机器码，store_cs 测的配置与最终前 14 点的机器码相同，wide_vector 这里测的配置与最终两个大输入的自动分块机器码不同。后两个点采用两次全尺寸测试计入本表。[边界记录](../round3_linear/stress) · [最终逐点记录](../round3/results/wide_auto_only) |

## 插桩限制

MoE 的代表配置 4 次 MindStudio 阶段/模式组合全部命中目标，只有第二阶段 group_idx_and_topk_triton 的 memcheck 重放取得了数值结果。其余三次分别为 topk_with_k2_triton 的 memcheck、racecheck，以及 group_idx_and_topk_triton 的 racecheck；应用日志均有同步错误 507035，未完成输出校验，尽管包装器退出码为 0。其他选中算子的代表插桩未见未输出数值的记录；多项 memcheck 掩码告警、INT4 和部分前向 racecheck 风险仍影响工具验收。第三轮浮点数值通过、插桩工具无告警、所有特殊值按位一致应分别报告。[MoE 代表插桩命令和日志](../../moe_routing/tmp/round3/sanitizer/h100_moe_groups_v2/00) · [第三轮工具报告](../round3/sanitizer) · [前向工具报告](../../layer_norm/tmp/ln_specialize/sanitizer/reuse)
