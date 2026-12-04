四个代表 shape 跨越 E=256/512 及两档 token 数。每版都计两阶段整套路由，第一阶段输出组分数，第二阶段输出最终索引和权重。增量与前一步配对，累计与原始实现配对；每点取同轮比值中位数，再对四点等权取几何平均。以下数字均为主测 / 独立复测。

1. **用位移和掩码计算组号。** 增量 **1.0016× / 0.9997×**，累计 **1.0016× / 0.9997×**。

   ```diff
   - token_id, group_id = pid // n_group, pid % n_group
   - expert_group = expert_ids // num_experts_per_group
   + token_id, group_id = pid >> 3, pid & 7
   + expert_group = expert_ids >> LOG2_EXPERTS_PER_GROUP
   ```

   第一阶段按 8 组分发，第二阶段的专家连续排列，每组 32 或 64 个专家。非负索引的整除与取余可直接用位运算表达。这个改动只涉及寻址，对两阶段整套耗时的影响接近测量波动。

2. **将两阶段的尺寸、选择数和 stride 固定为编译期常量。** 在位移和掩码基础上，增量 **0.9996× / 1.0035×**，累计 **1.0012× / 1.0032×**。

   ```diff
   - if pid >= num_tokens: return
   - valid_expert = e < num_experts
   - score_pos = pid * stride_scores_token + e
   - write_pos = pid * stride_out_token + rank
   + if pid >= TOKENS: return
   + valid_expert = e < EXPERTS
   + score_pos = pid * EXPERTS + e
   + write_pos = pid * TOPK + rank
   ```

   大写参数表示由当前 shape 传入的 `tl.constexpr`，TTIR 保留 ABI 并以常量替换这些参数的使用点。连续输入使用行距 E，组分数及输出行距均为 8。编译器可以折叠步长、边界和选择数的部分表达式，四点独立增量接近 1×。使用该版本需匹配编译时的尺寸和布局。

3. **将选中组的掩码广播到组内专家。** 在常量化版本上，增量 **2.8227× / 2.7072×**，累计 **2.8265× / 2.7156×**。

   ```diff
   - member = expert_group[:, None] == group_id[None, :]
   - keep = tl.sum((member & chosen[None, :]).to(tl.int32), axis=1) > 0
   + mask_2d = tl.broadcast_to(chosen[:, None], (8, E // 8))
   + keep = tl.reshape(mask_2d, (E,))
   ```

   第二阶段每个专家恰好属于一个组，且同组专家在内存中连续。直接复制 8 个布尔选择结果，替代构造 `E×8` 成员关系矩阵和对每个专家归约。四个代表点的最大独立增量都出现在这一步。

4. **用一次 8×8 比较计算稳定组排名。** 在广播掩码版本上，增量 **1.0012× / 1.0362×**，累计 **2.8309× / 2.8139×**。

   ```diff
   - cutoff, count_above = repeated_max_threshold(scores, topk_group)
   - tied = scores == cutoff
   - keep_group = (scores > cutoff) | (tied & (tl.cumsum(tied.to(tl.int32), 0) - 1 < 4 - count_above))
   + better = (scores[None, :] > scores[:, None]) | (
   +     (scores[None, :] == scores[:, None]) & (gid[None, :] < gid[:, None]))
   + keep_group = tl.sum(better.to(tl.int32), axis=1) < 4
   ```

   `repeated_max_threshold` 表示原来的四轮最大值与并列计数循环。最终版对每个组同时统计分数更高、或同分但组号更小的组数，消除轮间依赖及阈值处的前缀和。代价是计算和保存 64 个比较结果。专家八选、权重归一化及公开组分数仍使用原计算。下表的四个代表点显示这个固定八组的取舍。

| Shape | 位移/掩码 | 整数常量化 | 广播专家掩码 | 稳定排名 | 原始 / 最终 |
|---|---:|---:|---:|---:|---:|
| (16, 256) | 1.007 / 1.003 | 0.994 / 1.003 | 2.680 / 2.543 | 1.025 / 1.034 | 2.751 / 2.648 |
| (16, 512) | 1.003 / 1.004 | 1.002 / 0.999 | 4.168 / 3.994 | 1.054 / 1.040 | 4.418 / 4.166 |
| (512, 256) | 0.994 / 0.995 | 1.007 / 1.006 | 1.993 / 1.900 | 0.923 / 1.036 | 1.841 / 1.971 |
| (512, 512) | 1.003 / 0.997 | 0.995 / 1.006 | 2.852 / 2.783 | 1.007 / 1.034 | 2.870 / 2.884 |

完整 30 点主测中，位移/掩码为 1.0011×，在此基础上常量化、掩码广播与稳定排名合计 2.6329×，累计 2.6357×。四点中最大的独立增量来自广播专家掩码。(512,256) 主测的独立基线 A/A 为 0.946×，同期排名步骤为 0.923×，复测为 1.036×。追加独立复核得到 A/A 0.995×、排名增量 1.039×，该点无法据首次主测归因稳定回退。既有 (32,512) 采样中，前后版本的第一阶段为 20.92→19.68 µs，第二阶段为 86.62→12.74 µs。四点所有版本均通过组分数、归一化权重、稳定专家索引和保护区检查。 [主测配对样本](results/main) · [独立复测](results/repeat) · [控制点复核](results/confirm/12.json)
