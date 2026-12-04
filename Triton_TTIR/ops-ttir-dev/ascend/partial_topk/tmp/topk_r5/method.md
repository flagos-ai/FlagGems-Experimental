以下四步均直接改写局部选择 TTIR，归并使用上一稳定版的 kernel 和 grid。补测把初始基线、上一稳定版、四个中间或最终版本放在同一批图里，完整计时局部选择及归并。下列增量比较该步与前一步，累计比较该步与初始两阶段基线。除注明输入分布的表格外，覆盖全部 30 个有限 FP32 随机 shape，斜线两侧为主测 / 独立复测。作为起点，上一稳定版相对初始基线为 **1.0385× / 1.0393×**。

1. **每个局部 program 只处理一个 1024 元素块。** 相对上一稳定版，增量 **0.9439× / 0.9434×**，累计 **0.9802× / 0.9804×**。

   ```diff
   - chunks_per_program = tier_width(rows, N)   # 按 shape 选 1、4 或 8
   - grid = (rows, triton.cdiv(chunks, chunks_per_program))
   - best = tl.max(scores, axis=1)             # 每个块各自沿 1024 列归约
   + grid = (rows, chunks)
   + cols = tl.program_id(1) * 1024 + tl.arange(0, 1024)
   + best = tl.max(scores, axis=0)             # 一个块用一个一维向量
   ```

   这一步将按批处理多个块的实现换成已有的单块稳定选择实现，后续可直接在连续的 1024 个值上排序。原来已用单块的形状沿用同一份局部代码。对于原来一次处理 4 或 8 块的形状，单块调度增加了 program 数，单独做这一步的全矩阵平均有回退。该数值包含两种实现各自的循环开销。

2. **先收集块内列号，一次写出 K 个值和 K 个索引。** 相对单块逐名写回，增量 **1.1243× / 1.1288×**，累计 **1.1020× / 1.1067×**。

   ```diff
   - tl.store(V + out + step, restore_sign(best, winner))
   - tl.store(I + out + step, global_id(winner))
   + local_ids = tl.where(ranks == step, winner_lane, local_ids)  # 在循环内
   + # 循环结束，ranks = tl.arange(0, K)
   + safe = tl.where(local_ids != INT_MAX, local_ids, 0)
   + picked = tl.gather(values, safe, axis=0)
   + tl.store(V + out + ranks, tl.where(local_ids != INT_MAX, picked, -float("inf")))
   + tl.store(I + out + ranks, tl.where(local_ids != INT_MAX, chunk * 1024 + safe, INT_MAX))
   ```

   循环仍逐名求最大值并在同分时选最小列号。原版在每名选出时分别写值和索引。改后仅在片内保留 K 个列号，循环外完成一次向量取值和两次连续写回。直接读取原始值保留了获胜元素的正负零位，也省去逐名重建符号的操作。这里测得的是这套取值和写回策略的整体收益。

3. **先按分数前缀排序，有歧义时逐名比较完整值。** 相对上一步的逐名选择，增量 **1.4402× / 1.4309×**，累计 **1.5871× / 1.5836×**。

   ```diff
   - ids = exact_stable_select(values, K)
   + bits = values.to(tl.int32, bitcast=True)
   + tag = tl.where(bits < 0, lanes, 1023 - lanes)
   + key = ((bits & ~1023) | tag).to(tl.float32, bitcast=True)
   + ranked = al.sort(tl.where(valid, key, -float("inf")), dim=0, descending=True)
   + if full_normal_tile and distinct_prefixes_at_top_k_plus_one(ranked, K):
   +     ids = decode_lanes(ranked, K)
   + else:
   +     ids = exact_stable_select(values, K)
   ```

   `al.sort` 对应昇腾的 `ascend.sort`。排序键保留分数的高 22 位，用低 10 位记录块内位置。对规格化有限值，如果前 K+1 项中相邻分数前缀均不同，低位精度无法改变前 K 名的顺序或入选边界，可以省去 K 轮最大值和最小列号归约。半块、含零或次正规数的块，以及第 K/K+1 名发生前缀碰撞的块，执行完整比较。收益因此随分布改变，触发回退时仍要承担先排序和检查的成本。

4. **并列最大值足够多时，直接取最小的 K 个列号。** 在前缀排序前增加并列检查。随机输入上的增量 **0.8163× / 0.8288×**，累计 **1.2955× / 1.3124×**。

   ```diff
   - ids = prefix_or_exact(values, valid, K)
   + bits = values.to(tl.int32, bitcast=True)
   + bits = tl.where((bits & 0x7fffffff) == 0, 0, bits)  # +0 与 -0 同分
   + order = tl.where(bits < 0, bits ^ 0x7fffffff, bits)
   + at_max = valid & (order == tl.max(order, axis=0))
   + if tl.sum(at_max.to(tl.int32), axis=0) >= K:
   +     lane_keys = tl.where(at_max, -lanes, -2048).to(tl.float32)
   +     ranked = al.sort(lane_keys, dim=0, descending=True)
   +     ids = -tl.gather(ranked, tl.arange(0, K), axis=0).to(tl.int32)
   + else:
   +     ids = prefix_or_exact(values, valid, K)
   ```

   当最大分数出现至少 K 次时，所有获胜值已确定，只需按列号排序就能稳定选出 K 项。按原始值取回 FP32 位仍能区分正负零。随机正态数据很少触发这条捷径，额外的最大值归约和计数使该步比仅用前缀排序更慢。在同一个代表形状上，全等、整数并列和混合零的实测方向相反。下表各列直接配对，保留这些输入差异。

| (16, 262144, 8) 的输入 | 增量（第 4 步） 前缀版 / 最终版 | 累计（第 4 步） 初始 / 最终 | 上一稳定版 / 最终 |
|---|---:|---:|---:|
| 随机正态 FP32 | 0.8113× / 0.8219× | 1.3001× / 1.2934× | 1.2389× / 1.2305× |
| 全部相等 | 2.0077× / 2.0426× | 1.5746× / 1.6025× | 1.4969× / 1.5235× |
| 整数分数并列 | 2.0115× / 2.1145× | 1.5736× / 1.6507× | 1.4982× / 1.5737× |
| 混合正负零 | 2.0084× / 2.0083× | 1.5741× / 1.5749× | 1.4990× / 1.4986× |

补测的两轮完整矩阵 A/A 均有 30/30 在 ±3% 内。下表为正式主测及复测的三版本配对，保留首次完整主测的汇总口径。这组数据与上面六版本消融分别计算。单行稀疏尾块 (1, 65537, 8) 相对初始基线为 0.961× / 0.939×。

| K | shape 数 | 初始基线 / 上一稳定版 | 上一稳定版 / 本轮 | 初始基线 / 本轮 |
|---|---:|---:|---:|---:|
| 8 | 25 | 1.0213 / 1.0231 | 1.2042 / 1.1919 | 1.2299 / 1.2194 |
| 16 | 5 | 1.1147 / 1.1142 | 1.7313 / 1.7133 | 1.9299 / 1.9092 |
| **全部** | **30** | **1.0363 / 1.0377** | **1.2793 / 1.2662** | **1.3258 / 1.3140** |

另两种专门触发完整比较的输入，在 (16, 262144, 8) 上相对上一稳定版出现回退。第 K/K+1 名的前缀相同而真实次序相反时为 0.6559×，块内有一个未入选的次正规数时为 0.6439×。[逐步配对记录](../report_ablation/topk/results) · [回退输入计时](../topk_r5_local/results/distributions_tie_v2)
