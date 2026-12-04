# 大 N Partial Top-K TTIR 优化

## TTIR 配置与复现

**[按 shape 查全部基线和优化 TTIR](ttir/README.md)**。30 个 shape 均索引 local、merge 两个阶段的基线与最终选择。

### 顶层代表样例

rows=1、N=65536、K=8。顶层展示第二阶段 merge；完整运行还要先执行 local。源文件含两个阶段。

| 文件 | 冻结来源 | SHA256 |
|---|---|---|
| [original_triton.py](original_triton.py) | [frozen_baseline.py](tmp/scripts/frozen_baseline.py) | `bdfc60203d92ccb88c19e8c3abe2ab0c443d6c10bfca00926ab18a967220df15` |
| [baseline.ttir](baseline.ttir) | [ablation_v1/ir/m1_n65536_k8/merge/baseline.ttir](tmp/ablation_v1/ir/m1_n65536_k8/merge/baseline.ttir) | `c80a9a5c5861814d7d766e719fa4c66819b50982ab11e60f8b0bee4ff558f803` |
| [optimized.ttir](optimized.ttir) | [multiround/r6/ir/m1_n65536_k8/merge/optimized.ttir](tmp/multiround/r6/ir/m1_n65536_k8/merge/optimized.ttir) | `6f9e1ef68e75bf0e45fb7070169a35c93d70ae68f3812ae3048cc99385fdaea7` |

完整配置、阶段及选择依据见 [ablation_v1/manifest.json](tmp/ablation_v1/manifest.json)、[multiround/r6/selection.json](tmp/multiround/r6/selection.json)。
精度、计时与复现命令见[实验说明](tmp/history/README.md)。在 H100 目录用 `./replay.sh <原命令及参数>` 执行其中的历史命令。


来源：采用 FlagGems 分块重复选择思路建立的两阶段研究基线。每 1024 个输入先保留 K 项，再从局部候选中选择全局 Top-K；并非生产实现的原样提取，也不使用全排序作为基线。 参考源码：[分块 Top-K](https://github.com/flagos-ai/FlagGems/blob/ef8aea78fed8321c3e02a15bf31e847cd0579e4f/src/flag_gems/ops/topk.py)（链接固定到实验使用版本）。

环境：官方Triton3.7.0，H100，连续有限FP32，K=8/16、chunk1024，4 warps / 3 stages / 1 CTA，无逐点autotune。保留两kernel、workspace、ABI/grid，计入完整local＋merge。预分配CUDA graph设备计时，不含分配、编译或CPU launch，配对计时与A/A检查通过。

**最终平均加速比：算术平均1.278042×，几何平均1.275797×。** 覆盖全部30个shape，A级性能证据。

时间为同一会话中各轮耗时的中位数，单位µs；加速比为同轮基线/优化时间比的中位数，不必恰好等于两列时间中位数之比。算术和几何平均均对各shape加速比等权计算。

| Shape (rows, N, K) | 基线时间（µs） | 优化时间（µs） | 加速比 |
|---|---:|---:|---:|
| (1, 65536, 8) | 7.6571 | 6.4629 | 1.185005× |
| (1, 65537, 8) | 8.1223 | 6.7835 | 1.196572× |
| (1, 131072, 8) | 8.1751 | 6.7089 | 1.219759× |
| (1, 262144, 8) | 8.9750 | 7.0629 | 1.269598× |
| (1, 262144, 16) | 17.4133 | 11.3257 | 1.539661× |
| (1, 1048576, 8) | 15.7962 | 11.6291 | 1.358038× |
| (4, 65536, 8) | 7.9932 | 6.6884 | 1.195104× |
| (4, 65537, 8) | 8.4158 | 7.0359 | 1.196516× |
| (4, 131072, 8) | 9.2576 | 7.5484 | 1.224809× |
| (4, 262144, 8) | 12.3884 | 9.7390 | 1.272825× |
| (4, 262144, 16) | 23.9571 | 16.2420 | 1.476124× |
| (4, 1048576, 8) | 30.4795 | 22.8227 | 1.335548× |
| (16, 65536, 8) | 11.4432 | 9.3791 | 1.220633× |
| (16, 65537, 8) | 11.7891 | 9.8276 | 1.196962× |
| (16, 131072, 8) | 16.5793 | 13.3233 | 1.244504× |
| (16, 262144, 8) | 27.0985 | 20.9024 | 1.296454× |
| (16, 262144, 16) | 52.7629 | 38.5242 | 1.369492× |
| (16, 1048576, 8) | 89.8338 | 69.4068 | 1.294250× |
| (64, 65536, 8) | 26.1295 | 20.5616 | 1.271349× |
| (64, 65537, 8) | 26.9993 | 22.3173 | 1.209592× |
| (64, 131072, 8) | 46.3129 | 36.0643 | 1.284155× |
| (64, 262144, 8) | 86.5151 | 67.4934 | 1.281676× |
| (64, 262144, 16) | 166.5477 | 128.5873 | 1.295247× |
| (64, 1048576, 8) | 322.3416 | 250.1127 | 1.288714× |
| (128, 65536, 8) | 45.9230 | 35.8762 | 1.280052× |
| (128, 65537, 8) | 47.7167 | 39.4382 | 1.209880× |
| (128, 131072, 8) | 85.9084 | 67.4109 | 1.274365× |
| (128, 262144, 8) | 163.9245 | 127.7197 | 1.283431× |
| (128, 262144, 16) | 317.0085 | 247.0427 | 1.283271× |
| (128, 1048576, 8) | 632.4761 | 491.1848 | 1.287666× |

优化方法与性能提升：

1. **FP32 max改为每轮重算有序uint32 key（负结果）。** 增量0.956820×、累计0.956820×。

   ```diff
   - best = tl.max(values, 0)
   + bits = values.to(tl.int32, bitcast=True)
   + keys = (bits ^ ((bits >> 31) | -2147483648)).to(tl.uint32)
   + best_key = tl.max(keys, 0)
     # 该初版在每次K选择时都重新编码
   ```

   有序整数key允许用uint32 max表达分数选择，但每轮重新编码增加位运算和状态转换，抵消了可能的归约收益。本项回退照实保留，不把“整数归约可用”当作已经加速的证明。

2. **再把key编码移到循环外、携带key状态。** 增量1.117830×、累计1.069569×。

   ```diff
   - for step in range(K):
   -     keys = ordered_key(values)
   + values = tl.where(values == 0.0, 0.0, values)
   + keys = ordered_key(values)
   + for step in range(K):
         best_key = tl.max(keys, 0)
   +     keys = tl.where(ids == best_id, 8388607, keys)
   ```

   ordered_key按上一项的位运算定义，将编码移出循环并直接携带key状态，省去K轮重复的FP32到整数顺序表示转换。±0先归一化，已选元素置为-inf对应的有序key；最小原始index tie规则保持不变。

3. **再固定原始ids，去掉ids循环状态。** 增量1.110134×、累计1.187225×。

   ```diff
   keys = tl.where(ids == best_id, 8388607, keys)
   - ids = tl.where(ids == best_id, 2147483647, ids)
   + # ids保持原值；移除由keys中的哨兵状态表示
   ```

   索引本身不需要随每轮改写，固定ids可以减少循环携带向量及每轮select。短尾块耗尽后的-inf与INT_MAX保护仍保留，避免padding候选干扰全局稳定排序；不能只删更新而忽略哨兵语义。

4. **再静态展开K次选择。** 增量1.015756×、累计1.205880×。

   ```diff
   - for step in range(K):
   + for step in tl.static_range(K):
         # 固定K=8/16，按原顺序执行选择和状态更新
   ```

   展开固定K使迭代常量和状态传递对编译器可见，减少循环控制并提供跨迭代调度空间。选择仍有前后依赖，不是把K次选择并行化；代码和活跃状态也可能增大。

5. **再用有限输入/完整tile合同简化mask和耗尽判断。** 增量1.022197×、累计1.232743×。

   ```diff
   - values = tl.load(X + offsets, offsets < N, other=-float("inf"))
   + # 仅在合同证明本stage所有输入lane都有效时
   + values = tl.load(X + offsets)
     # N=65537等尾块路径继续使用mask和耗尽保护
   ```

   利用完整tile、固定grid和至少K个有限候选的前提，删除恒真mask及不可能触发的部分耗尽判断，减少谓词/选择状态。尾块的保护继续保留，不将某个整齐shape的合法删除推广到全部N。

6. **merge再改成已排序局部列表的头部归并。** 增量1.030203×、累计1.269838×。

   ```diff
   - # merge每轮在CHUNKS*K个候选上做选择
   + cursor = tl.full((CHUNKS_PAD,), 0, tl.int32)
   + head = tl.load(V + chunk_offsets * K, valid_chunk, other=-float("inf"))
   + # 每轮只比较各列表head，选中后推进该列表cursor并加载下一项
   ```

   local输出每个chunk的有序K列表，因此未消费元素都不大于当前头部；只比较各列表head即可选择全局下一项。merge逻辑宽度由CHUNKS×K缩到约CHUNKS，但会新增cursor依赖和后续小加载。收益由完整local+merge两kernel计时确认，不适用于任意未排序workspace。

7. **头部选择再用packed uint64稳定比较（最终版）。** 增量1.004750×、累计1.275797×。

   ```diff
   - best_key = tl.max(head_key, 0)
   - best_id = tl.min(tl.where(head_key == best_key, head_id, 2147483647), 0)
   + packed = (head_key.to(tl.uint64) << 32) | (2147483647 - head_id).to(tl.uint64)
   + winner = tl.max(packed, 0)
   + best_id = 2147483647 - (winner & 0xFFFFFFFF).to(tl.int32)
   ```

   高32位编码值顺序，低32位反向编码原始index，使一次uint64 max同时表达最大值和最小index优先。它以更宽状态和64位归约代价换掉第二次min归约，不能仅凭归约次数就断言更快。当前增量约0.48%，不单独宣称已隔离出稳定硬件收益；耗尽和无效头部仍保留保护。


条件收益不能相加。增量相对前一版本，累计相对原始基线，各项存在依赖和交互。

每轮重算key的回退照实保留；packed头部比较相对uint32版本约0.4%–0.5%，不单独宣称可靠收益。indices严格精确、value数值精确，±0等价；头部归并依赖局部列表有序。

全部时间、加速比和方法收益使用同一组原始配对样本；冻结最终选择不变。新增中间消融未全部重跑sanitizer，最终版沿用已有通过记录。
