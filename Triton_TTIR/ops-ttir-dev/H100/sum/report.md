# Sum TTIR 优化与消融

## TTIR 配置与复现

**[按 shape 查全部基线和优化 TTIR](ttir/README.md)**。30 个输入长度共用 39 份阶段基线，索引逐 shape 列出优化前后的完整启动序列。

### 顶层代表样例

n=1024。顶层 baseline 展示原两阶段的 stage1，完整基线还要执行 stage2；优化版在一个 CTA 中直接生成最终值。报告计时包含完整启动序列。

| 文件 | 冻结来源 | SHA256 |
|---|---|---|
| [original_triton.py](original_triton.py) | [tutorial.py](tmp/scripts/tutorial.py) | `cfd6aa53df0a5fef7354b6b0e340e25594fac593028c2692aec4216bf769870e` |
| [baseline.ttir](baseline.ttir) | [ir/s1_a285dc1e753ed1f1/baseline.ttir](tmp/ir/s1_a285dc1e753ed1f1/baseline.ttir) | `a285dc1e753ed1f11b218cf1e4caf337835100f7371332a1d52502507c71cf6c` |
| [optimized.ttir](optimized.ttir) | [ir/launch_v2/n1024/r2_single16384.ttir](tmp/ir/launch_v2/n1024/r2_single16384.ttir) | `8d7ab433d955671a39ac758fd1edfc8d29b4576315126283cf91f6120d77996c` |

完整配置、阶段及选择依据见 [ablation/manifest.json](tmp/ablation/manifest.json)、[round2_manifest.json](tmp/manifests/round2_manifest.json)。
精度、计时与复现命令见[实验说明](tmp/history/README.md)。在 H100 目录用 `./replay.sh <原命令及参数>` 执行其中的历史命令。
单独导入冻结 Python 实现时，将本目录的 `tmp/scripts` 加入 `PYTHONPATH`，供 `frozen_extension` 导入使用。


来源：FlagGems全量两阶段sum，按sqrt(n)选择分块后冻结TTIR；源码/文件baseline的LLVM/PTX/cubin一致。最终single对n≤16384使用一个CTA直接写out，其余保留原两阶段。 上游源码：[Sum](https://github.com/flagos-ai/FlagGems/blob/ef8aea78fed8321c3e02a15bf31e847cd0579e4f/src/flag_gems/ops/sum.py)（链接固定到实验使用版本）。

环境：官方Triton3.7.0/H100，连续一维FP32，4 warps / 3 stages / 1 CTA，30点，7轮20ms。完整设备序列计时；该优化改变输出绑定、启动配置和kernel数量。预分配CUDA graph设备时间，不含分配、编译和CPU launch。

**最终平均加速比：算术平均1.423859×，几何平均1.356914×。** 共30个shape，A级证据。

时间是同一组配对样本各轮的中位数，单位µs；加速比为同轮基线/优化时间比的中位数。算术/几何平均按各shape加速比等权计算，未按耗时加权。

| Shape (n,) | 基线时间（µs） | 优化时间（µs） | 加速比 |
|---|---:|---:|---:|
| (1,) | 2.2132 | 1.0969 | 2.018540× |
| (15,) | 2.3497 | 1.1842 | 1.985976× |
| (16,) | 2.3182 | 1.1496 | 2.020489× |
| (31,) | 2.3650 | 1.2026 | 1.964596× |
| (32,) | 2.3371 | 1.1745 | 1.987820× |
| (63,) | 2.3900 | 1.3138 | 1.825535× |
| (64,) | 2.3644 | 1.2859 | 1.838740× |
| (127,) | 2.4107 | 1.3260 | 1.819353× |
| (128,) | 2.4245 | 1.3424 | 1.803479× |
| (255,) | 2.4178 | 1.3392 | 1.793035× |
| (256,) | 2.4692 | 1.3695 | 1.802339× |
| (511,) | 2.5614 | 1.3796 | 1.862445× |
| (1024,) | 2.5121 | 1.3755 | 1.827867× |
| (4096,) | 2.8660 | 1.6099 | 1.780161× |
| (16384,) | 3.0497 | 2.2162 | 1.376741× |
| (65535,) | 2.9845 | 2.9844 | 1.000104× |
| (65536,) | 2.9478 | 2.9423 | 1.002618× |
| (65537,) | 2.9685 | 2.9570 | 1.003819× |
| (262144,) | 3.0340 | 3.0512 | 0.997643× |
| (1048575,) | 3.7484 | 3.7368 | 1.003752× |
| (1048576,) | 3.5495 | 3.5446 | 1.000082× |
| (1048577,) | 3.6368 | 3.6158 | 1.000157× |
| (2097152,) | 4.1864 | 4.1829 | 1.002246× |
| (4194304,) | 5.2990 | 5.2964 | 1.000594× |
| (8388608,) | 7.5066 | 7.5022 | 0.998460× |
| (16777215,) | 25.1814 | 25.1890 | 0.999752× |
| (16777216,) | 24.8568 | 24.8679 | 0.999615× |
| (16777217,) | 25.1119 | 25.1188 | 0.999764× |
| (33554432,) | 46.0285 | 46.0351 | 1.000028× |
| (67108864,) | 88.3253 | 88.3264 | 1.000017× |

优化方法与性能提升：

1. **小输入由单CTA完成第一级归约。** 保留第二个拷贝kernel时为0.9991×。

   ```diff
   - # 多个CTA各写一个局部和
   - sum_kernel_1[(num_blocks,)](X, partial, N, BLOCK, ...)
   + # n<=16384：一个CTA覆盖全部输入，但仍输出到partial
   + sum_kernel_1[(1,)](X, partial, N, triton.next_power_of_2(N), ...)
     sum_kernel_2[(1,)](partial, Y, 1, ...)
   ```

   减少局部结果和第二级归约的数据量，但两个短kernel的启动及调度成本依然存在，因此仅改变第一级归约方式没有得到可靠整体收益。

2. **直接写出结果并移除第二个kernel。** 累计1.3569×；小输入15点1.8402×；直接配对增量1.3575×。

   ```diff
   - sum_kernel_1[(1,)](X, partial, N, BLOCK, ...)
   - sum_kernel_2[(1,)](partial, Y, 1, ...)
   + sum_kernel_1[(1,)](X, Y, N, BLOCK, ...)
   ```

   第一级已经得到全量和，直接写最终输出即可省去第二次kernel执行与中间结果读写。小输入计算短，移除这次启动/调度的相对收益更突出；n>16384保留原两阶段。

3. **32位索引与分组归约对照。** i32为0.9995×，分组归约0.9997×，两者组合0.9972×，未加速。

   ```diff
   - pid = tl.program_id(0).to(tl.int64)
   + pid = tl.program_id(0).to(tl.int32)
   - total = tl.sum(values, 0)
   + partial = tl.sum(tl.reshape(values, (4, BLOCK // 4), can_reorder=True), 0)
   + total = tl.sum(partial, 0)
   ```

   i32尝试降低整数地址运算开销，分组尝试改变归约树与线程间通信。这两种变换在当前配置上没有可靠整体收益，不能因为逻辑上少了宽整数或改变了树形就推断硬件执行更快。

4. **加载缓存策略对照。** .cg为0.9429×；TTIR中的加载.cs对照为1.0001×，均未采用。

   ```diff
   - values = tl.load(ptrs, mask, other=0)
   + values = tl.load(ptrs, mask, other=0, cache_modifier=".cg")
   ```

   .cg让加载优先使用L2及以下缓存，可能减少L1干扰，也可能损失有效复用，本例出现回退。公开Triton的tl.load不接受.cs，不能伪造对应源码调用；该TTIR属性对照与默认加载的机器码一致，未形成有效优化。

5. **完整CTA使用无mask加载。** 相对原始基线0.9945×。

   ```diff
   - values = tl.load(X + offsets, offsets < N, other=0)
   + if (pid + 1) * BLOCK <= N:
   +     values = tl.load(X + offsets)
   + else:
   +     values = tl.load(X + offsets, offsets < N, other=0)
   ```

   只有确认整块都在输入范围内时才去掉mask，尾块仍检查边界。意图是减少谓词和索引判断，但新分支及编译布局也有成本，当前矩阵未观察到整体改善。

6. **在最终版上组合大输入无mask分支。** 相对最终版增量0.9998×，未采用。

   ```diff
   - # 大输入沿用原来的带mask两阶段路径
   + # 大输入完整块走无mask加载，尾块和小输入最终路径保留
   + if full_block:
   +     values = tl.load(X + offsets)
   ```

   该对照检验无mask加载能否在已有单kernel小输入优化之外继续受益。结果接近1×，说明它没有补足当前最终版的主要性能瓶颈，不把这项加入正式组合。

数值、编译链、memcheck/racecheck通过；n>16384路径没有算法改动，接近1×的变化为计时波动。不能称作保持原kernel数和固定启动契约下的纯TTIR收益。
