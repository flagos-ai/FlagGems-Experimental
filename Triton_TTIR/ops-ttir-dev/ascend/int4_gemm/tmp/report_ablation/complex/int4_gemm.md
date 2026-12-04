以下六步均用同一组四个代表 shape 测量，包含 M=17 的行尾。每个 shape 的原始内核、五个中间版本和最终版在同一进程内交错计时。增量为上一步 / 本步，累计为原始基线 / 本步。先取同轮耗时比的中位数，再按四个 shape 等权取几何平均，下文按主测 / 独立复测列出。权重每字节含相邻两个 K 位置的 INT4 值，每组 128 个 K 元素，K 为 128 的倍数，K 分块为 16。

1. **高、低半字节共用量化组号。** 增量 **1.6571× / 1.6347×**，累计 **1.6571× / 1.6347×**。

   ```diff
     group_low = k_low[:, None] // qGroupSize
   - group_high = k_high[:, None] // qGroupSize
   + group_high = group_low
   ```

   `k_low` 为偶数，`k_high = k_low + 1`，这对元素总落在同一 128 元素组。复用组号后，两份 scale 地址和两份 zero 地址分别使用相同的索引。代表点 (32,1024,1024) 的 ttadapter 中，`memref.copy` 静态操作数由 6 降到 4，`scf.for` 由 5 降到 3。

2. **用右移计算共享组号。** 在复用组号基础上，增量 **1.0087× / 0.9952×**，累计 **1.6684× / 1.6375×**。

   ```diff
   - group_low = k_low[:, None] // qGroupSize
   + group_low = k_low[:, None] >> 7
     group_high = group_low
   ```

   对非负 K 索引，右移 7 位可替代除以固定组长 128。这样可消去运行时除数，但两轮的独立增量分居 1× 两侧，未观察到稳定整核收益。

3. **显式复用已加载的 scale 和 zero。** 在共享组号的位移版上，增量 **1.0789× / 1.1054×**，累计 **1.8011× / 1.7994×**。

   ```diff
   - scale_high = tl.load(S + group_high * stride_sg + cols, mask=n_mask & (k_high[:, None] < K), other=1.0).to(tl.float32)
   - zero_high = tl.load(Z + group_high * stride_zg + cols, mask=n_mask & (k_high[:, None] < K), other=0.0).to(tl.float32)
   + scale_high = scale_low
   + zero_high = zero_low
   ```

   每个 16 元素 K 块都完整有效，低、高半字节读同一组参数。直接复用低半字节加载并提升到 FP32 的结果，消去高半字节额外的参数指针、掩码、加载和类型转换。此时每种参数的逻辑加载仍为 8×16。

4. **去掉量化参数加载中恒真的 K 掩码。** 在宽加载复用版上，增量 **1.1273× / 1.1332×**，累计 **2.0342× / 2.0402×**。

   ```diff
   - param_mask = n_mask & (k_low[:, None] < K)
   + param_mask = n_mask
     scale_low = tl.load(scale_ptrs, mask=param_mask, other=1.0)
     zero_low = tl.load(zero_ptrs, mask=param_mask, other=0.0)
   ```

   迭代起点 `k0` 为 16 的倍数，最后一块的 16 个位置全部小于 K。活动列仍由 N 掩码控制，去掉 K 的比较、广播和逐元素逻辑与后，8×16 参数块的每一行共用同一个列掩码。该改写只用于满足上述 K 对齐条件的输入。

5. **按整个 K 块计算一个标量组号。** 在仅保留 N 掩码的版本上，增量 **3.3964× / 2.9376×**，累计 **6.8895× / 6.0093×**。

   ```diff
   - g8 = k_low[:, None] >> 7
   + group = k0 >> 7
   + g8 = tl.full((8, 1), 0, tl.int32) + group
     scale_ptrs = S + g8 * stride_sg + cols
     zero_ptrs = Z + g8 * stride_zg + cols
   ```

   组边界为 128 的倍数，16 元素的对齐块不会跨组。显式给出一个组号后，编译器能识别 8 行地址重复。在 (32,1024,1024) 的 ttadapter 中，`DiscreteMemAccess` 标记由 2 处变为 0 处，`scf.for` 由 3 处变为 1 处；scale 和 zero 分别变成一次沿列连续的一维拷贝。这个变化出现在逻辑加载类型仍为 8×16 的版本。[七版实际 lowering](int4_steps_v2/lowering/index.json)

6. **显式将参数加载缩为 1×16 再广播。** 在标量组号基础上，增量 **1.0071× / 0.9925×**，累计 **6.9376× / 5.9664×**。

   ```diff
   - scale = tl.load(S + g8 * stride_sg + cols, mask=n_mask, other=1.0).to(tl.float32)
   - zero  = tl.load(Z + g8 * stride_zg + cols, mask=n_mask, other=0.0).to(tl.float32)
   + srow = tl.load(S + group * stride_sg + cols, mask=n_mask, other=0.0).to(tl.float32)
   + zrow = tl.load(Z + group * stride_zg + cols, mask=n_mask, other=0.0).to(tl.float32)
   + scale = tl.broadcast_to(srow, (8, 16))
   + zero  = tl.broadcast_to(zrow, (8, 16))
   ```

   `cols` 和 `n_mask` 为 1×16 行向量。最终版在 TTIR 中直接表达“一行读取，沿 K 复用”。无效列不写输出。其前一版已能在 lowering 中生成行拷贝，因而这次显式窄化的独立增量接近 1×。六步均保留高低半字节交错的 `tt.join`、FP32 点积累加和输出行列边界。

此前在相同四个 shape 上做过较粗的三步消融。下表为该次主测 / 独立复测（×）：“共享组索引”合并本轮第 1–2 步，“改为 1×16 加载”合并第 4–6 步。与上面的七版本交错计时分别归档。

| Shape | 共享组索引（第 1–2 步） | 共享 8×16 加载 | 改为 1×16 加载（第 4–6 步） | 原始 / 最终 |
|---|---:|---:|---:|---:|
| (1, 64, 128) | 1.287 / 1.268 | 1.242 / 1.239 | 1.959 / 1.970 | 3.133 / 3.104 |
| (1, 256, 128) | 1.809 / 1.840 | 1.010 / 0.987 | 5.849 / 5.811 | 10.633 / 10.568 |
| (17, 80, 256) | 1.916 / 1.937 | 1.011 / 0.996 | 4.087 / 4.104 | 7.911 / 7.900 |
| (32, 1024, 1024) | 1.596 / 1.630 | 1.130 / 1.100 | 3.023 / 3.091 | 5.467 / 5.507 |

旧三步消融在 (1,256,128) 上观察到的 5.849× / 5.811×，包含掩码、组号计算和加载宽度三处改动。独立 profiler 在 (4,1024,1024) 上比较共享索引版与最终版，AIV MTE2 活跃时间由 7572.53 降至 237.11 µs，Cube MAC 均为 6.93 µs，符合读取路径改善的解释。详细消融的四个点、两轮 A/A 均在 ±3% 内，各版本对照独立解包与 CPU 矩阵乘参考通过，输出与同轮基线也都相等。完整 30 点正式主测 / 复测中，第 1–2 步合计为 1.5274× / 1.5243×，其后各步合计为 3.6372× / 3.5767×，最终相对原始基线为 5.5601× / 5.4366×。[详细消融主测](int4_steps_v2/results/main/int4_gemm) · [详细消融复测](int4_steps_v2/results/repeat/int4_gemm) · [910C profiler](../../../../experiments/round3_selection/report.md)
