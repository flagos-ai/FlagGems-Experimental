Sum 对外同时提供每块部分和 `Mid` 与最终标量 `Out`，下列每个版本都计完整输出序列。块宽 B 为不小于 √N 的最小二次幂。数字依次为主测 / 独立复测，累计均由同轮初始 910C 基线直接对照该步版本。

1. **将分块寻址缩为 i32。** 正式 30 点的增量 **1.0004× / 0.9991×**，累计 **1.0004× / 0.9991×**。

   ```diff
   - offset = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
   + offset = tl.program_id(0).to(tl.int32) * B + tl.arange(0, B)
     partial = tl.sum(tl.load(X + offset, offset < N, other=0), axis=0)
   ```

   最大输入有 67,108,864 个元素，i32 足以容纳这些偏移。对 29 个长度，第一级编译产物与原版不同，第二级的二进制均与原版相同。两个 kernel 仍须分别读取输入、写部分和、读部分和并写总和，30 点接近 1×。

2. **对完整块按尺寸特化并移除加载掩码。** 在 N=1024 的同轮两阶段对照中，相对 i32 版增量 **1.0071× / 1.0310×**，累计 **1.0067× / 1.0323×**。

   ```diff
   - x = tl.load(src + offset, offset < extent, other=0)
   + if extent == EXTENT_SPEC and EXTENT_SPEC % B_STAGE == 0:
   +     x = tl.load(src + offset)
   + else:
   +     x = tl.load(src + offset, offset < extent, other=0)
   ```

   第一级的 `extent` 为 N，第二级为实际部分和数。此例第一级有 32 块，每块 32 个元素，第二级恰好读完 32 个部分和。去掉恒真的尾部比较和谓词，另付出运行时尺寸检查。四个小输入 N=15、1024、4096、16384 上，整块特化相对 i32 版的几何增量为 0.9835× / 0.9847×，累计 0.9794× / 0.9917×，各长度收益不一致。

3. **单元素特例改为标量拷贝。** 这是与整块去掩码并列的长度分支。在 N=1 上，相对 i32 版增量 **1.0323× / 1.0438×**，累计 **1.0337× / 1.0489×**。

   ```diff
   - tl.store(dst, tl.sum(tl.load(src + tl.arange(0, 1)), axis=0))
   + tl.store(dst, tl.load(src))
   ```

   第一级从 X 写 Mid，第二级从 Mid 写 Out，两次都是一个 FP32 元素。标量拷贝免去长度为 1 的向量构造和归约，仍需两次启动。合并所有长度特例后，正式 30 点的两阶段特化版相对 i32 版为 1.0001× / 1.0002×，累计 1.0006× / 0.9993×。

4. **用一个 program 计算小输入的全部部分和。** 在上面的四个小输入上，相对两阶段特化版增量 **2.0139× / 1.9849×**，累计 **1.9718× / 1.9684×**。

   ```diff
   - partials[(num_blocks,)](X, Mid, N, B)            # 每个 program 写一个部分和
   + # 第一级改为 grid=(1,)，T=next_power_of_2(N)，G=T//B
   + idx = tl.arange(0, T)
   + x = tl.load(X + idx, idx < N, other=0)
   + part = tl.sum(tl.reshape(x, (G, B)), axis=1)
   + g = tl.arange(0, G)
   + tl.store(Mid + g, part, g < num_blocks)
     finish[(1,)](Mid, Out, num_blocks)
   ```

   N≤16384 时，在一个 tile 内重建与基线相同的 B 列分块，并一次写出所有合法的部分和。这样减少第一级的 program 数，但也限制并行度。N 为 15、1024、16384 时，该步增量分别为 1.199×、1.827×、3.025×（主测），这是同时保留第二次启动所测得的效果。

5. **把最终归约融合进第一个 kernel。** 同一批四个长度，相对“单 program 写 Mid，再启动第二级”的版本，增量 **1.5434× / 1.5340×**，累计 **3.0415× / 3.0208×**。

   ```diff
     tl.store(Mid + g, part, g < num_blocks)
   - # host 再启动 finish 读取 Mid、沿组号归约、写 Out
   + tl.store(Out, tl.sum(part, axis=0))
   ```

   部分和向量已在片上，可以直接继续归约。这省去一次 kernel 启动和一次对 Mid 的全局读取，公开的 Mid 写回仍计入耗时。N=15、1024、16384 的该步主测增量分别为 1.687×、1.611×、1.371×。另一次 Ascend Profiler 观察 N=1024，两阶段前版的两个 kernel 分别耗时 2.580、1.160 µs，单核双输出版为 1.760 µs。

正式 30 点中，15 个小输入采用一个 program 写出两个结果，对前一两阶段版的增量为 2.3731× / 2.3177×。15 个大输入沿用相同的两阶段机器码，实测比值 0.9978× / 0.9950×。包含这些控制点后，完整矩阵增量为 **1.5388× / 1.5186×**，累计为 **1.5369× / 1.5198×**。补测的大输入 N=65536 在复测中的 A/A 为 1.030007×，第三进程复核为 1.017×，相同执行序列配对为 1.007×。[分步样本](../../../../experiments/report_ablation/reductions/results) · [正式双输出计时](../../../../experiments/round4/results/sum_dual_output)
