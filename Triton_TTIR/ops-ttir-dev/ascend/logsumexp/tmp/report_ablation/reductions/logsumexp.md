LogSumExp 计算逐列的 `m + log(sum(exp(x-m)))`。四种布局共 30 个 shape，第一步统一缩窄寻址，随后按布局分别选择第 2、3、4 步或保留第一步。各分支的增量都以同一 i32 版为起点，累计都以同轮初始 910C 基线为起点。数字依次列主测 / 独立复测。

1. **把行、列和元素偏移缩为 i32。** 30 点增量 **0.9995× / 0.9975×**，累计 **0.9995× / 0.9975×**。

   ```diff
   - row = tl.program_id(0).to(tl.int64)
   - col_block = tl.program_id(1).to(tl.int64)
   + row = tl.program_id(0).to(tl.int32)
   + col_block = tl.program_id(1).to(tl.int32)
     offset = row*N*K + n*K + col_block*BK + k_lane  # 非内层分支
   ```

   固定矩阵的偏移满足 i32 范围，向量地址计算可以使用较窄整数。此步仍执行相同的 FP32 指数及归约，30 点没有显示稳定加速。

2. **短非内层分支缩窄 N 方向的 tile。** 实际切换的 4 个 shape 上，相对 i32 版增量 **3.0440× / 2.9414×**，累计 **3.0410× / 2.9414×**。

   ```diff
   - n = tl.arange(0, 2048)[:, None]
   + n = tl.arange(0, W)[:, None]     # 命中 N==N_SPEC，W=next_power_of_2(N_SPEC)
     x = tl.load(X + base + n*K + k, (n < N) & (k < K), other=-float("inf"))
     x = x.to(tl.float32)
     m = tl.max(x, axis=0)
   ```

   当实际 N=128 或 512 时，2048 宽 tile 的大量填充位置虽被读掩码剔除，TTIR 仍以大向量表达指数和归约。缩窄 tile 直接减少逻辑向量元素数。以 `(1,128,64)` 补测为例，2048→512 含守卫的增量为 3.0328× / 3.1032×，累计 3.0344× / 3.1029×。保持同一守卫再由 512→128，增量 1.8415× / 1.9579×，累计 5.5885× / 6.0747×。

3. **内层单 tile 先以 FP16 求最大值。** 此分支的 12 个 shape 上，相对 i32 版增量 **1.0176× / 1.0226×**，累计 **1.0161× / 1.0151×**。

   ```diff
   - x = tl.load(p, valid, other=-float("inf")).to(tl.float32)
   - m = tl.max(x, axis=0)
   + x16 = tl.load(p, valid, other=-float("inf"))
   + m = tl.max(x16, axis=0).to(tl.float32)
   + x = x16.to(tl.float32)
     z = tl.sum(tl.exp(x - m), axis=0)
   ```

   最大值是输入中已有的 FP16 值，先在输入精度做比较，可把最大值归约的操作数由 FP32 缩成 FP16。指数、求和、对数仍用 FP32。`(1024,128,1)` 的补测增量仅 1.0037× / 1.0027×，累计 1.0119× / 1.0027×，单点改善比这一组的平均值小。

4. **在选中的流式布局中，拆成最大值扫描和指数求和扫描。** 此分支的 7 个 shape 上，相对 i32 在线版增量 **1.4267× / 1.4215×**，累计 **1.4290× / 1.4248×**。

   ```diff
   - for tile in row_tiles:
   -     new_m = tl.maximum(m, x)
   -     z = tl.where(new_m == -float("inf"), z, z*tl.exp(m-new_m) + tl.exp(x-new_m))
   -     m = new_m
   + for tile in row_tiles:
   +     lane_max = tl.maximum(lane_max, load(tile))
   + row_max = tl.max(lane_max, axis=axis)
   + for tile in row_tiles:
   +     z_lane += tl.exp(load(tile).to(tl.float32) - row_max)
   + z = tl.sum(z_lane, axis=axis)
   + out = tl.where(row_max == -float("inf"), row_max, row_max + tl.log(z))
   ```

   两遍法多读一次输入，但第二遍只对固定最大值计算一个指数，解除在线更新中 `z` 对上一个最大值和缩放因子的依赖。对 `(1024,32768,1)`，补测增量 1.4370× / 1.4397×，累计 1.4405× / 1.4429×。同一点尝试在线单指数更新和尺寸守卫，仅 0.9575× / 0.9581×，累计 0.9599× / 0.9602×，未纳入最终版。

   跨步同时处理多列时，重复读取一整块二维输入可能更贵。对 `(16,8192,64)` 强制两遍扫描，相对在线版只有 0.5355× / 0.5349×，累计 0.5356× / 0.5342×。`(256,8192,64)` 的相同尝试有 1.2246× / 1.2232× 增量，累计 1.2226× / 1.2209×。最终按已测布局统一保留多列在线版本，也因此放弃后一个点的改善。

正式 30 点包含另 7 个与 i32 前版机器码相同的控制点。全部分派相对 i32 版的增量为 **1.2690× / 1.2643×**，对初始基线的累计为 **1.2682× / 1.2612×**。早期在多种布局上统一使用单指数／半精度最大值与尺寸守卫的版本，在 3 个形状超出 UB 容量，仅得到 27 点的计时。[最终 30 点样本](../../../../experiments/round3/results/lse_dispatch_v3) · [宽度中间版与布局对照](../../../../experiments/report_ablation/reductions/results)
