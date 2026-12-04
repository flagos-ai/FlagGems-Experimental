以下五步在三个向量形状上同轮交错测量，分别为 `(1,16,1024)`、`(32,512,2048)`、`(4,1024,8192)`。每个数字均为这三点等权几何平均，依次列主测 / 独立复测。增量以紧邻的前一版为分子，累计始终以原始 910C 基线为分子。

1. **将行号与元素偏移缩为 i32。** 增量 **2.8550× / 2.8577×**，累计 **2.8550× / 2.8577×**。

   ```diff
   - row = tl.program_id(0).to(tl.int64)
   - col_block = tl.program_id(1).to(tl.int64)
   + row = tl.program_id(0).to(tl.int32)
   + col_block = tl.program_id(1).to(tl.int32)
     k_base = col_block * 1024
   ```

   这些 shape 的最大元素偏移在有符号 i32 范围内。TTIR 中的 `row*N*K`、列偏移和循环内地址加法因此使用较窄整数，也省去相应的扩展转换。收益强烈依赖形状。补测主测中 `(1,16,1024)` 单项为 12.144×，`(4,1024,8192)` 为 1.261×。完整 30 点归档的同一步是 2.0255× / 2.0302×。

2. **把 128×8 的列索引和累加器展平为 1024 个元素。** 在 i32 版上，增量 **1.8589× / 1.8596×**，累计 **5.3083× / 5.3143×**。

   ```diff
   - col = k_base + tl.arange(0, 128)[:, None]*8 + tl.arange(0, 8)[None, :]
   - acc = tl.full((128, 8), 0, tl.float32)
   + col = k_base + tl.arange(0, 1024)
   + acc = tl.full((1024,), 0, tl.float32)
     x = tl.load(X + row_base + n*K + col, col < K, other=0)
   ```

   读取的 1024 列相同，展平后只需一次连续范围和基址加法，消掉二维索引的乘法、广播与组合。本步仍使用动态 N、K 及尾列掩码，因而这项计时隔离了展平本身。

3. **按冻结 N、K 特化地址、循环边界和除数。** 在展平版上，增量 **0.9976× / 1.0002×**，累计 **5.2962× / 5.3165×**。

   ```diff
   - reduce_rows(X, Out, row, col, N, K)
   + if N == N_SPEC and K == K_SPEC:
   +     reduce_rows(X, Out, row, col, N_SPEC, K_SPEC)
   + else:
   +     reduce_rows(X, Out, row, col, N, K)
   ```

   `reduce_rows` 代表相同的逐行加载、累加、除 N 并写出。命中分支后编译器知道 N、K，便于折叠指针步长和循环边界。保留掩码的三点结果接近 1×，特化检查自身没有显示稳定加速。

4. **在完整列块上去掉读写掩码。** 在尺寸特化版上，增量 **1.0216× / 1.0185×**，累计 **5.4113× / 5.4143×**。

   ```diff
   - x = tl.load(p, col < K_SPEC, other=0)
   - tl.store(out_ptr, result, col < K_SPEC)
   + x = tl.load(p)                       # K_SPEC % 1024 == 0
   + tl.store(out_ptr, result)
   ```

   三个形状均由完整的 1024 列块覆盖，命中守卫时，每个 program 的所有列都有效，可以消除逐列范围比较及谓词读写。独立的尾部代表点 `(1,63,1025)` 仍带列掩码，展平加特化相对 i32 版为 1.3171× / 1.3248×。

5. **每次预读取四行，按原顺序累加。** 在去掩码的逐行版上，增量 **1.4663× / 1.4635×**，累计 **7.9344× / 7.9235×**。

   ```diff
   - for n in range(N_SPEC):
   -     acc += tl.load(p0 + n*K_SPEC).to(tl.float32)
   + for n in range(0, N_SPEC, 4):
   +     p = p0 + n*K_SPEC
   +     a, b = tl.load(p), tl.load(p + K_SPEC)
   +     c, d = tl.load(p + 2*K_SPEC), tl.load(p + 3*K_SPEC)
   +     acc = (((acc + a.to(tl.float32)) + b.to(tl.float32))
   +            + c.to(tl.float32)) + d.to(tl.float32)
   ```

   仅当 N≥4 且能被 4 整除时展开。循环步数减为四分之一，四条独立读取可以在串行加法前发出，代价是同时保留四行输入。专项三点中的 `(32,512,2048)` 此步为 1.641× / 1.634×。三点的 A/A 在两轮均落入 ±3%。

正式 30 点覆盖向量、内层及其他归约路径。最终版对 i32 版的几何增量为 **1.7462× / 1.7459×**，相对初始基线为 **3.5369× / 3.5441×**。18 个向量点相对 i32 版为 2.5368× / 2.5343×。早期专项中的内层控制点 `(32,8192,1)` 两次 A/A 约偏离 9%，换芯片再测仍为 1.107×。这些控制点不足以证明内层也从向量展开获益。[分步实测与 IR](../../../../experiments/report_ablation/reductions/method_step_results) · [三点复现脚本](../../../../experiments/report_ablation/reductions/method_steps.py)
