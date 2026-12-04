# Attention 反向 dK／dV TTIR 优化

## TTIR 配置与复现

**[按 shape 查全部基线和优化 TTIR](ttir/README.md)**。32 个 shape 按 D 和 causal 分为 4 个基线组。

### 顶层代表样例

D=64，非因果 dK/dV；例如 (B,H,N,D)=(1,4,256,64)。D=128 和因果模式另有独立配置。

| 文件 | 冻结来源 | SHA256 |
|---|---|---|
| [original_triton.py](original_triton.py) | [frozen_source.py](tmp/scripts/frozen_source.py) | `bd0883431b1edcc572dc8605d971881c59466c8abef94dd78656dd6dc0a0075a` |
| [baseline.ttir](baseline.ttir) | [multiround/r6/ir/d64_c0/baseline.ttir](tmp/multiround/r6/ir/d64_c0/baseline.ttir) | `e960abc19050f47c9e9349fa64e6b8f01e35321956bc1fe8d99535308f56df47` |
| [optimized.ttir](optimized.ttir) | [multiround/r6/ir/d64_c0/optimized.ttir](tmp/multiround/r6/ir/d64_c0/optimized.ttir) | `a287ce9b82495cc8c0d99aa48d11878cea89a0b2eba1a6eede1afa99c27bd3b7` |

完整配置、阶段及选择依据见 [baseline_manifest.json](tmp/manifests/baseline_manifest.json)、[multiround/r6/selection.json](tmp/multiround/r6/selection.json)。
精度、计时与复现命令见[实验说明](tmp/history/README.md)。在 H100 目录用 `./replay.sh <原命令及参数>` 执行其中的历史命令。


来源：官方 Triton v3.7.0 融合 Attention 教程的反向 dK/dV 计算部分。基线每个 CTA 负责 128 个 key；LSE、delta 和预缩放 K 已提前准备，计时只包含 dK/dV kernel。

环境：官方Triton3.7.0，H100，SM固定1200MHz，FP16输入、FP32 dot累加，4 warps / 5 stages / 1 CTA。D64/128、因果/非因果共32点。预分配CUDA graph设备计时，不含分配、编译或CPU launch，配对计时与A/A检查通过。

**最终平均加速比：算术平均2.023846×，几何平均1.800224×。** 覆盖全部32个shape，A级性能证据。

时间为同一会话中各轮耗时的中位数，单位µs；加速比为同轮基线/优化时间比的中位数，不必恰好等于两列时间中位数之比。算术和几何平均均对各shape加速比等权计算。

| Shape (B, H, N, D, causal) | 基线时间（µs） | 优化时间（µs） | 加速比 |
|---|---:|---:|---:|
| (1, 4, 128, 64, False) | 8.2305 | 7.6634 | 1.074381× |
| (1, 4, 256, 64, False) | 12.6577 | 11.3008 | 1.119806× |
| (1, 4, 512, 64, False) | 21.2027 | 18.8040 | 1.127719× |
| (1, 4, 1024, 64, False) | 38.1736 | 33.3720 | 1.144257× |
| (1, 4, 2048, 64, False) | 71.9975 | 62.3710 | 1.154344× |
| (2, 8, 1024, 64, False) | 39.2838 | 34.4878 | 1.139278× |
| (2, 8, 2048, 64, False) | 104.5465 | 88.0692 | 1.186901× |
| (4, 8, 2048, 64, False) | 211.4904 | 178.8882 | 1.182173× |
| (1, 4, 128, 64, True) | 10.0043 | 9.5879 | 1.043453× |
| (1, 4, 256, 64, True) | 14.4513 | 13.4669 | 1.073117× |
| (1, 4, 512, 64, True) | 22.8165 | 20.7190 | 1.101167× |
| (1, 4, 1024, 64, True) | 39.6831 | 35.3504 | 1.122494× |
| (1, 4, 2048, 64, True) | 73.3063 | 64.5373 | 1.135894× |
| (2, 8, 1024, 64, True) | 40.2794 | 35.9212 | 1.121307× |
| (2, 8, 2048, 64, True) | 104.7504 | 88.9277 | 1.177947× |
| (4, 8, 2048, 64, True) | 169.2725 | 149.4685 | 1.131334× |
| (1, 4, 128, 128, False) | 32.0165 | 14.3091 | 2.236713× |
| (1, 4, 256, 128, False) | 54.5489 | 21.5005 | 2.536870× |
| (1, 4, 512, 128, False) | 99.4998 | 36.1075 | 2.756040× |
| (1, 4, 1024, 128, False) | 190.0809 | 65.0593 | 2.919835× |
| (1, 4, 2048, 128, False) | 372.3329 | 122.1583 | 3.047739× |
| (2, 8, 1024, 128, False) | 200.8607 | 66.8381 | 3.006818× |
| (2, 8, 2048, 128, False) | 765.5637 | 192.3594 | 3.978727× |
| (4, 8, 2048, 128, False) | 1513.3443 | 378.6085 | 3.995431× |
| (1, 4, 128, 128, True) | 41.6653 | 19.0833 | 2.185924× |
| (1, 4, 256, 128, True) | 63.2627 | 26.7287 | 2.366163× |
| (1, 4, 512, 128, True) | 105.7359 | 40.7155 | 2.596943× |
| (1, 4, 1024, 128, True) | 189.5082 | 69.9429 | 2.710013× |
| (1, 4, 2048, 128, True) | 362.6342 | 127.3940 | 2.846889× |
| (2, 8, 1024, 128, True) | 200.5728 | 70.4362 | 2.846594× |
| (2, 8, 2048, 128, True) | 641.7565 | 191.2063 | 3.355923× |
| (4, 8, 2048, 128, True) | 1041.3554 | 311.7012 | 3.340877× |

优化方法与性能提升：

1. **dV的cast/dot后移到dK之后（D64最终版）（D64全部16点）。** 增量1.126552×、累计1.126552×。

   ```diff
   - ppT = pT.to(tl.float16)
   - dv += tl.dot(ppT, do)
     dpT = tl.dot(v, tl.trans(do)).to(tl.float32)
     dsT = pT * (dpT - Di[None, :])
     dk += tl.dot(dsT.to(tl.float16), tl.trans(qT))
   + ppT = pT.to(tl.float16)
   + dv += tl.dot(ppT, do)
   ```

   延后概率的FP16副本及dV消费位置，调整dK/dV两条dot路径同时活跃的中间值和调度机会。两个梯度accumulator各自的累加顺序不变，收益来自整个编译结果；这里只对D64的16点成立，不能外推D128。

2. **每CTA串行处理两个64-key子块（D128非因果8点）。** 增量2.707942×、累计2.707942×。

   ```diff
   - # 一个CTA持有[128,D]的dK/dV状态
   - key_rows = start_key + tl.arange(0, 128)
   + for sub in range(2):
   +     key_rows = start_key + sub * 64 + tl.arange(0, 64)
   +     # 每次只计算、写出一个[64,D]子块
   ```

   将同一CTA的输出状态拆成两个64-key子块，缩小dK/dV累加器与中间概率块，缓解宽矩阵带来的寄存器/spill压力。原CTA数和输出归属不变，但Q/dO可能读取更多次，不能描述为免费减半计算量。

3. **再依据query坐标重算指针（D128非因果8点）。** 增量1.054566×、累计2.853300×。

   ```diff
   - q_ptrs += QUERY_BLOCK * stride_q
   - do_ptrs += QUERY_BLOCK * stride_do
   + q_ptrs = Q + base_q + query_rows[None, :] * stride_q
   + do_ptrs = DO + base_do + query_rows[:, None] * stride_do
   ```

   非因果组按当前query坐标重算指针，减少循环携带的地址状态，为后端布局和寄存器复用提供不同表达。重算本身增加部分整数运算，收益不能简单解释成地址指令更少，须由编译后的资源和完整kernel耗时确认。

4. **再后移dV（该组最终版）（D128非因果8点）。** 增量1.052222×、累计3.005164×。

   ```diff
   - ppT = pT.to(tl.float16)
   - dv += tl.dot(ppT, do)
     dk += tl.dot(dsT.to(tl.float16), tl.trans(qT))
   + ppT = pT.to(tl.float16)
   + dv += tl.dot(ppT, do)
   ```

   在64-key及指针重算已经存在的上下文中再后移dV，进一步调整两个dot路径的活跃中间值。这是D128非因果组的条件效应，不能与D64的收益相加或作为所有尺寸的统一收益。

5. **每CTA串行处理两个64-key子块（D128因果8点）。** 增量2.376310×、累计2.376310×。

   ```diff
   - key_rows = start_key + tl.arange(0, 128)
   + for sub in range(2):
   +     key_rows = start_key + sub * 64 + tl.arange(0, 64)
   +     # 保留因果mask，依次计算两个64-key子块
   ```

   因果组也缩窄输出累加状态，但必须保留query遍历和因果mask边界。减少同时活跃状态可能降低spill代价，同时仍付出重复读取Q/dO的成本，不能直接套用非因果组的加速比。

6. **再静态展开两个子块（D128因果8点）。** 增量1.110712×、累计2.639140×。

   ```diff
   - for sub in range(2):
   + for sub in tl.static_range(2):
         # 按sub计算子块偏移及因果遍历范围
   ```

   固定两个子块的偏移和边界在展开后对编译器可见，有机会简化控制与地址依赖并重新调度加载/dot。代码体积和活跃值也可能增加，实际效果是当前因果组的受控对照结果，不是静态展开总会加速。

7. **再后移dV（该组最终版）（D128因果8点）。** 增量1.043301×、累计2.753818×。

   ```diff
   - ppT = pT.to(tl.float16)
   - dv += tl.dot(ppT, do)
     dk += tl.dot(dsT.to(tl.float16), tl.trans(qT))
   + ppT = pT.to(tl.float16)
   + dv += tl.dot(ppT, do)
   ```

   在因果组的64-key与静态展开结构上再次调整dV消费顺序，保持各accumulator的数学累加顺序。64-key、展开和dV后移有交互，累计数字只针对标注的8点；全32点平均仍由前表单独计算。


条件收益不能相加。增量相对前一版本，累计相对原始基线，各项存在依赖和交互。

方法表各行明确标注适用子集；其累计加速是该子集相对原baseline，不能当作全32点收益。下表及最终算术/几何均值均覆盖全部32点。64-key与结构调整存在依赖，联合移除不冒充纯单项贡献。当前dK/dV保持基线逐位一致，另有小N CPU FP64数学参考；不含forward、K预缩放、delta准备或完整backward。

全部时间、加速比和方法收益使用同一组原始配对样本；冻结最终选择不变。新增中间消融未全部重跑sanitizer，最终版沿用已有通过记录。
