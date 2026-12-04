# MM TTIR 优化

## TTIR 配置与复现

**[按 shape 查全部基线和优化 TTIR](ttir/README.md)**。31 个方阵 shape 通过 autotune 选出 6 个配置族，每组分别列出原教程和 host descriptor 实验的基线。

### 顶层代表样例

以 M=N=K=1024 所在配置族为例。源码是原教程；此处的 baseline 在原始 TTIR 上增加与候选匹配的 host descriptor ABI，优化采用该组实际选中的 host_pid。31 点表使用 host_pid 对照，部署研究入口另按族选择；racecheck 限制见下文。

| 文件 | 冻结来源 | SHA256 |
|---|---|---|
| [original_triton.py](original_triton.py) | [tutorial.py](tmp/scripts/tutorial.py) | `50ccd205e79d5275b8da09b3bc72cf86b0dc95bc2ef4531548509226b0fcc7b3` |
| [baseline.ttir](baseline.ttir) | [host_allshape_v1/ir/bm64_bn128_bk64_g8_w4_s4/baseline.ttir](tmp/host_allshape_v1/ir/bm64_bn128_bk64_g8_w4_s4/baseline.ttir) | `c04f7641371d9b35646121d3b9d7fb8e48b62bec92f6e987827c0e98e3378e42` |
| [optimized.ttir](optimized.ttir) | [host_allshape_v1/ir/bm64_bn128_bk64_g8_w4_s4/host_pid.ttir](tmp/host_allshape_v1/ir/bm64_bn128_bk64_g8_w4_s4/host_pid.ttir) | `d6bd9d4b3ef69e4e7936ecd1563ce1aecc46f265fefa66a3cbf9bf0e6c505113` |

完整配置、阶段及选择依据见 [baseline.json](tmp/manifests/baseline.json)、[host_allshape_v1/inputs_v4.json](tmp/host_allshape_v1/inputs_v4.json)、[host_allshape_v1/results/selection.json](tmp/host_allshape_v1/results/selection.json)、[host_allshape_v1/make_inputs.py](tmp/host_allshape_v1/make_inputs.py)。
精度、计时与复现命令见[实验说明](tmp/history/README.md)。在 H100 目录用 `./replay.sh <原命令及参数>` 执行其中的历史命令。


来源：官方Triton v3.7.0矩阵乘教程，逐shape autotune后冻结六组配置。改用host descriptor/TMA，匹配基线使用普通指针load/store但保留同一新host ABI。

环境：H100，FP16输入输出、FP32累加，GROUP_M=8、1 CTA，tile/warps/stages按冻结配置族。M=N=K=256…4096、步长128，共31点；准备好的descriptor/输出的CUDA graph设备时间，7轮20ms。预分配CUDA graph设备时间，不含分配、编译和CPU launch。

**最终平均加速比：算术平均1.051708×，几何平均1.049177×。** 共31个shape，B级证据。

时间是同一组配对样本各轮的中位数，单位µs；加速比为同轮基线/优化时间比的中位数。算术/几何平均按各shape加速比等权计算，未按耗时加权。

| Shape (M, N, K) | 基线时间（µs） | 优化时间（µs） | 加速比 |
|---|---:|---:|---:|
| (256, 256, 256) | 3.0172 | 3.8873 | 0.775624× |
| (384, 384, 384) | 3.4868 | 3.0259 | 1.147469× |
| (512, 512, 512) | 3.8922 | 3.3677 | 1.161059× |
| (640, 640, 640) | 4.5546 | 3.9523 | 1.152404× |
| (768, 768, 768) | 5.0084 | 4.4655 | 1.122532× |
| (896, 896, 896) | 5.6146 | 5.1222 | 1.094019× |
| (1024, 1024, 1024) | 6.0970 | 5.4832 | 1.116280× |
| (1152, 1152, 1152) | 10.1321 | 8.9225 | 1.136617× |
| (1280, 1280, 1280) | 10.7585 | 9.5924 | 1.123731× |
| (1408, 1408, 1408) | 12.1129 | 11.0147 | 1.087674× |
| (1536, 1536, 1536) | 17.9927 | 17.5663 | 1.024718× |
| (1664, 1664, 1664) | 20.5648 | 19.8002 | 1.038615× |
| (1792, 1792, 1792) | 22.3879 | 21.2778 | 1.037081× |
| (1920, 1920, 1920) | 25.5249 | 24.3148 | 1.048862× |
| (2048, 2048, 2048) | 27.6632 | 26.9663 | 1.033710×‡ |
| (2176, 2176, 2176) | 46.8155 | 47.7494 | 0.980442× |
| (2304, 2304, 2304) | 52.1007 | 46.1428 | 1.111843× |
| (2432, 2432, 2432) | 56.6937 | 55.4868 | 1.013308× |
| (2560, 2560, 2560) | 64.7942 | 61.8072 | 1.031408×‡ |
| (2688, 2688, 2688) | 71.0625 | 70.1735 | 1.015867×‡ |
| (2816, 2816, 2816) | 75.4141 | 74.1085 | 1.015975× |
| (2944, 2944, 2944) | 107.2161 | 104.2379 | 1.031432× |
| (3072, 3072, 3072) | 114.1936 | 111.2481 | 1.029901× |
| (3200, 3200, 3200) | 124.5286 | 119.9638 | 1.046541× |
| (3328, 3328, 3328) | 130.9704 | 127.2608 | 1.033430×‡ |
| (3456, 3456, 3456) | 141.8763 | 138.5429 | 1.051740× |
| (3584, 3584, 3584) | 148.0742 | 143.1355 | 1.037200×‡ |
| (3712, 3712, 3712) | 190.5795 | 185.8734 | 1.024896× |
| (3840, 3840, 3840) | 198.1631 | 194.9020 | 1.013125× |
| (3968, 3968, 3968) | 211.4958 | 205.3584 | 1.029886×‡ |
| (4096, 4096, 4096) | 221.1843 | 213.9583 | 1.035545×‡ |

优化方法与性能提升：

1. **以host TMA描述符搬运矩阵块。** 完整31点相对匹配基线的几何加速1.0449×。

   ```diff
   - a = tl.load(A + rows[:, None] * stride_am + ks[None, :] * stride_ak, mask_a, other=0)
   - b = tl.load(B + ks[:, None] * stride_bk + cols[None, :] * stride_bn, mask_b, other=0)
   + a = a_desc.load([pid_m * BM, k0])
   + b = b_desc.load([k0, pid_n * BN])
     acc = tl.dot(a, b, acc)
   - tl.store(C + output_offsets, acc.to(tl.float16), mask_c)
   + c_desc.store([pid_m * BM, pid_n * BN], acc.to(tl.float16))
   ```

   描述符在host提前准备，规则二维块搬运可由TMA相关硬件路径承担，减少逐元素地址和掩码构造，为Tensor Core计算供数。是否形成更好的流水仍取决于后端lowering和同步；当前设备计时不含描述符准备成本。racecheck仍有告警，所以不能把设备时间改善解释为已完成同步资格验收。

2. **简化分组PID到矩阵行块的映射。** 完整31点相对匹配基线的几何加速1.0492×。

   ```diff
   - pid_m = first_pid_m + (pid % num_pid_in_group) % group_size_m
   + pid_m = first_pid_m + pid % group_size_m
   ```

   在原固定分组映射的合法范围内，改写组内行号计算，给编译器简化整数取模及依赖链的机会。收益由整个编译结果决定，未证明某一条取模指令承担全部差异；两候选各自与基线配对，不能用两个整体均值相除作为独立确认的增量。

3. **按完整配置组采用或回退。** 384³…640³采用host TMA，768³…1408³采用host TMA+PID，其余保留基线。

   ```diff
   - # 将同一种TMA候选推广到全部配置组
   + # 按已冻结的配置组选择实现
   + selected = family_selection[family]
   + selected_kernel = kernels[selected]
   ```

   不同矩阵块配置对应不同的寄存器、共享内存与搬运/计算比例，一种优化不必适合所有组。本项是选择策略，不是新的设备指令优化；前表仍保留全部TMA+PID候选的负结果及计时无效标记。

‡表示固定计时修补后仍有控制无效，该表整体为B级研究观测，不能声称全部31点稳定收益。数值和memcheck通过；racecheck仍有72 warnings、0 errors，未获同步资格。不计descriptor准备的端到端成本，最终选择仍按已有配置组决定。
