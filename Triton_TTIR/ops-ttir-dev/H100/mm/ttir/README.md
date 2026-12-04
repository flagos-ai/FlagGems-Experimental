# mm 分组 TTIR

31 个方阵（M=N=K）逐点 autotune 后选出 6 个配置族。每组目录的 `baseline.ttir` 与 `optimized.ttir` 使用原教程指针 ABI。`host_abi/` 子目录保存 host descriptor 实验的匹配基线、选定版本和报告候选。报告的 31 点性能表统一测量 host_pid，研究入口按族采用选择结果。顶层示例取自 1024³ 所在组的 host ABI。

| M=N=K | 配置族 | 原始基线 | 原 ABI 选定版 | 匹配 ABI 基线 | 匹配 ABI 选定版 | 报告候选 |
|---|---|---|---|---|---|---|
| 256 | bm32_bn64_bk32_g8_w2_s5 | [baseline](bm32_bn64_bk32_g8_w2_s5/baseline.ttir) | [baseline](bm32_bn64_bk32_g8_w2_s5/optimized.ttir) | [baseline](bm32_bn64_bk32_g8_w2_s5/host_abi/baseline.ttir) | [baseline](bm32_bn64_bk32_g8_w2_s5/host_abi/optimized.ttir) | [host_pid](bm32_bn64_bk32_g8_w2_s5/host_abi/host_pid.ttir) |
| 384, 512, 640 | bm128_bn32_bk64_g8_w4_s4 | [baseline](bm128_bn32_bk64_g8_w4_s4/baseline.ttir) | [r1_unsigned](bm128_bn32_bk64_g8_w4_s4/optimized.ttir) | [baseline](bm128_bn32_bk64_g8_w4_s4/host_abi/baseline.ttir) | [host_tma](bm128_bn32_bk64_g8_w4_s4/host_abi/optimized.ttir) | [host_pid](bm128_bn32_bk64_g8_w4_s4/host_abi/host_pid.ttir) |
| 768, 896, 1024, 1152, 1280, 1408 | bm64_bn128_bk64_g8_w4_s4 | [baseline](bm64_bn128_bk64_g8_w4_s4/baseline.ttir) | [baseline](bm64_bn128_bk64_g8_w4_s4/optimized.ttir) | [baseline](bm64_bn128_bk64_g8_w4_s4/host_abi/baseline.ttir) | [host_pid](bm64_bn128_bk64_g8_w4_s4/host_abi/optimized.ttir) | [host_pid](bm64_bn128_bk64_g8_w4_s4/host_abi/host_pid.ttir) |
| 1536, 1664, 1792, 1920, 2048, 2560, 2688, 2816, 2944, 3072, 3200, 3328, 3456, 3584, 3712, 3840, 3968, 4096 | bm128_bn256_bk64_g8_w8_s3 | [baseline](bm128_bn256_bk64_g8_w8_s3/baseline.ttir) | [baseline](bm128_bn256_bk64_g8_w8_s3/optimized.ttir) | [baseline](bm128_bn256_bk64_g8_w8_s3/host_abi/baseline.ttir) | [baseline](bm128_bn256_bk64_g8_w8_s3/host_abi/optimized.ttir) | [host_pid](bm128_bn256_bk64_g8_w8_s3/host_abi/host_pid.ttir) |
| 2176 | bm64_bn256_bk32_g8_w4_s4 | [baseline](bm64_bn256_bk32_g8_w4_s4/baseline.ttir) | [baseline](bm64_bn256_bk32_g8_w4_s4/optimized.ttir) | [baseline](bm64_bn256_bk32_g8_w4_s4/host_abi/baseline.ttir) | [baseline](bm64_bn256_bk32_g8_w4_s4/host_abi/optimized.ttir) | [host_pid](bm64_bn256_bk32_g8_w4_s4/host_abi/host_pid.ttir) |
| 2304, 2432 | bm128_bn128_bk32_g8_w4_s4 | [baseline](bm128_bn128_bk32_g8_w4_s4/baseline.ttir) | [baseline](bm128_bn128_bk32_g8_w4_s4/optimized.ttir) | [baseline](bm128_bn128_bk32_g8_w4_s4/host_abi/baseline.ttir) | [baseline](bm128_bn128_bk32_g8_w4_s4/host_abi/optimized.ttir) | [host_pid](bm128_bn128_bk32_g8_w4_s4/host_abi/host_pid.ttir) |

[autotune 的 16 份候选 TTIR](autotune_trials/)包含 11 份可加载的 IR 和 5 份超出共享内存限制的 IR。每个 shape 的 16 次尝试见[编译和加载记录](../tmp/results/runs/autotune_count_20261118T135029Z/configuration_inventory.json)。[早期单配置样本](../tmp/ir/baseline.ttir)单独归档。

冻结映射和选择记录：[baseline.json](../tmp/manifests/baseline.json) · [round1_selection.json](../tmp/results/round1_selection.json) · [inputs_v4.json](../tmp/host_allshape_v1/inputs_v4.json) · [selection.json](../tmp/host_allshape_v1/results/selection.json) · [autotune_ttir_report.md](../tmp/history/autotune_ttir_report.md)。
