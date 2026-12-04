# int4_gemm 分组 TTIR

冻结清单按 case 保存 30 对 TTIR。原有 7 个 shape 使用已测的 autotune 配置，其余扩展点使用预先指定的配置。不同 case 可以有相同文件内容。

| (M,N,K) | BM, BN, BK, warps, stages | 配置来源 | 基线 | 最终选择 |
|---|---|---|---|---|
| 1 × 64 × 128 | 16, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m1_n64_k128/baseline.ttir) | [optimized](m1_n64_k128/optimized.ttir) |
| 1 × 256 × 128 | 16, 64, 64, 4, 3 | 原始调优 | [baseline](m1_n256_k128/baseline.ttir) | [optimized](m1_n256_k128/optimized.ttir) |
| 1 × 1024 × 1024 | 16, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m1_n1024_k1024/baseline.ttir) | [optimized](m1_n1024_k1024/optimized.ttir) |
| 1 × 4096 × 4096 | 16, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m1_n4096_k4096/baseline.ttir) | [optimized](m1_n4096_k4096/optimized.ttir) |
| 2 × 256 × 256 | 16, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m2_n256_k256/baseline.ttir) | [optimized](m2_n256_k256/optimized.ttir) |
| 4 × 1024 × 1024 | 16, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m4_n1024_k1024/baseline.ttir) | [optimized](m4_n1024_k1024/optimized.ttir) |
| 8 × 4096 × 4096 | 16, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m8_n4096_k4096/baseline.ttir) | [optimized](m8_n4096_k4096/optimized.ttir) |
| 16 × 256 × 128 | 16, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m16_n256_k128/baseline.ttir) | [optimized](m16_n256_k128/optimized.ttir) |
| 16 × 1024 × 1024 | 16, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m16_n1024_k1024/baseline.ttir) | [optimized](m16_n1024_k1024/optimized.ttir) |
| 16 × 4096 × 4096 | 32, 64, 128, 4, 3 | 原始调优 | [baseline](m16_n4096_k4096/baseline.ttir) | [optimized](m16_n4096_k4096/optimized.ttir) |
| 16 × 11008 × 4096 | 16, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m16_n11008_k4096/baseline.ttir) | [optimized](m16_n11008_k4096/optimized.ttir) |
| 17 × 64 × 128 | 32, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m17_n64_k128/baseline.ttir) | [optimized](m17_n64_k128/optimized.ttir) |
| 17 × 80 × 256 | 16, 64, 64, 4, 3 | 原始调优 | [baseline](m17_n80_k256/baseline.ttir) | [optimized](m17_n80_k256/optimized.ttir) |
| 17 × 272 × 256 | 32, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m17_n272_k256/baseline.ttir) | [optimized](m17_n272_k256/optimized.ttir) |
| 31 × 1008 × 1024 | 32, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m31_n1008_k1024/baseline.ttir) | [optimized](m31_n1008_k1024/optimized.ttir) |
| 32 × 64 × 128 | 32, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m32_n64_k128/baseline.ttir) | [optimized](m32_n64_k128/optimized.ttir) |
| 32 × 1024 × 1024 | 16, 64, 64, 4, 3 | 原始调优 | [baseline](m32_n1024_k1024/baseline.ttir) | [optimized](m32_n1024_k1024/optimized.ttir) |
| 32 × 4096 × 4096 | 32, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m32_n4096_k4096/baseline.ttir) | [optimized](m32_n4096_k4096/optimized.ttir) |
| 33 × 1040 × 1152 | 32, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m33_n1040_k1152/baseline.ttir) | [optimized](m33_n1040_k1152/optimized.ttir) |
| 64 × 256 × 512 | 32, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m64_n256_k512/baseline.ttir) | [optimized](m64_n256_k512/optimized.ttir) |
| 64 × 1024 × 2048 | 32, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m64_n1024_k2048/baseline.ttir) | [optimized](m64_n1024_k2048/optimized.ttir) |
| 64 × 2048 × 4096 | 16, 64, 64, 4, 3 | 原始调优 | [baseline](m64_n2048_k4096/baseline.ttir) | [optimized](m64_n2048_k4096/optimized.ttir) |
| 64 × 2048 × 8192 | 32, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m64_n2048_k8192/baseline.ttir) | [optimized](m64_n2048_k8192/optimized.ttir) |
| 64 × 11008 × 4096 | 32, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m64_n11008_k4096/baseline.ttir) | [optimized](m64_n11008_k4096/optimized.ttir) |
| 127 × 4080 × 4096 | 32, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m127_n4080_k4096/baseline.ttir) | [optimized](m127_n4080_k4096/optimized.ttir) |
| 128 × 256 × 128 | 32, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m128_n256_k128/baseline.ttir) | [optimized](m128_n256_k128/optimized.ttir) |
| 128 × 1024 × 4096 | 32, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m128_n1024_k4096/baseline.ttir) | [optimized](m128_n1024_k4096/optimized.ttir) |
| 128 × 4096 × 4096 | 32, 64, 64, 4, 3 | 原始调优 | [baseline](m128_n4096_k4096/baseline.ttir) | [optimized](m128_n4096_k4096/optimized.ttir) |
| 128 × 11008 × 4096 | 32, 64, 64, 4, 3 | 原始调优 | [baseline](m128_n11008_k4096/baseline.ttir) | [optimized](m128_n11008_k4096/optimized.ttir) |
| 256 × 4096 × 4096 | 32, 64, 64, 4, 3 | 扩展固定配置 | [baseline](m256_n4096_k4096/baseline.ttir) | [optimized](m256_n4096_k4096/optimized.ttir) |

冻结映射和选择记录：[manifest.json](../tmp/multiround/r6/manifest.json) · [selection.json](../tmp/multiround/r6/selection.json)。
