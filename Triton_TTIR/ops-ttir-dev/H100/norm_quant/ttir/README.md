# norm_quant 分组 TTIR

每个目录对应冻结的 shape 配置组。warps 和启动配置在冻结清单中逐组记录。

| (rows,N) | 配置组 | kernel 基线 | kernel 最终选择 |
|---|---|---|---|
| 1 × 257 | m1_n257_w8 | [baseline](m1_n257_w8/baseline.ttir) | [optimized](m1_n257_w8/optimized.ttir) |
| 64 × 257 | m64_n257_w8 | [baseline](m64_n257_w8/baseline.ttir) | [optimized](m64_n257_w8/optimized.ttir) |
| 128 × 257 | m128_n257_w8 | [baseline](m128_n257_w8/baseline.ttir) | [optimized](m128_n257_w8/optimized.ttir) |
| 512 × 257 | m512_n257_w8 | [baseline](m512_n257_w8/baseline.ttir) | [optimized](m512_n257_w8/optimized.ttir) |
| 2048 × 257 | m2048_n257_w8 | [baseline](m2048_n257_w8/baseline.ttir) | [optimized](m2048_n257_w8/optimized.ttir) |
| 1 × 1024 | m1_n1024_w8 | [baseline](m1_n1024_w8/baseline.ttir) | [optimized](m1_n1024_w8/optimized.ttir) |
| 32 × 1024 | m32_n1024_w8 | [baseline](m32_n1024_w8/baseline.ttir) | [optimized](m32_n1024_w8/optimized.ttir) |
| 128 × 1024 | m128_n1024_w8 | [baseline](m128_n1024_w8/baseline.ttir) | [optimized](m128_n1024_w8/optimized.ttir) |
| 512 × 1024 | m512_n1024_w8 | [baseline](m512_n1024_w8/baseline.ttir) | [optimized](m512_n1024_w8/optimized.ttir) |
| 2048 × 1024 | m2048_n1024_w8 | [baseline](m2048_n1024_w8/baseline.ttir) | [optimized](m2048_n1024_w8/optimized.ttir) |
| 1 × 4096 | m1_n4096_w8 | [baseline](m1_n4096_w8/baseline.ttir) | [optimized](m1_n4096_w8/optimized.ttir) |
| 32 × 4096 | m32_n4096_w8 | [baseline](m32_n4096_w8/baseline.ttir) | [optimized](m32_n4096_w8/optimized.ttir) |
| 128 × 4096 | m128_n4096_w8 | [baseline](m128_n4096_w8/baseline.ttir) | [optimized](m128_n4096_w8/optimized.ttir) |
| 512 × 4096 | m512_n4096_w8 | [baseline](m512_n4096_w8/baseline.ttir) | [optimized](m512_n4096_w8/optimized.ttir) |
| 2048 × 4096 | m2048_n4096_w8 | [baseline](m2048_n4096_w8/baseline.ttir) | [optimized](m2048_n4096_w8/optimized.ttir) |
| 1 × 4097 | m1_n4097_w4 | [baseline](m1_n4097_w4/baseline.ttir) | [optimized](m1_n4097_w4/optimized.ttir) |
| 32 × 4097 | m32_n4097_w4 | [baseline](m32_n4097_w4/baseline.ttir) | [optimized](m32_n4097_w4/optimized.ttir) |
| 128 × 4097 | m128_n4097_w4 | [baseline](m128_n4097_w4/baseline.ttir) | [optimized](m128_n4097_w4/optimized.ttir) |
| 513 × 4097 | m513_n4097_w4 | [baseline](m513_n4097_w4/baseline.ttir) | [optimized](m513_n4097_w4/optimized.ttir) |
| 2048 × 4097 | m2048_n4097_w4 | [baseline](m2048_n4097_w4/baseline.ttir) | [optimized](m2048_n4097_w4/optimized.ttir) |
| 1 × 8192 | m1_n8192_w8 | [baseline](m1_n8192_w8/baseline.ttir) | [optimized](m1_n8192_w8/optimized.ttir) |
| 32 × 8192 | m32_n8192_w8 | [baseline](m32_n8192_w8/baseline.ttir) | [optimized](m32_n8192_w8/optimized.ttir) |
| 128 × 8192 | m128_n8192_w8 | [baseline](m128_n8192_w8/baseline.ttir) | [optimized](m128_n8192_w8/optimized.ttir) |
| 512 × 8192 | m512_n8192_w8 | [baseline](m512_n8192_w8/baseline.ttir) | [optimized](m512_n8192_w8/optimized.ttir) |
| 2048 × 8192 | m2048_n8192_w8 | [baseline](m2048_n8192_w8/baseline.ttir) | [optimized](m2048_n8192_w8/optimized.ttir) |
| 1 × 16384 | m1_n16384_w8 | [baseline](m1_n16384_w8/baseline.ttir) | [optimized](m1_n16384_w8/optimized.ttir) |
| 32 × 16384 | m32_n16384_w8 | [baseline](m32_n16384_w8/baseline.ttir) | [optimized](m32_n16384_w8/optimized.ttir) |
| 128 × 16384 | m128_n16384_w8 | [baseline](m128_n16384_w8/baseline.ttir) | [optimized](m128_n16384_w8/optimized.ttir) |
| 512 × 16384 | m512_n16384_w8 | [baseline](m512_n16384_w8/baseline.ttir) | [optimized](m512_n16384_w8/optimized.ttir) |
| 2048 × 16384 | m2048_n16384_w8 | [baseline](m2048_n16384_w8/baseline.ttir) | [optimized](m2048_n16384_w8/optimized.ttir) |

冻结映射和选择记录：[manifest.json](../tmp/ablation_v1/manifest.json) · [selection.json](../tmp/multiround/r6/selection.json)。
