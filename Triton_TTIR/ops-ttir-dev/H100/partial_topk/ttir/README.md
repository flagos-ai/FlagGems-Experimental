# partial_topk 分组 TTIR

每个目录对应冻结的 shape 配置组。完整算子按 local → merge 顺序执行。

| (rows,N,K) | 配置组 | local 基线 | local 最终选择 | merge 基线 | merge 最终选择 |
|---|---|---|---|---|---|
| 1 × 65536 × 8 | m1_n65536_k8 | [baseline](m1_n65536_k8/local/baseline.ttir) | [optimized](m1_n65536_k8/local/optimized.ttir) | [baseline](m1_n65536_k8/merge/baseline.ttir) | [optimized](m1_n65536_k8/merge/optimized.ttir) |
| 4 × 65536 × 8 | m4_n65536_k8 | [baseline](m4_n65536_k8/local/baseline.ttir) | [optimized](m4_n65536_k8/local/optimized.ttir) | [baseline](m4_n65536_k8/merge/baseline.ttir) | [optimized](m4_n65536_k8/merge/optimized.ttir) |
| 16 × 65536 × 8 | m16_n65536_k8 | [baseline](m16_n65536_k8/local/baseline.ttir) | [optimized](m16_n65536_k8/local/optimized.ttir) | [baseline](m16_n65536_k8/merge/baseline.ttir) | [optimized](m16_n65536_k8/merge/optimized.ttir) |
| 64 × 65536 × 8 | m64_n65536_k8 | [baseline](m64_n65536_k8/local/baseline.ttir) | [optimized](m64_n65536_k8/local/optimized.ttir) | [baseline](m64_n65536_k8/merge/baseline.ttir) | [optimized](m64_n65536_k8/merge/optimized.ttir) |
| 128 × 65536 × 8 | m128_n65536_k8 | [baseline](m128_n65536_k8/local/baseline.ttir) | [optimized](m128_n65536_k8/local/optimized.ttir) | [baseline](m128_n65536_k8/merge/baseline.ttir) | [optimized](m128_n65536_k8/merge/optimized.ttir) |
| 1 × 65537 × 8 | m1_n65537_k8 | [baseline](m1_n65537_k8/local/baseline.ttir) | [optimized](m1_n65537_k8/local/optimized.ttir) | [baseline](m1_n65537_k8/merge/baseline.ttir) | [optimized](m1_n65537_k8/merge/optimized.ttir) |
| 4 × 65537 × 8 | m4_n65537_k8 | [baseline](m4_n65537_k8/local/baseline.ttir) | [optimized](m4_n65537_k8/local/optimized.ttir) | [baseline](m4_n65537_k8/merge/baseline.ttir) | [optimized](m4_n65537_k8/merge/optimized.ttir) |
| 16 × 65537 × 8 | m16_n65537_k8 | [baseline](m16_n65537_k8/local/baseline.ttir) | [optimized](m16_n65537_k8/local/optimized.ttir) | [baseline](m16_n65537_k8/merge/baseline.ttir) | [optimized](m16_n65537_k8/merge/optimized.ttir) |
| 64 × 65537 × 8 | m64_n65537_k8 | [baseline](m64_n65537_k8/local/baseline.ttir) | [optimized](m64_n65537_k8/local/optimized.ttir) | [baseline](m64_n65537_k8/merge/baseline.ttir) | [optimized](m64_n65537_k8/merge/optimized.ttir) |
| 128 × 65537 × 8 | m128_n65537_k8 | [baseline](m128_n65537_k8/local/baseline.ttir) | [optimized](m128_n65537_k8/local/optimized.ttir) | [baseline](m128_n65537_k8/merge/baseline.ttir) | [optimized](m128_n65537_k8/merge/optimized.ttir) |
| 1 × 131072 × 8 | m1_n131072_k8 | [baseline](m1_n131072_k8/local/baseline.ttir) | [optimized](m1_n131072_k8/local/optimized.ttir) | [baseline](m1_n131072_k8/merge/baseline.ttir) | [optimized](m1_n131072_k8/merge/optimized.ttir) |
| 4 × 131072 × 8 | m4_n131072_k8 | [baseline](m4_n131072_k8/local/baseline.ttir) | [optimized](m4_n131072_k8/local/optimized.ttir) | [baseline](m4_n131072_k8/merge/baseline.ttir) | [optimized](m4_n131072_k8/merge/optimized.ttir) |
| 16 × 131072 × 8 | m16_n131072_k8 | [baseline](m16_n131072_k8/local/baseline.ttir) | [optimized](m16_n131072_k8/local/optimized.ttir) | [baseline](m16_n131072_k8/merge/baseline.ttir) | [optimized](m16_n131072_k8/merge/optimized.ttir) |
| 64 × 131072 × 8 | m64_n131072_k8 | [baseline](m64_n131072_k8/local/baseline.ttir) | [optimized](m64_n131072_k8/local/optimized.ttir) | [baseline](m64_n131072_k8/merge/baseline.ttir) | [optimized](m64_n131072_k8/merge/optimized.ttir) |
| 128 × 131072 × 8 | m128_n131072_k8 | [baseline](m128_n131072_k8/local/baseline.ttir) | [optimized](m128_n131072_k8/local/optimized.ttir) | [baseline](m128_n131072_k8/merge/baseline.ttir) | [optimized](m128_n131072_k8/merge/optimized.ttir) |
| 1 × 262144 × 8 | m1_n262144_k8 | [baseline](m1_n262144_k8/local/baseline.ttir) | [optimized](m1_n262144_k8/local/optimized.ttir) | [baseline](m1_n262144_k8/merge/baseline.ttir) | [optimized](m1_n262144_k8/merge/optimized.ttir) |
| 4 × 262144 × 8 | m4_n262144_k8 | [baseline](m4_n262144_k8/local/baseline.ttir) | [optimized](m4_n262144_k8/local/optimized.ttir) | [baseline](m4_n262144_k8/merge/baseline.ttir) | [optimized](m4_n262144_k8/merge/optimized.ttir) |
| 16 × 262144 × 8 | m16_n262144_k8 | [baseline](m16_n262144_k8/local/baseline.ttir) | [optimized](m16_n262144_k8/local/optimized.ttir) | [baseline](m16_n262144_k8/merge/baseline.ttir) | [optimized](m16_n262144_k8/merge/optimized.ttir) |
| 64 × 262144 × 8 | m64_n262144_k8 | [baseline](m64_n262144_k8/local/baseline.ttir) | [optimized](m64_n262144_k8/local/optimized.ttir) | [baseline](m64_n262144_k8/merge/baseline.ttir) | [optimized](m64_n262144_k8/merge/optimized.ttir) |
| 128 × 262144 × 8 | m128_n262144_k8 | [baseline](m128_n262144_k8/local/baseline.ttir) | [optimized](m128_n262144_k8/local/optimized.ttir) | [baseline](m128_n262144_k8/merge/baseline.ttir) | [optimized](m128_n262144_k8/merge/optimized.ttir) |
| 1 × 262144 × 16 | m1_n262144_k16 | [baseline](m1_n262144_k16/local/baseline.ttir) | [optimized](m1_n262144_k16/local/optimized.ttir) | [baseline](m1_n262144_k16/merge/baseline.ttir) | [optimized](m1_n262144_k16/merge/optimized.ttir) |
| 4 × 262144 × 16 | m4_n262144_k16 | [baseline](m4_n262144_k16/local/baseline.ttir) | [optimized](m4_n262144_k16/local/optimized.ttir) | [baseline](m4_n262144_k16/merge/baseline.ttir) | [optimized](m4_n262144_k16/merge/optimized.ttir) |
| 16 × 262144 × 16 | m16_n262144_k16 | [baseline](m16_n262144_k16/local/baseline.ttir) | [optimized](m16_n262144_k16/local/optimized.ttir) | [baseline](m16_n262144_k16/merge/baseline.ttir) | [optimized](m16_n262144_k16/merge/optimized.ttir) |
| 64 × 262144 × 16 | m64_n262144_k16 | [baseline](m64_n262144_k16/local/baseline.ttir) | [optimized](m64_n262144_k16/local/optimized.ttir) | [baseline](m64_n262144_k16/merge/baseline.ttir) | [optimized](m64_n262144_k16/merge/optimized.ttir) |
| 128 × 262144 × 16 | m128_n262144_k16 | [baseline](m128_n262144_k16/local/baseline.ttir) | [optimized](m128_n262144_k16/local/optimized.ttir) | [baseline](m128_n262144_k16/merge/baseline.ttir) | [optimized](m128_n262144_k16/merge/optimized.ttir) |
| 1 × 1048576 × 8 | m1_n1048576_k8 | [baseline](m1_n1048576_k8/local/baseline.ttir) | [optimized](m1_n1048576_k8/local/optimized.ttir) | [baseline](m1_n1048576_k8/merge/baseline.ttir) | [optimized](m1_n1048576_k8/merge/optimized.ttir) |
| 4 × 1048576 × 8 | m4_n1048576_k8 | [baseline](m4_n1048576_k8/local/baseline.ttir) | [optimized](m4_n1048576_k8/local/optimized.ttir) | [baseline](m4_n1048576_k8/merge/baseline.ttir) | [optimized](m4_n1048576_k8/merge/optimized.ttir) |
| 16 × 1048576 × 8 | m16_n1048576_k8 | [baseline](m16_n1048576_k8/local/baseline.ttir) | [optimized](m16_n1048576_k8/local/optimized.ttir) | [baseline](m16_n1048576_k8/merge/baseline.ttir) | [optimized](m16_n1048576_k8/merge/optimized.ttir) |
| 64 × 1048576 × 8 | m64_n1048576_k8 | [baseline](m64_n1048576_k8/local/baseline.ttir) | [optimized](m64_n1048576_k8/local/optimized.ttir) | [baseline](m64_n1048576_k8/merge/baseline.ttir) | [optimized](m64_n1048576_k8/merge/optimized.ttir) |
| 128 × 1048576 × 8 | m128_n1048576_k8 | [baseline](m128_n1048576_k8/local/baseline.ttir) | [optimized](m128_n1048576_k8/local/optimized.ttir) | [baseline](m128_n1048576_k8/merge/baseline.ttir) | [optimized](m128_n1048576_k8/merge/optimized.ttir) |

冻结映射和选择记录：[manifest.json](../tmp/ablation_v1/manifest.json) · [selection.json](../tmp/multiround/r6/selection.json)。
