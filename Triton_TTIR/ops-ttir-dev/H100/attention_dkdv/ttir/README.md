# attention_dkdv 分组 TTIR

dK/dV 按 head 维数 D 和 causal 标志分为 4 组。各行显示主测实际启动的组。

| (B,H,N,D,causal) | 配置族 | 基线 | 第六轮最终选择 |
|---|---|---|---|
| 1 × 4 × 128 × 64 × False | d64_c0 | [baseline](d64_c0/baseline.ttir) | [optimized](d64_c0/optimized.ttir) |
| 1 × 4 × 256 × 64 × False | d64_c0 | [baseline](d64_c0/baseline.ttir) | [optimized](d64_c0/optimized.ttir) |
| 1 × 4 × 512 × 64 × False | d64_c0 | [baseline](d64_c0/baseline.ttir) | [optimized](d64_c0/optimized.ttir) |
| 1 × 4 × 1024 × 64 × False | d64_c0 | [baseline](d64_c0/baseline.ttir) | [optimized](d64_c0/optimized.ttir) |
| 1 × 4 × 2048 × 64 × False | d64_c0 | [baseline](d64_c0/baseline.ttir) | [optimized](d64_c0/optimized.ttir) |
| 2 × 8 × 1024 × 64 × False | d64_c0 | [baseline](d64_c0/baseline.ttir) | [optimized](d64_c0/optimized.ttir) |
| 2 × 8 × 2048 × 64 × False | d64_c0 | [baseline](d64_c0/baseline.ttir) | [optimized](d64_c0/optimized.ttir) |
| 4 × 8 × 2048 × 64 × False | d64_c0 | [baseline](d64_c0/baseline.ttir) | [optimized](d64_c0/optimized.ttir) |
| 1 × 4 × 128 × 64 × True | d64_c1 | [baseline](d64_c1/baseline.ttir) | [optimized](d64_c1/optimized.ttir) |
| 1 × 4 × 256 × 64 × True | d64_c1 | [baseline](d64_c1/baseline.ttir) | [optimized](d64_c1/optimized.ttir) |
| 1 × 4 × 512 × 64 × True | d64_c1 | [baseline](d64_c1/baseline.ttir) | [optimized](d64_c1/optimized.ttir) |
| 1 × 4 × 1024 × 64 × True | d64_c1 | [baseline](d64_c1/baseline.ttir) | [optimized](d64_c1/optimized.ttir) |
| 1 × 4 × 2048 × 64 × True | d64_c1 | [baseline](d64_c1/baseline.ttir) | [optimized](d64_c1/optimized.ttir) |
| 2 × 8 × 1024 × 64 × True | d64_c1 | [baseline](d64_c1/baseline.ttir) | [optimized](d64_c1/optimized.ttir) |
| 2 × 8 × 2048 × 64 × True | d64_c1 | [baseline](d64_c1/baseline.ttir) | [optimized](d64_c1/optimized.ttir) |
| 4 × 8 × 2048 × 64 × True | d64_c1 | [baseline](d64_c1/baseline.ttir) | [optimized](d64_c1/optimized.ttir) |
| 1 × 4 × 128 × 128 × False | d128_c0 | [baseline](d128_c0/baseline.ttir) | [optimized](d128_c0/optimized.ttir) |
| 1 × 4 × 256 × 128 × False | d128_c0 | [baseline](d128_c0/baseline.ttir) | [optimized](d128_c0/optimized.ttir) |
| 1 × 4 × 512 × 128 × False | d128_c0 | [baseline](d128_c0/baseline.ttir) | [optimized](d128_c0/optimized.ttir) |
| 1 × 4 × 1024 × 128 × False | d128_c0 | [baseline](d128_c0/baseline.ttir) | [optimized](d128_c0/optimized.ttir) |
| 1 × 4 × 2048 × 128 × False | d128_c0 | [baseline](d128_c0/baseline.ttir) | [optimized](d128_c0/optimized.ttir) |
| 2 × 8 × 1024 × 128 × False | d128_c0 | [baseline](d128_c0/baseline.ttir) | [optimized](d128_c0/optimized.ttir) |
| 2 × 8 × 2048 × 128 × False | d128_c0 | [baseline](d128_c0/baseline.ttir) | [optimized](d128_c0/optimized.ttir) |
| 4 × 8 × 2048 × 128 × False | d128_c0 | [baseline](d128_c0/baseline.ttir) | [optimized](d128_c0/optimized.ttir) |
| 1 × 4 × 128 × 128 × True | d128_c1 | [baseline](d128_c1/baseline.ttir) | [optimized](d128_c1/optimized.ttir) |
| 1 × 4 × 256 × 128 × True | d128_c1 | [baseline](d128_c1/baseline.ttir) | [optimized](d128_c1/optimized.ttir) |
| 1 × 4 × 512 × 128 × True | d128_c1 | [baseline](d128_c1/baseline.ttir) | [optimized](d128_c1/optimized.ttir) |
| 1 × 4 × 1024 × 128 × True | d128_c1 | [baseline](d128_c1/baseline.ttir) | [optimized](d128_c1/optimized.ttir) |
| 1 × 4 × 2048 × 128 × True | d128_c1 | [baseline](d128_c1/baseline.ttir) | [optimized](d128_c1/optimized.ttir) |
| 2 × 8 × 1024 × 128 × True | d128_c1 | [baseline](d128_c1/baseline.ttir) | [optimized](d128_c1/optimized.ttir) |
| 2 × 8 × 2048 × 128 × True | d128_c1 | [baseline](d128_c1/baseline.ttir) | [optimized](d128_c1/optimized.ttir) |
| 4 × 8 × 2048 × 128 × True | d128_c1 | [baseline](d128_c1/baseline.ttir) | [optimized](d128_c1/optimized.ttir) |

冻结映射和选择记录：[benchmark.json](../tmp/results/ablation_v2/main/measurement/benchmark.json) · [baseline_manifest.json](../tmp/manifests/baseline_manifest.json) · [selection.json](../tmp/multiround/r6/selection.json)。
