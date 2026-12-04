# layer_norm_backward_dx 分组 TTIR

每个 BLOCK 族各有一对 dX 的 TTIR，表中 BLOCK 来自主测记录。

| (M,N) | BLOCK | 基线 | 最终选择 |
|---|---|---|---|
| 4096 × 1024 | 1024 | [baseline](b1024/baseline.ttir) | [optimized](b1024/optimized.ttir) |
| 4096 × 1536 | 2048 | [baseline](b2048/baseline.ttir) | [optimized](b2048/optimized.ttir) |
| 4096 × 2048 | 2048 | [baseline](b2048/baseline.ttir) | [optimized](b2048/optimized.ttir) |
| 4096 × 2560 | 4096 | [baseline](b4096/baseline.ttir) | [optimized](b4096/optimized.ttir) |
| 4096 × 3072 | 4096 | [baseline](b4096/baseline.ttir) | [optimized](b4096/optimized.ttir) |
| 4096 × 3584 | 4096 | [baseline](b4096/baseline.ttir) | [optimized](b4096/optimized.ttir) |
| 4096 × 4096 | 4096 | [baseline](b4096/baseline.ttir) | [optimized](b4096/optimized.ttir) |
| 4096 × 4608 | 8192 | [baseline](b8192/baseline.ttir) | [optimized](b8192/optimized.ttir) |
| 4096 × 5120 | 8192 | [baseline](b8192/baseline.ttir) | [optimized](b8192/optimized.ttir) |
| 4096 × 5632 | 8192 | [baseline](b8192/baseline.ttir) | [optimized](b8192/optimized.ttir) |
| 4096 × 6144 | 8192 | [baseline](b8192/baseline.ttir) | [optimized](b8192/optimized.ttir) |
| 4096 × 6656 | 8192 | [baseline](b8192/baseline.ttir) | [optimized](b8192/optimized.ttir) |
| 4096 × 7168 | 8192 | [baseline](b8192/baseline.ttir) | [optimized](b8192/optimized.ttir) |
| 4096 × 7680 | 8192 | [baseline](b8192/baseline.ttir) | [optimized](b8192/optimized.ttir) |
| 4096 × 8192 | 8192 | [baseline](b8192/baseline.ttir) | [optimized](b8192/optimized.ttir) |
| 4096 × 8704 | 16384 | [baseline](b16384/baseline.ttir) | [optimized](b16384/optimized.ttir) |
| 4096 × 9216 | 16384 | [baseline](b16384/baseline.ttir) | [optimized](b16384/optimized.ttir) |
| 4096 × 9728 | 16384 | [baseline](b16384/baseline.ttir) | [optimized](b16384/optimized.ttir) |
| 4096 × 10240 | 16384 | [baseline](b16384/baseline.ttir) | [optimized](b16384/optimized.ttir) |
| 4096 × 10752 | 16384 | [baseline](b16384/baseline.ttir) | [optimized](b16384/optimized.ttir) |
| 4096 × 11264 | 16384 | [baseline](b16384/baseline.ttir) | [optimized](b16384/optimized.ttir) |
| 4096 × 11776 | 16384 | [baseline](b16384/baseline.ttir) | [optimized](b16384/optimized.ttir) |
| 4096 × 12288 | 16384 | [baseline](b16384/baseline.ttir) | [optimized](b16384/optimized.ttir) |
| 4096 × 12800 | 16384 | [baseline](b16384/baseline.ttir) | [optimized](b16384/optimized.ttir) |
| 4096 × 13312 | 16384 | [baseline](b16384/baseline.ttir) | [optimized](b16384/optimized.ttir) |
| 4096 × 13824 | 16384 | [baseline](b16384/baseline.ttir) | [optimized](b16384/optimized.ttir) |
| 4096 × 14336 | 16384 | [baseline](b16384/baseline.ttir) | [optimized](b16384/optimized.ttir) |
| 4096 × 14848 | 16384 | [baseline](b16384/baseline.ttir) | [optimized](b16384/optimized.ttir) |
| 4096 × 15360 | 16384 | [baseline](b16384/baseline.ttir) | [optimized](b16384/optimized.ttir) |
| 4096 × 15872 | 16384 | [baseline](b16384/baseline.ttir) | [optimized](b16384/optimized.ttir) |

冻结映射和选择记录：[selected_benchmark.json](../tmp/results/round4/selected_benchmark.json) · [selection_final.json](../tmp/results/round4/selection_final.json)。
