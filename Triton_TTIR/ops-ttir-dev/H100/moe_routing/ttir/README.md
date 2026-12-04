# moe_routing 分组 TTIR

每次运行依次执行 stage1 和 stage2，主测的 30 个 shape 选用 4 warps。

| (tokens,experts) | 配置组 | stage1 基线 | stage1 最终 | stage2 基线 | stage2 最终 |
|---|---|---|---|---|---|
| 16 × 256 | e256_w4 | [baseline](e256_w4/s1/baseline.ttir) | [optimized](e256_w4/s1/optimized.ttir) | [baseline](e256_w4/s2/baseline.ttir) | [optimized](e256_w4/s2/optimized.ttir) |
| 32 × 256 | e256_w4 | [baseline](e256_w4/s1/baseline.ttir) | [optimized](e256_w4/s1/optimized.ttir) | [baseline](e256_w4/s2/baseline.ttir) | [optimized](e256_w4/s2/optimized.ttir) |
| 64 × 256 | e256_w4 | [baseline](e256_w4/s1/baseline.ttir) | [optimized](e256_w4/s1/optimized.ttir) | [baseline](e256_w4/s2/baseline.ttir) | [optimized](e256_w4/s2/optimized.ttir) |
| 128 × 256 | e256_w4 | [baseline](e256_w4/s1/baseline.ttir) | [optimized](e256_w4/s1/optimized.ttir) | [baseline](e256_w4/s2/baseline.ttir) | [optimized](e256_w4/s2/optimized.ttir) |
| 256 × 256 | e256_w4 | [baseline](e256_w4/s1/baseline.ttir) | [optimized](e256_w4/s1/optimized.ttir) | [baseline](e256_w4/s2/baseline.ttir) | [optimized](e256_w4/s2/optimized.ttir) |
| 384 × 256 | e256_w4 | [baseline](e256_w4/s1/baseline.ttir) | [optimized](e256_w4/s1/optimized.ttir) | [baseline](e256_w4/s2/baseline.ttir) | [optimized](e256_w4/s2/optimized.ttir) |
| 512 × 256 | e256_w4 | [baseline](e256_w4/s1/baseline.ttir) | [optimized](e256_w4/s1/optimized.ttir) | [baseline](e256_w4/s2/baseline.ttir) | [optimized](e256_w4/s2/optimized.ttir) |
| 768 × 256 | e256_w4 | [baseline](e256_w4/s1/baseline.ttir) | [optimized](e256_w4/s1/optimized.ttir) | [baseline](e256_w4/s2/baseline.ttir) | [optimized](e256_w4/s2/optimized.ttir) |
| 1024 × 256 | e256_w4 | [baseline](e256_w4/s1/baseline.ttir) | [optimized](e256_w4/s1/optimized.ttir) | [baseline](e256_w4/s2/baseline.ttir) | [optimized](e256_w4/s2/optimized.ttir) |
| 1536 × 256 | e256_w4 | [baseline](e256_w4/s1/baseline.ttir) | [optimized](e256_w4/s1/optimized.ttir) | [baseline](e256_w4/s2/baseline.ttir) | [optimized](e256_w4/s2/optimized.ttir) |
| 2048 × 256 | e256_w4 | [baseline](e256_w4/s1/baseline.ttir) | [optimized](e256_w4/s1/optimized.ttir) | [baseline](e256_w4/s2/baseline.ttir) | [optimized](e256_w4/s2/optimized.ttir) |
| 3072 × 256 | e256_w4 | [baseline](e256_w4/s1/baseline.ttir) | [optimized](e256_w4/s1/optimized.ttir) | [baseline](e256_w4/s2/baseline.ttir) | [optimized](e256_w4/s2/optimized.ttir) |
| 4096 × 256 | e256_w4 | [baseline](e256_w4/s1/baseline.ttir) | [optimized](e256_w4/s1/optimized.ttir) | [baseline](e256_w4/s2/baseline.ttir) | [optimized](e256_w4/s2/optimized.ttir) |
| 6144 × 256 | e256_w4 | [baseline](e256_w4/s1/baseline.ttir) | [optimized](e256_w4/s1/optimized.ttir) | [baseline](e256_w4/s2/baseline.ttir) | [optimized](e256_w4/s2/optimized.ttir) |
| 8192 × 256 | e256_w4 | [baseline](e256_w4/s1/baseline.ttir) | [optimized](e256_w4/s1/optimized.ttir) | [baseline](e256_w4/s2/baseline.ttir) | [optimized](e256_w4/s2/optimized.ttir) |
| 16 × 512 | e512_w4 | [baseline](e512_w4/s1/baseline.ttir) | [optimized](e512_w4/s1/optimized.ttir) | [baseline](e512_w4/s2/baseline.ttir) | [optimized](e512_w4/s2/optimized.ttir) |
| 32 × 512 | e512_w4 | [baseline](e512_w4/s1/baseline.ttir) | [optimized](e512_w4/s1/optimized.ttir) | [baseline](e512_w4/s2/baseline.ttir) | [optimized](e512_w4/s2/optimized.ttir) |
| 64 × 512 | e512_w4 | [baseline](e512_w4/s1/baseline.ttir) | [optimized](e512_w4/s1/optimized.ttir) | [baseline](e512_w4/s2/baseline.ttir) | [optimized](e512_w4/s2/optimized.ttir) |
| 128 × 512 | e512_w4 | [baseline](e512_w4/s1/baseline.ttir) | [optimized](e512_w4/s1/optimized.ttir) | [baseline](e512_w4/s2/baseline.ttir) | [optimized](e512_w4/s2/optimized.ttir) |
| 256 × 512 | e512_w4 | [baseline](e512_w4/s1/baseline.ttir) | [optimized](e512_w4/s1/optimized.ttir) | [baseline](e512_w4/s2/baseline.ttir) | [optimized](e512_w4/s2/optimized.ttir) |
| 384 × 512 | e512_w4 | [baseline](e512_w4/s1/baseline.ttir) | [optimized](e512_w4/s1/optimized.ttir) | [baseline](e512_w4/s2/baseline.ttir) | [optimized](e512_w4/s2/optimized.ttir) |
| 512 × 512 | e512_w4 | [baseline](e512_w4/s1/baseline.ttir) | [optimized](e512_w4/s1/optimized.ttir) | [baseline](e512_w4/s2/baseline.ttir) | [optimized](e512_w4/s2/optimized.ttir) |
| 768 × 512 | e512_w4 | [baseline](e512_w4/s1/baseline.ttir) | [optimized](e512_w4/s1/optimized.ttir) | [baseline](e512_w4/s2/baseline.ttir) | [optimized](e512_w4/s2/optimized.ttir) |
| 1024 × 512 | e512_w4 | [baseline](e512_w4/s1/baseline.ttir) | [optimized](e512_w4/s1/optimized.ttir) | [baseline](e512_w4/s2/baseline.ttir) | [optimized](e512_w4/s2/optimized.ttir) |
| 1536 × 512 | e512_w4 | [baseline](e512_w4/s1/baseline.ttir) | [optimized](e512_w4/s1/optimized.ttir) | [baseline](e512_w4/s2/baseline.ttir) | [optimized](e512_w4/s2/optimized.ttir) |
| 2048 × 512 | e512_w4 | [baseline](e512_w4/s1/baseline.ttir) | [optimized](e512_w4/s1/optimized.ttir) | [baseline](e512_w4/s2/baseline.ttir) | [optimized](e512_w4/s2/optimized.ttir) |
| 3072 × 512 | e512_w4 | [baseline](e512_w4/s1/baseline.ttir) | [optimized](e512_w4/s1/optimized.ttir) | [baseline](e512_w4/s2/baseline.ttir) | [optimized](e512_w4/s2/optimized.ttir) |
| 4096 × 512 | e512_w4 | [baseline](e512_w4/s1/baseline.ttir) | [optimized](e512_w4/s1/optimized.ttir) | [baseline](e512_w4/s2/baseline.ttir) | [optimized](e512_w4/s2/optimized.ttir) |
| 6144 × 512 | e512_w4 | [baseline](e512_w4/s1/baseline.ttir) | [optimized](e512_w4/s1/optimized.ttir) | [baseline](e512_w4/s2/baseline.ttir) | [optimized](e512_w4/s2/optimized.ttir) |
| 8192 × 512 | e512_w4 | [baseline](e512_w4/s1/baseline.ttir) | [optimized](e512_w4/s1/optimized.ttir) | [baseline](e512_w4/s2/baseline.ttir) | [optimized](e512_w4/s2/optimized.ttir) |

8 warps 也参与了早期调优。以下仅为候选基线，未入选最终 shape 映射：

- 256 experts：[stage1](trials/e256_w8/s1/baseline.ttir)、[stage2](trials/e256_w8/s2/baseline.ttir)

- 512 experts：[stage1](trials/e512_w8/s1/baseline.ttir)、[stage2](trials/e512_w8/s2/baseline.ttir)

冻结映射和选择记录：[manifest30.json](../tmp/multiround/r6/manifest30.json) · [manifest.json](../tmp/ablation_v1/manifest.json) · [selection.json](../tmp/multiround/r6/selection.json) · [baseline_tuning.json](../tmp/results/baseline_tuning.json)。
