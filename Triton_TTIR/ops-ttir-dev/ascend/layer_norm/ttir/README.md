# LayerNorm 前向 TTIR 优化 · TTIR 索引

按总报告的 30 个性能形状排列。每一行链接到实际测量的文件，多个阶段按启动顺序列出。同一份 TTIR 可用于不同 grid 或编译选项，具体参数、二进制哈希和计时样本见对应的主测与复测记录。

| 序号 | Shape | 基线 | 最终候选 | 说明 | 原始测量 |
|---:|---|---|---|---|---|
| 0 | (4096, 1024) | [单阶段](group_00/baseline.ttir) | [单阶段](group_00/optimized.ttir) | 顶层代表 | [主测](../tmp/round3/results/ln_reuse/main/00.json) · [复测](../tmp/round3/results/ln_reuse/repeat/00.json) |
| 1 | (4096, 1536) | [单阶段](group_01/baseline.ttir) | [单阶段](group_01/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/01.json) · [复测](../tmp/round3/results/ln_reuse/repeat/01.json) |
| 2 | (4096, 2048) | [单阶段](group_02/baseline.ttir) | [单阶段](group_02/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/02.json) · [复测](../tmp/round3/results/ln_reuse/repeat/02.json) |
| 3 | (4096, 2560) | [单阶段](group_03/baseline.ttir) | [单阶段](group_03/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/03.json) · [复测](../tmp/round3/results/ln_reuse/repeat/03.json) |
| 4 | (4096, 3072) | [单阶段](group_04/baseline.ttir) | [单阶段](group_04/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/04.json) · [复测](../tmp/round3/results/ln_reuse/repeat/04.json) |
| 5 | (4096, 3584) | [单阶段](group_05/baseline.ttir) | [单阶段](group_05/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/05.json) · [复测](../tmp/round3/results/ln_reuse/repeat/05.json) |
| 6 | (4096, 4096) | [单阶段](group_06/baseline.ttir) | [单阶段](group_06/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/06.json) · [复测](../tmp/round3/results/ln_reuse/repeat/06.json) |
| 7 | (4096, 4608) | [单阶段](group_07/baseline.ttir) | [单阶段](group_07/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/07.json) · [复测](../tmp/round3/results/ln_reuse/repeat/07.json) |
| 8 | (4096, 5120) | [单阶段](group_08/baseline.ttir) | [单阶段](group_08/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/08.json) · [复测](../tmp/round3/results/ln_reuse/repeat/08.json) |
| 9 | (4096, 5632) | [单阶段](group_09/baseline.ttir) | [单阶段](group_09/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/09.json) · [复测](../tmp/round3/results/ln_reuse/repeat/09.json) |
| 10 | (4096, 6144) | [单阶段](group_10/baseline.ttir) | [单阶段](group_10/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/10.json) · [复测](../tmp/round3/results/ln_reuse/repeat/10.json) |
| 11 | (4096, 6656) | [单阶段](group_11/baseline.ttir) | [单阶段](group_11/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/11.json) · [复测](../tmp/round3/results/ln_reuse/repeat/11.json) |
| 12 | (4096, 7168) | [单阶段](group_12/baseline.ttir) | [单阶段](group_12/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/12.json) · [复测](../tmp/round3/results/ln_reuse/repeat/12.json) |
| 13 | (4096, 7680) | [单阶段](group_13/baseline.ttir) | [单阶段](group_13/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/13.json) · [复测](../tmp/round3/results/ln_reuse/repeat/13.json) |
| 14 | (4096, 8192) | [单阶段](group_14/baseline.ttir) | [单阶段](group_14/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/14.json) · [复测](../tmp/round3/results/ln_reuse/repeat/14.json) |
| 15 | (4096, 8704) | [单阶段](group_15/baseline.ttir) | [单阶段](group_15/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/15.json) · [复测](../tmp/round3/results/ln_reuse/repeat/15.json) |
| 16 | (4096, 9216) | [单阶段](group_16/baseline.ttir) | [单阶段](group_16/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/16.json) · [复测](../tmp/round3/results/ln_reuse/repeat/16.json) |
| 17 | (4096, 9728) | [单阶段](group_17/baseline.ttir) | [单阶段](group_17/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/17.json) · [复测](../tmp/round3/results/ln_reuse/repeat/17.json) |
| 18 | (4096, 10240) | [单阶段](group_18/baseline.ttir) | [单阶段](group_18/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/18.json) · [复测](../tmp/round3/results/ln_reuse/repeat/18.json) |
| 19 | (4096, 10752) | [单阶段](group_19/baseline.ttir) | [单阶段](group_19/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/19.json) · [复测](../tmp/round3/results/ln_reuse/repeat/19.json) |
| 20 | (4096, 11264) | [单阶段](group_20/baseline.ttir) | [单阶段](group_20/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/20.json) · [复测](../tmp/round3/results/ln_reuse/repeat/20.json) |
| 21 | (4096, 11776) | [单阶段](group_21/baseline.ttir) | [单阶段](group_21/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/21.json) · [复测](../tmp/round3/results/ln_reuse/repeat/21.json) |
| 22 | (4096, 12288) | [单阶段](group_22/baseline.ttir) | [单阶段](group_22/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/22.json) · [复测](../tmp/round3/results/ln_reuse/repeat/22.json) |
| 23 | (4096, 12800) | [单阶段](group_23/baseline.ttir) | [单阶段](group_23/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/23.json) · [复测](../tmp/round3/results/ln_reuse/repeat/23.json) |
| 24 | (4096, 13312) | [单阶段](group_24/baseline.ttir) | [单阶段](group_24/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/24.json) · [复测](../tmp/round3/results/ln_reuse/repeat/24.json) |
| 25 | (4096, 13824) | [单阶段](group_25/baseline.ttir) | [单阶段](group_25/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/25.json) · [复测](../tmp/round3/results/ln_reuse/repeat/25.json) |
| 26 | (4096, 14336) | [单阶段](group_26/baseline.ttir) | [单阶段](group_26/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/26.json) · [复测](../tmp/round3/results/ln_reuse/repeat/26.json) |
| 27 | (4096, 14848) | [单阶段](group_27/baseline.ttir) | [单阶段](group_27/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/27.json) · [复测](../tmp/round3/results/ln_reuse/repeat/27.json) |
| 28 | (4096, 15360) | [单阶段](group_28/baseline.ttir) | [单阶段](group_28/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/28.json) · [复测](../tmp/round3/results/ln_reuse/repeat/28.json) |
| 29 | (4096, 15872) | [单阶段](group_29/baseline.ttir) | [单阶段](group_29/optimized.ttir) | — | [主测](../tmp/round3/results/ln_reuse/main/29.json) · [复测](../tmp/round3/results/ln_reuse/repeat/29.json) |
