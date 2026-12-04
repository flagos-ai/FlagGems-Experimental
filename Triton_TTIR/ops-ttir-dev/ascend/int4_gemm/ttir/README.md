# INT4 反量化融合 GEMM TTIR 优化 · TTIR 索引

按总报告的 30 个性能形状排列。每一行链接到实际测量的文件，多个阶段按启动顺序列出。同一份 TTIR 可用于不同 grid 或编译选项，具体参数、二进制哈希和计时样本见对应的主测与复测记录。

| 序号 | Shape | 基线 | 最终候选 | 说明 | 原始测量 |
|---:|---|---|---|---|---|
| 0 | (1, 64, 128) | [单阶段](group_00/baseline.ttir) | [单阶段](group_00/optimized.ttir) | 顶层代表 | [主测](../tmp/round3/results/h100_selection_v1/main/00.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/00.json) |
| 1 | (1, 256, 128) | [单阶段](group_00/baseline.ttir) | [单阶段](group_00/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/01.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/01.json) |
| 2 | (1, 1024, 1024) | [单阶段](group_02/baseline.ttir) | [单阶段](group_02/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/02.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/02.json) |
| 3 | (1, 4096, 4096) | [单阶段](group_03/baseline.ttir) | [单阶段](group_03/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/03.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/03.json) |
| 4 | (2, 256, 256) | [单阶段](group_04/baseline.ttir) | [单阶段](group_04/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/04.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/04.json) |
| 5 | (4, 1024, 1024) | [单阶段](group_04/baseline.ttir) | [单阶段](group_04/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/05.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/05.json) |
| 6 | (8, 4096, 4096) | [单阶段](group_06/baseline.ttir) | [单阶段](group_06/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/06.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/06.json) |
| 7 | (16, 256, 128) | [单阶段](group_07/baseline.ttir) | [单阶段](group_07/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/07.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/07.json) |
| 8 | (16, 1024, 1024) | [单阶段](group_08/baseline.ttir) | [单阶段](group_08/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/08.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/08.json) |
| 9 | (16, 4096, 4096) | [单阶段](group_09/baseline.ttir) | [单阶段](group_09/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/09.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/09.json) |
| 10 | (16, 11008, 4096) | [单阶段](group_09/baseline.ttir) | [单阶段](group_09/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/10.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/10.json) |
| 11 | (17, 64, 128) | [单阶段](group_11/baseline.ttir) | [单阶段](group_11/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/11.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/11.json) |
| 12 | (17, 80, 256) | [单阶段](group_04/baseline.ttir) | [单阶段](group_04/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/12.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/12.json) |
| 13 | (17, 272, 256) | [单阶段](group_04/baseline.ttir) | [单阶段](group_04/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/13.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/13.json) |
| 14 | (31, 1008, 1024) | [单阶段](group_04/baseline.ttir) | [单阶段](group_04/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/14.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/14.json) |
| 15 | (32, 64, 128) | [单阶段](group_07/baseline.ttir) | [单阶段](group_07/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/15.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/15.json) |
| 16 | (32, 1024, 1024) | [单阶段](group_08/baseline.ttir) | [单阶段](group_08/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/16.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/16.json) |
| 17 | (32, 4096, 4096) | [单阶段](group_09/baseline.ttir) | [单阶段](group_09/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/17.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/17.json) |
| 18 | (33, 1040, 1152) | [单阶段](group_04/baseline.ttir) | [单阶段](group_04/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/18.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/18.json) |
| 19 | (64, 256, 512) | [单阶段](group_08/baseline.ttir) | [单阶段](group_08/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/19.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/19.json) |
| 20 | (64, 1024, 2048) | [单阶段](group_09/baseline.ttir) | [单阶段](group_09/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/20.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/20.json) |
| 21 | (64, 2048, 4096) | [单阶段](group_09/baseline.ttir) | [单阶段](group_09/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/21.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/21.json) |
| 22 | (64, 2048, 8192) | [单阶段](group_09/baseline.ttir) | [单阶段](group_09/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/22.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/22.json) |
| 23 | (64, 11008, 4096) | [单阶段](group_09/baseline.ttir) | [单阶段](group_09/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/23.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/23.json) |
| 24 | (127, 4080, 4096) | [单阶段](group_06/baseline.ttir) | [单阶段](group_06/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/24.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/24.json) |
| 25 | (128, 256, 128) | [单阶段](group_07/baseline.ttir) | [单阶段](group_07/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/25.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/25.json) |
| 26 | (128, 1024, 4096) | [单阶段](group_09/baseline.ttir) | [单阶段](group_09/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/26.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/26.json) |
| 27 | (128, 4096, 4096) | [单阶段](group_09/baseline.ttir) | [单阶段](group_09/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/27.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/27.json) |
| 28 | (128, 11008, 4096) | [单阶段](group_09/baseline.ttir) | [单阶段](group_09/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/28.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/28.json) |
| 29 | (256, 4096, 4096) | [单阶段](group_09/baseline.ttir) | [单阶段](group_09/optimized.ttir) | — | [主测](../tmp/round3/results/h100_selection_v1/main/29.json) · [复测](../tmp/round3/results/h100_selection_v1/repeat/29.json) |
