# var_mean TTIR 优化 · TTIR 索引

按总报告的 30 个性能形状排列。每一行链接到实际测量的文件，多个阶段按启动顺序列出。同一份 TTIR 可用于不同 grid 或编译选项，具体参数、二进制哈希和计时样本见对应的主测与复测记录。

| 序号 | Shape | 基线 | 最终候选 | 说明 | 原始测量 |
|---:|---|---|---|---|---|
| 0 | (1, 128) | [单阶段](group_00/baseline.ttir) | [单阶段](group_00/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/rows_group_v2/main/00.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/00.json) |
| 1 | (1, 512) | [单阶段](group_01/baseline.ttir) | [单阶段](group_01/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/rows_group_v2/main/01.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/01.json) |
| 2 | (1, 1040) | [单阶段](group_02/baseline.ttir) | [单阶段](group_02/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/rows_group_v2/main/02.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/02.json) |
| 3 | (1, 4096) | [单阶段](group_03/baseline.ttir) | [单阶段](group_03/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/rows_group_v2/main/03.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/03.json) |
| 4 | (1, 8192) | [单阶段](group_04/baseline.ttir) | [单阶段](group_04/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/rows_group_v2/main/04.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/04.json) |
| 5 | (1, 16384) | [单阶段](group_04/baseline.ttir) | [单阶段](group_04/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/rows_group_v2/main/05.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/05.json) |
| 6 | (17, 128) | [单阶段](group_06/baseline.ttir) | [单阶段](group_06/optimized.ttir) | 顶层代表 | [主测](../tmp/round4/results/rows_group_v2/main/06.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/06.json) |
| 7 | (17, 512) | [单阶段](group_07/baseline.ttir) | [单阶段](group_07/optimized.ttir) | — | [主测](../tmp/round4/results/rows_group_v2/main/07.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/07.json) |
| 8 | (17, 1040) | [单阶段](group_08/baseline.ttir) | [单阶段](group_08/optimized.ttir) | — | [主测](../tmp/round4/results/rows_group_v2/main/08.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/08.json) |
| 9 | (17, 4096) | [单阶段](group_03/baseline.ttir) | [单阶段](group_03/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/rows_group_v2/main/09.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/09.json) |
| 10 | (17, 8192) | [单阶段](group_04/baseline.ttir) | [单阶段](group_04/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/rows_group_v2/main/10.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/10.json) |
| 11 | (17, 16384) | [单阶段](group_04/baseline.ttir) | [单阶段](group_04/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/rows_group_v2/main/11.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/11.json) |
| 12 | (128, 128) | [单阶段](group_06/baseline.ttir) | [单阶段](group_06/optimized.ttir) | — | [主测](../tmp/round4/results/rows_group_v2/main/12.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/12.json) |
| 13 | (128, 512) | [单阶段](group_07/baseline.ttir) | [单阶段](group_07/optimized.ttir) | — | [主测](../tmp/round4/results/rows_group_v2/main/13.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/13.json) |
| 14 | (128, 1040) | [单阶段](group_08/baseline.ttir) | [单阶段](group_08/optimized.ttir) | — | [主测](../tmp/round4/results/rows_group_v2/main/14.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/14.json) |
| 15 | (128, 4096) | [单阶段](group_03/baseline.ttir) | [单阶段](group_03/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/rows_group_v2/main/15.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/15.json) |
| 16 | (128, 8192) | [单阶段](group_04/baseline.ttir) | [单阶段](group_04/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/rows_group_v2/main/16.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/16.json) |
| 17 | (128, 16384) | [单阶段](group_04/baseline.ttir) | [单阶段](group_04/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/rows_group_v2/main/17.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/17.json) |
| 18 | (1024, 128) | [单阶段](group_06/baseline.ttir) | [单阶段](group_06/optimized.ttir) | — | [主测](../tmp/round4/results/rows_group_v2/main/18.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/18.json) |
| 19 | (1024, 512) | [单阶段](group_07/baseline.ttir) | [单阶段](group_07/optimized.ttir) | — | [主测](../tmp/round4/results/rows_group_v2/main/19.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/19.json) |
| 20 | (1024, 1040) | [单阶段](group_08/baseline.ttir) | [单阶段](group_08/optimized.ttir) | — | [主测](../tmp/round4/results/rows_group_v2/main/20.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/20.json) |
| 21 | (1024, 4096) | [单阶段](group_03/baseline.ttir) | [单阶段](group_03/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/rows_group_v2/main/21.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/21.json) |
| 22 | (1024, 8192) | [单阶段](group_04/baseline.ttir) | [单阶段](group_04/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/rows_group_v2/main/22.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/22.json) |
| 23 | (1024, 16384) | [单阶段](group_04/baseline.ttir) | [单阶段](group_04/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/rows_group_v2/main/23.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/23.json) |
| 24 | (4096, 128) | [单阶段](group_06/baseline.ttir) | [单阶段](group_06/optimized.ttir) | — | [主测](../tmp/round4/results/rows_group_v2/main/24.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/24.json) |
| 25 | (4096, 512) | [单阶段](group_07/baseline.ttir) | [单阶段](group_07/optimized.ttir) | — | [主测](../tmp/round4/results/rows_group_v2/main/25.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/25.json) |
| 26 | (4096, 1040) | [单阶段](group_08/baseline.ttir) | [单阶段](group_08/optimized.ttir) | — | [主测](../tmp/round4/results/rows_group_v2/main/26.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/26.json) |
| 27 | (4096, 4096) | [单阶段](group_03/baseline.ttir) | [单阶段](group_03/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/rows_group_v2/main/27.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/27.json) |
| 28 | (4096, 8192) | [单阶段](group_04/baseline.ttir) | [单阶段](group_04/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/rows_group_v2/main/28.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/28.json) |
| 29 | (4096, 16384) | [单阶段](group_04/baseline.ttir) | [单阶段](group_04/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/rows_group_v2/main/29.json) · [复测](../tmp/round4/results/rows_group_v2/repeat/29.json) |
