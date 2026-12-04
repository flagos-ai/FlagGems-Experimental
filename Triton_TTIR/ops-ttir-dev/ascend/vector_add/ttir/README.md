# Vector add TTIR 优化 · TTIR 索引

按总报告的 16 个性能形状排列。每一行链接到实际测量的文件，多个阶段按启动顺序列出。同一份 TTIR 可用于不同 grid 或编译选项，具体参数、二进制哈希和计时样本见对应的主测与复测记录。

| 序号 | Shape | 基线 | 最终候选 | 说明 | 原始测量 |
|---:|---|---|---|---|---|
| 0 | (4096,) | [单阶段](group_00/baseline.ttir) | [单阶段](group_00/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/v4_aligned/main/00.json) · [复测](../tmp/round4/results/v4_aligned/repeat/00.json) |
| 1 | (8192,) | [单阶段](group_00/baseline.ttir) | [单阶段](group_00/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/v4_aligned/main/01.json) · [复测](../tmp/round4/results/v4_aligned/repeat/01.json) |
| 2 | (16384,) | [单阶段](group_00/baseline.ttir) | [单阶段](group_00/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/v4_aligned/main/02.json) · [复测](../tmp/round4/results/v4_aligned/repeat/02.json) |
| 3 | (32768,) | [单阶段](group_00/baseline.ttir) | [单阶段](group_00/optimized.ttir) | 与前一版机器码相同 | [主测](../tmp/round4/results/v4_aligned/main/03.json) · [复测](../tmp/round4/results/v4_aligned/repeat/03.json) |
| 4 | (65536,) | [单阶段](group_04/baseline.ttir) | [单阶段](group_04/optimized.ttir) | — | [主测](../tmp/round4/results/v4_aligned/main/04.json) · [复测](../tmp/round4/results/v4_aligned/repeat/04.json) |
| 5 | (131072,) | [单阶段](group_05/baseline.ttir) | [单阶段](group_05/optimized.ttir) | — | [主测](../tmp/round4/results/v4_aligned/main/05.json) · [复测](../tmp/round4/results/v4_aligned/repeat/05.json) |
| 6 | (262144,) | [单阶段](group_06/baseline.ttir) | [单阶段](group_06/optimized.ttir) | 顶层代表 | [主测](../tmp/round4/results/v4_aligned/main/06.json) · [复测](../tmp/round4/results/v4_aligned/repeat/06.json) |
| 7 | (524288,) | [单阶段](group_07/baseline.ttir) | [单阶段](group_07/optimized.ttir) | — | [主测](../tmp/round4/results/v4_aligned/main/07.json) · [复测](../tmp/round4/results/v4_aligned/repeat/07.json) |
| 8 | (1048576,) | [单阶段](group_07/baseline.ttir) | [单阶段](group_07/optimized.ttir) | — | [主测](../tmp/round4/results/v4_aligned/main/08.json) · [复测](../tmp/round4/results/v4_aligned/repeat/08.json) |
| 9 | (2097152,) | [单阶段](group_07/baseline.ttir) | [单阶段](group_07/optimized.ttir) | — | [主测](../tmp/round4/results/v4_aligned/main/09.json) · [复测](../tmp/round4/results/v4_aligned/repeat/09.json) |
| 10 | (4194304,) | [单阶段](group_07/baseline.ttir) | [单阶段](group_07/optimized.ttir) | — | [主测](../tmp/round4/results/v4_aligned/main/10.json) · [复测](../tmp/round4/results/v4_aligned/repeat/10.json) |
| 11 | (8388608,) | [单阶段](group_07/baseline.ttir) | [单阶段](group_07/optimized.ttir) | — | [主测](../tmp/round4/results/v4_aligned/main/11.json) · [复测](../tmp/round4/results/v4_aligned/repeat/11.json) |
| 12 | (16777216,) | [单阶段](group_07/baseline.ttir) | [单阶段](group_07/optimized.ttir) | — | [主测](../tmp/round4/results/v4_aligned/main/12.json) · [复测](../tmp/round4/results/v4_aligned/repeat/12.json) |
| 13 | (33554432,) | [单阶段](group_07/baseline.ttir) | [单阶段](group_07/optimized.ttir) | — | [主测](../tmp/round4/results/v4_aligned/main/13.json) · [复测](../tmp/round4/results/v4_aligned/repeat/13.json) |
| 14 | (67108864,) | [单阶段](group_14/baseline.ttir) | [单阶段](group_14/optimized.ttir) | — | [主测](../tmp/round4/results/v4_aligned/main/14.json) · [复测](../tmp/round4/results/v4_aligned/repeat/14.json) |
| 15 | (134217728,) | [单阶段](group_14/baseline.ttir) | [单阶段](group_14/optimized.ttir) | — | [主测](../tmp/round4/results/v4_aligned/main/15.json) · [复测](../tmp/round4/results/v4_aligned/repeat/15.json) |
