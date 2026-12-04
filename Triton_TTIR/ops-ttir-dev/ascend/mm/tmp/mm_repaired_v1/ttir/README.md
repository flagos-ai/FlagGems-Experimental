# 修复后 MM TTIR 索引

顶层 baseline.ttir / optimized.ttir 均展示 shape 0 的修复后基线。额外候选未晋级；optimized.ttir 明确回退。每点配置、ABI、源码和文件路径哈希、全部配对样本保存在 results/main 和 results/repeat。

| Index | Shape | Baseline / 额外候选 |
|---|---|---|
| 0 | (256, 256, 256) | [baseline](d8eae886cac52f23b05f/baseline.ttir) · [unroll2_padded_v3](d8eae886cac52f23b05f/unroll2_padded_v3.ttir) |
| 1 | (384, 384, 384) | [baseline](730ef6a6ba6bd96e1f9c/baseline.ttir) · [unroll2_padded_v3](730ef6a6ba6bd96e1f9c/unroll2_padded_v3.ttir) |
| 2 | (512, 512, 512) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 3 | (640, 640, 640) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 4 | (768, 768, 768) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 5 | (896, 896, 896) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 6 | (1024, 1024, 1024) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 7 | (1152, 1152, 1152) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 8 | (1280, 1280, 1280) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 9 | (1408, 1408, 1408) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 10 | (1536, 1536, 1536) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 11 | (1664, 1664, 1664) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 12 | (1792, 1792, 1792) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 13 | (1920, 1920, 1920) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 14 | (2048, 2048, 2048) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 15 | (2176, 2176, 2176) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 16 | (2304, 2304, 2304) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 17 | (2432, 2432, 2432) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 18 | (2560, 2560, 2560) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 19 | (2688, 2688, 2688) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 20 | (2816, 2816, 2816) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 21 | (2944, 2944, 2944) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 22 | (3072, 3072, 3072) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 23 | (3200, 3200, 3200) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 24 | (3328, 3328, 3328) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 25 | (3456, 3456, 3456) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 26 | (3584, 3584, 3584) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 27 | (3712, 3712, 3712) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 28 | (3840, 3840, 3840) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 29 | (3968, 3968, 3968) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
| 30 | (4096, 4096, 4096) | [baseline](7278cdfc518a1acd03ea/baseline.ttir) · [unroll2_padded_v3](7278cdfc518a1acd03ea/unroll2_padded_v3.ttir) |
