# mean 分组 TTIR

每个目录对应冻结清单的一组 shape 特化与启发式参数。同组 shape 共享基线和最终选择；标记为边界的行只用于验证。

| (M,N,K) | 用途 | 配置族 | 编译期参数 | 基线 | 最终选择 |
|---|---|---|---|---|---|
| 1 × 1 × 1024 | 性能 | g_a54ce0ccd69a | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_a54ce0ccd69a/baseline.ttir) | [optimized](g_a54ce0ccd69a/optimized.ttir) |
| 1 × 16 × 1 | 性能 | g_6a2b514a0d28 | TILE_N=16, ONE_TILE_PER_CTA=True | [baseline](g_6a2b514a0d28/baseline.ttir) | [optimized](g_6a2b514a0d28/optimized.ttir) |
| 1 × 16 × 16 | 性能 | g_680de844e7e9 | TILE_K=1, TILE_N=64, ONE_TILE_PER_CTA=True | [baseline](g_680de844e7e9/baseline.ttir) | [optimized](g_680de844e7e9/optimized.ttir) |
| 1 × 16 × 1024 | 性能 | g_cb65eb6965c4 | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_cb65eb6965c4/baseline.ttir) | [optimized](g_cb65eb6965c4/optimized.ttir) |
| 1 × 63 × 1025 | 性能 | g_9c749d272234 | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_9c749d272234/baseline.ttir) | [optimized](g_9c749d272234/optimized.ttir) |
| 1 × 64 × 1024 | 性能 | g_cb65eb6965c4 | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_cb65eb6965c4/baseline.ttir) | [optimized](g_cb65eb6965c4/optimized.ttir) |
| 1 × 256 × 1024 | 性能 | g_cb65eb6965c4 | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_cb65eb6965c4/baseline.ttir) | [optimized](g_cb65eb6965c4/optimized.ttir) |
| 1 × 256 × 32768 | 性能 | g_cb65eb6965c4 | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_cb65eb6965c4/baseline.ttir) | [optimized](g_cb65eb6965c4/optimized.ttir) |
| 1 × 512 × 8192 | 性能 | g_cb65eb6965c4 | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_cb65eb6965c4/baseline.ttir) | [optimized](g_cb65eb6965c4/optimized.ttir) |
| 1 × 1024 × 1024 | 性能 | g_cb65eb6965c4 | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_cb65eb6965c4/baseline.ttir) | [optimized](g_cb65eb6965c4/optimized.ttir) |
| 1 × 1024 × 4096 | 性能 | g_cb65eb6965c4 | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_cb65eb6965c4/baseline.ttir) | [optimized](g_cb65eb6965c4/optimized.ttir) |
| 3 × 1 × 1 | 边界 | g_a0d7546c6e89 | TILE_N=1, ONE_TILE_PER_CTA=True | [baseline](g_a0d7546c6e89/baseline.ttir) | [optimized](g_a0d7546c6e89/optimized.ttir) |
| 3 × 1 × 2 | 边界 | g_6717aad038a2 | TILE_K=1, TILE_N=64, ONE_TILE_PER_CTA=True | [baseline](g_6717aad038a2/baseline.ttir) | [optimized](g_6717aad038a2/optimized.ttir) |
| 3 × 15 × 1 | 边界 | g_1b6bcf5006de | TILE_N=16, ONE_TILE_PER_CTA=True | [baseline](g_1b6bcf5006de/baseline.ttir) | [optimized](g_1b6bcf5006de/optimized.ttir) |
| 3 × 15 × 1024 | 边界 | g_35ec38f2abc8 | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_35ec38f2abc8/baseline.ttir) | [optimized](g_35ec38f2abc8/optimized.ttir) |
| 3 × 17 × 1 | 边界 | g_360f5f87e28d | TILE_N=32, ONE_TILE_PER_CTA=True | [baseline](g_360f5f87e28d/baseline.ttir) | [optimized](g_360f5f87e28d/optimized.ttir) |
| 3 × 17 × 1025 | 边界 | g_0cf6eb34b3cb | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_0cf6eb34b3cb/baseline.ttir) | [optimized](g_0cf6eb34b3cb/optimized.ttir) |
| 3 × 63 × 17 | 边界 | g_79139d68d729 | TILE_K=1, TILE_N=64, ONE_TILE_PER_CTA=True | [baseline](g_79139d68d729/baseline.ttir) | [optimized](g_79139d68d729/optimized.ttir) |
| 3 × 65 × 1023 | 边界 | g_1d801e68cfcb | TILE_K=32, TILE_N=128, ONE_TILE_PER_CTA=True | [baseline](g_1d801e68cfcb/baseline.ttir) | [optimized](g_1d801e68cfcb/optimized.ttir) |
| 3 × 255 × 2049 | 边界 | g_0cf6eb34b3cb | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_0cf6eb34b3cb/baseline.ttir) | [optimized](g_0cf6eb34b3cb/optimized.ttir) |
| 3 × 257 × 4095 | 边界 | g_0cf6eb34b3cb | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_0cf6eb34b3cb/baseline.ttir) | [optimized](g_0cf6eb34b3cb/optimized.ttir) |
| 3 × 1025 × 1024 | 边界 | g_35ec38f2abc8 | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_35ec38f2abc8/baseline.ttir) | [optimized](g_35ec38f2abc8/optimized.ttir) |
| 3 × 32769 × 1 | 边界 | g_9e6a60fcc084 | TILE_N=4096, ONE_TILE_PER_CTA=False | [baseline](g_9e6a60fcc084/baseline.ttir) | [optimized](g_9e6a60fcc084/optimized.ttir) |
| 4 × 64 × 65536 | 性能 | g_a9228da20efa | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_a9228da20efa/baseline.ttir) | [optimized](g_a9228da20efa/optimized.ttir) |
| 4 × 1024 × 8192 | 性能 | g_a9228da20efa | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_a9228da20efa/baseline.ttir) | [optimized](g_a9228da20efa/optimized.ttir) |
| 8 × 64 × 1024 | 性能 | g_a9228da20efa | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_a9228da20efa/baseline.ttir) | [optimized](g_a9228da20efa/optimized.ttir) |
| 8 × 256 × 4096 | 性能 | g_a9228da20efa | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_a9228da20efa/baseline.ttir) | [optimized](g_a9228da20efa/optimized.ttir) |
| 8 × 257 × 2048 | 性能 | g_35ec38f2abc8 | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_35ec38f2abc8/baseline.ttir) | [optimized](g_35ec38f2abc8/optimized.ttir) |
| 8 × 2048 × 512 | 性能 | g_bc3907c11320 | TILE_K=32, TILE_N=128, ONE_TILE_PER_CTA=False | [baseline](g_bc3907c11320/baseline.ttir) | [optimized](g_bc3907c11320/optimized.ttir) |
| 8 × 32768 × 1 | 性能 | g_85dbc5b02e7d | TILE_N=32768, ONE_TILE_PER_CTA=True | [baseline](g_85dbc5b02e7d/baseline.ttir) | [optimized](g_85dbc5b02e7d/optimized.ttir) |
| 16 × 64 × 8192 | 性能 | g_026301c0c850 | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_026301c0c850/baseline.ttir) | [optimized](g_026301c0c850/optimized.ttir) |
| 16 × 127 × 64 | 性能 | g_eabab31375bd | TILE_K=8, TILE_N=128, ONE_TILE_PER_CTA=True | [baseline](g_eabab31375bd/baseline.ttir) | [optimized](g_eabab31375bd/optimized.ttir) |
| 16 × 4096 × 1023 | 性能 | g_0d38c9b504e9 | TILE_K=64, TILE_N=64, ONE_TILE_PER_CTA=False | [baseline](g_0d38c9b504e9/baseline.ttir) | [optimized](g_0d38c9b504e9/optimized.ttir) |
| 16 × 65536 × 1 | 性能 | g_e349cddb1638 | TILE_N=4096, ONE_TILE_PER_CTA=False | [baseline](g_e349cddb1638/baseline.ttir) | [optimized](g_e349cddb1638/optimized.ttir) |
| 32 × 512 × 2048 | 性能 | g_026301c0c850 | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_026301c0c850/baseline.ttir) | [optimized](g_026301c0c850/optimized.ttir) |
| 32 × 8192 × 1 | 性能 | g_b337860af2c8 | TILE_N=8192, ONE_TILE_PER_CTA=True | [baseline](g_b337860af2c8/baseline.ttir) | [optimized](g_b337860af2c8/optimized.ttir) |
| 64 × 16 × 16384 | 性能 | g_026301c0c850 | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_026301c0c850/baseline.ttir) | [optimized](g_026301c0c850/optimized.ttir) |
| 64 × 256 × 1024 | 性能 | g_026301c0c850 | BLOCK_SIZE_K=128, VEC_SIZE=8 | [baseline](g_026301c0c850/baseline.ttir) | [optimized](g_026301c0c850/optimized.ttir) |
| 64 × 257 × 32 | 性能 | g_16fe273473ca | TILE_K=16, TILE_N=256, ONE_TILE_PER_CTA=False | [baseline](g_16fe273473ca/baseline.ttir) | [optimized](g_16fe273473ca/optimized.ttir) |
| 64 × 512 × 128 | 性能 | g_6c37c093cfc7 | TILE_K=64, TILE_N=64, ONE_TILE_PER_CTA=False | [baseline](g_6c37c093cfc7/baseline.ttir) | [optimized](g_6c37c093cfc7/optimized.ttir) |
| 64 × 1008 × 1 | 性能 | g_7ff3953b7ba9 | TILE_N=1024, ONE_TILE_PER_CTA=True | [baseline](g_7ff3953b7ba9/baseline.ttir) | [optimized](g_7ff3953b7ba9/optimized.ttir) |
| 1024 × 4096 × 1 | 性能 | g_e3e092414249 | TILE_N=4096, ONE_TILE_PER_CTA=True | [baseline](g_e3e092414249/baseline.ttir) | [optimized](g_e3e092414249/optimized.ttir) |

冻结映射和选择记录：[baseline.json](../tmp/manifests/baseline.json) · [round2_finalist.json](../tmp/results/round2_finalist.json)。
