# logsumexp 分组 TTIR

每个目录对应冻结清单的一组 shape 特化与启发式参数。同组 shape 共享基线和最终选择；标记为边界的行只用于验证。

| (M,N,K) | 用途 | 配置族 | 编译期参数 | 基线 | 最终选择 |
|---|---|---|---|---|---|
| 1 × 128 × 1 | 性能 | g_c6892bb035fa | TILE_N=128, ONE_TILE_PER_CTA=True | [baseline](g_c6892bb035fa/baseline.ttir) | [optimized](g_c6892bb035fa/optimized.ttir) |
| 1 × 128 × 64 | 性能 | g_25df7a76052b | TILE_K=1, TILE_N=8192, ONE_TILE_PER_CTA=True | [baseline](g_25df7a76052b/baseline.ttir) | [optimized](g_25df7a76052b/optimized.ttir) |
| 1 × 512 × 64 | 性能 | g_25df7a76052b | TILE_K=1, TILE_N=8192, ONE_TILE_PER_CTA=True | [baseline](g_25df7a76052b/baseline.ttir) | [optimized](g_25df7a76052b/optimized.ttir) |
| 1 × 1008 × 1 | 性能 | g_4d6c54a25a3a | TILE_N=1024, ONE_TILE_PER_CTA=True | [baseline](g_4d6c54a25a3a/baseline.ttir) | [optimized](g_4d6c54a25a3a/optimized.ttir) |
| 1 × 2048 × 64 | 性能 | g_25df7a76052b | TILE_K=1, TILE_N=8192, ONE_TILE_PER_CTA=True | [baseline](g_25df7a76052b/baseline.ttir) | [optimized](g_25df7a76052b/optimized.ttir) |
| 1 × 4096 × 1 | 性能 | g_2c3d9cf9cc2b | TILE_N=4096, ONE_TILE_PER_CTA=True | [baseline](g_2c3d9cf9cc2b/baseline.ttir) | [optimized](g_2c3d9cf9cc2b/optimized.ttir) |
| 1 × 8192 × 1 | 性能 | g_6a72b2de463b | TILE_N=8192, ONE_TILE_PER_CTA=True | [baseline](g_6a72b2de463b/baseline.ttir) | [optimized](g_6a72b2de463b/optimized.ttir) |
| 1 × 8192 × 64 | 性能 | g_25df7a76052b | TILE_K=1, TILE_N=8192, ONE_TILE_PER_CTA=True | [baseline](g_25df7a76052b/baseline.ttir) | [optimized](g_25df7a76052b/optimized.ttir) |
| 1 × 32768 × 1 | 性能 | g_df236e18c0a5 | TILE_N=32768, ONE_TILE_PER_CTA=True | [baseline](g_df236e18c0a5/baseline.ttir) | [optimized](g_df236e18c0a5/optimized.ttir) |
| 1 × 65536 × 1 | 性能 | g_fc25ed1f09af | TILE_N=4096, ONE_TILE_PER_CTA=False | [baseline](g_fc25ed1f09af/baseline.ttir) | [optimized](g_fc25ed1f09af/optimized.ttir) |
| 3 × 16 × 1 | 边界 | g_1ad47c846c34 | TILE_N=16, ONE_TILE_PER_CTA=True | [baseline](g_1ad47c846c34/baseline.ttir) | [optimized](g_1ad47c846c34/optimized.ttir) |
| 3 × 16 × 64 | 边界 | g_cabec835b187 | TILE_K=2, TILE_N=4096, ONE_TILE_PER_CTA=True | [baseline](g_cabec835b187/baseline.ttir) | [optimized](g_cabec835b187/optimized.ttir) |
| 3 × 112 × 64 | 边界 | g_cabec835b187 | TILE_K=2, TILE_N=4096, ONE_TILE_PER_CTA=True | [baseline](g_cabec835b187/baseline.ttir) | [optimized](g_cabec835b187/optimized.ttir) |
| 3 × 144 × 1 | 边界 | g_ef2cf69684b3 | TILE_N=256, ONE_TILE_PER_CTA=True | [baseline](g_ef2cf69684b3/baseline.ttir) | [optimized](g_ef2cf69684b3/optimized.ttir) |
| 3 × 144 × 64 | 边界 | g_cabec835b187 | TILE_K=2, TILE_N=4096, ONE_TILE_PER_CTA=True | [baseline](g_cabec835b187/baseline.ttir) | [optimized](g_cabec835b187/optimized.ttir) |
| 3 × 496 × 1 | 边界 | g_7b10ac6de154 | TILE_N=512, ONE_TILE_PER_CTA=True | [baseline](g_7b10ac6de154/baseline.ttir) | [optimized](g_7b10ac6de154/optimized.ttir) |
| 3 × 496 × 64 | 边界 | g_cabec835b187 | TILE_K=2, TILE_N=4096, ONE_TILE_PER_CTA=True | [baseline](g_cabec835b187/baseline.ttir) | [optimized](g_cabec835b187/optimized.ttir) |
| 3 × 528 × 1 | 边界 | g_3302d384a595 | TILE_N=1024, ONE_TILE_PER_CTA=True | [baseline](g_3302d384a595/baseline.ttir) | [optimized](g_3302d384a595/optimized.ttir) |
| 3 × 528 × 64 | 边界 | g_cabec835b187 | TILE_K=2, TILE_N=4096, ONE_TILE_PER_CTA=True | [baseline](g_cabec835b187/baseline.ttir) | [optimized](g_cabec835b187/optimized.ttir) |
| 3 × 2032 × 1 | 边界 | g_1bf8fc4a379a | TILE_N=2048, ONE_TILE_PER_CTA=True | [baseline](g_1bf8fc4a379a/baseline.ttir) | [optimized](g_1bf8fc4a379a/optimized.ttir) |
| 3 × 2032 × 64 | 边界 | g_cabec835b187 | TILE_K=2, TILE_N=4096, ONE_TILE_PER_CTA=True | [baseline](g_cabec835b187/baseline.ttir) | [optimized](g_cabec835b187/optimized.ttir) |
| 3 × 2064 × 1 | 边界 | g_d7bc58364253 | TILE_N=4096, ONE_TILE_PER_CTA=True | [baseline](g_d7bc58364253/baseline.ttir) | [optimized](g_d7bc58364253/optimized.ttir) |
| 3 × 2064 × 64 | 边界 | g_cabec835b187 | TILE_K=2, TILE_N=4096, ONE_TILE_PER_CTA=True | [baseline](g_cabec835b187/baseline.ttir) | [optimized](g_cabec835b187/optimized.ttir) |
| 3 × 8176 × 1 | 边界 | g_9ed395133711 | TILE_N=8192, ONE_TILE_PER_CTA=True | [baseline](g_9ed395133711/baseline.ttir) | [optimized](g_9ed395133711/optimized.ttir) |
| 3 × 8176 × 64 | 边界 | g_87dc38fdcc53 | TILE_K=2, TILE_N=4096, ONE_TILE_PER_CTA=False | [baseline](g_87dc38fdcc53/baseline.ttir) | [optimized](g_87dc38fdcc53/optimized.ttir) |
| 3 × 8208 × 1 | 边界 | g_29c0da9e1128 | TILE_N=16384, ONE_TILE_PER_CTA=True | [baseline](g_29c0da9e1128/baseline.ttir) | [optimized](g_29c0da9e1128/optimized.ttir) |
| 3 × 8208 × 64 | 边界 | g_87dc38fdcc53 | TILE_K=2, TILE_N=4096, ONE_TILE_PER_CTA=False | [baseline](g_87dc38fdcc53/baseline.ttir) | [optimized](g_87dc38fdcc53/optimized.ttir) |
| 3 × 32752 × 1 | 边界 | g_b453bafa733e | TILE_N=32768, ONE_TILE_PER_CTA=True | [baseline](g_b453bafa733e/baseline.ttir) | [optimized](g_b453bafa733e/optimized.ttir) |
| 3 × 32784 × 1 | 边界 | g_627fa9013a6c | TILE_N=4096, ONE_TILE_PER_CTA=False | [baseline](g_627fa9013a6c/baseline.ttir) | [optimized](g_627fa9013a6c/optimized.ttir) |
| 3 × 65520 × 1 | 边界 | g_627fa9013a6c | TILE_N=4096, ONE_TILE_PER_CTA=False | [baseline](g_627fa9013a6c/baseline.ttir) | [optimized](g_627fa9013a6c/optimized.ttir) |
| 3 × 65552 × 1 | 边界 | g_627fa9013a6c | TILE_N=4096, ONE_TILE_PER_CTA=False | [baseline](g_627fa9013a6c/baseline.ttir) | [optimized](g_627fa9013a6c/optimized.ttir) |
| 16 × 128 × 64 | 性能 | g_0b7ba13d19cb | TILE_K=8, TILE_N=1024, ONE_TILE_PER_CTA=True | [baseline](g_0b7ba13d19cb/baseline.ttir) | [optimized](g_0b7ba13d19cb/optimized.ttir) |
| 16 × 512 × 64 | 性能 | g_0b7ba13d19cb | TILE_K=8, TILE_N=1024, ONE_TILE_PER_CTA=True | [baseline](g_0b7ba13d19cb/baseline.ttir) | [optimized](g_0b7ba13d19cb/optimized.ttir) |
| 16 × 2048 × 64 | 性能 | g_97b63d5ad18c | TILE_K=8, TILE_N=1024, ONE_TILE_PER_CTA=False | [baseline](g_97b63d5ad18c/baseline.ttir) | [optimized](g_97b63d5ad18c/optimized.ttir) |
| 16 × 8192 × 64 | 性能 | g_97b63d5ad18c | TILE_K=8, TILE_N=1024, ONE_TILE_PER_CTA=False | [baseline](g_97b63d5ad18c/baseline.ttir) | [optimized](g_97b63d5ad18c/optimized.ttir) |
| 64 × 128 × 1 | 性能 | g_78effb105bfb | TILE_N=128, ONE_TILE_PER_CTA=True | [baseline](g_78effb105bfb/baseline.ttir) | [optimized](g_78effb105bfb/optimized.ttir) |
| 64 × 1008 × 1 | 性能 | g_38408436523c | TILE_N=1024, ONE_TILE_PER_CTA=True | [baseline](g_38408436523c/baseline.ttir) | [optimized](g_38408436523c/optimized.ttir) |
| 64 × 4096 × 1 | 性能 | g_2672f7722871 | TILE_N=4096, ONE_TILE_PER_CTA=True | [baseline](g_2672f7722871/baseline.ttir) | [optimized](g_2672f7722871/optimized.ttir) |
| 64 × 8192 × 1 | 性能 | g_505c3890a49d | TILE_N=8192, ONE_TILE_PER_CTA=True | [baseline](g_505c3890a49d/baseline.ttir) | [optimized](g_505c3890a49d/optimized.ttir) |
| 64 × 32768 × 1 | 性能 | g_1c037e05ab35 | TILE_N=32768, ONE_TILE_PER_CTA=True | [baseline](g_1c037e05ab35/baseline.ttir) | [optimized](g_1c037e05ab35/optimized.ttir) |
| 64 × 65536 × 1 | 性能 | g_493b7cfcff50 | TILE_N=4096, ONE_TILE_PER_CTA=False | [baseline](g_493b7cfcff50/baseline.ttir) | [optimized](g_493b7cfcff50/optimized.ttir) |
| 256 × 128 × 64 | 性能 | g_89a9edc29b16 | TILE_K=64, TILE_N=128, ONE_TILE_PER_CTA=True | [baseline](g_89a9edc29b16/baseline.ttir) | [optimized](g_89a9edc29b16/optimized.ttir) |
| 256 × 512 × 64 | 性能 | g_c3f1a9a2be29 | TILE_K=64, TILE_N=128, ONE_TILE_PER_CTA=False | [baseline](g_c3f1a9a2be29/baseline.ttir) | [optimized](g_c3f1a9a2be29/optimized.ttir) |
| 256 × 2048 × 64 | 性能 | g_c3f1a9a2be29 | TILE_K=64, TILE_N=128, ONE_TILE_PER_CTA=False | [baseline](g_c3f1a9a2be29/baseline.ttir) | [optimized](g_c3f1a9a2be29/optimized.ttir) |
| 256 × 8192 × 64 | 性能 | g_c3f1a9a2be29 | TILE_K=64, TILE_N=128, ONE_TILE_PER_CTA=False | [baseline](g_c3f1a9a2be29/baseline.ttir) | [optimized](g_c3f1a9a2be29/optimized.ttir) |
| 1024 × 128 × 1 | 性能 | g_78effb105bfb | TILE_N=128, ONE_TILE_PER_CTA=True | [baseline](g_78effb105bfb/baseline.ttir) | [optimized](g_78effb105bfb/optimized.ttir) |
| 1024 × 1008 × 1 | 性能 | g_38408436523c | TILE_N=1024, ONE_TILE_PER_CTA=True | [baseline](g_38408436523c/baseline.ttir) | [optimized](g_38408436523c/optimized.ttir) |
| 1024 × 4096 × 1 | 性能 | g_2672f7722871 | TILE_N=4096, ONE_TILE_PER_CTA=True | [baseline](g_2672f7722871/baseline.ttir) | [optimized](g_2672f7722871/optimized.ttir) |
| 1024 × 8192 × 1 | 性能 | g_505c3890a49d | TILE_N=8192, ONE_TILE_PER_CTA=True | [baseline](g_505c3890a49d/baseline.ttir) | [optimized](g_505c3890a49d/optimized.ttir) |
| 1024 × 32768 × 1 | 性能 | g_1c037e05ab35 | TILE_N=32768, ONE_TILE_PER_CTA=True | [baseline](g_1c037e05ab35/baseline.ttir) | [optimized](g_1c037e05ab35/optimized.ttir) |
| 1024 × 65536 × 1 | 性能 | g_493b7cfcff50 | TILE_N=4096, ONE_TILE_PER_CTA=False | [baseline](g_493b7cfcff50/baseline.ttir) | [optimized](g_493b7cfcff50/optimized.ttir) |

冻结映射和选择记录：[baseline.json](../tmp/manifests/baseline.json) · [selection_round4.json](../tmp/results/selection_round4.json)。
