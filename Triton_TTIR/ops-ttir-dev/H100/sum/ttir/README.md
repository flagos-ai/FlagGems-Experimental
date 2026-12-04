# sum 分组 TTIR

冻结基线按两次启动分别归组，共 39 份阶段基线。优化列对应报告采用的 single 路线：小输入改为一次启动，大输入依次运行两阶段。各列文件按执行顺序排列。

| n | 原始两个阶段 | 优化后的完整序列 |
|---|---|---|
| 1 | [s1_b1410d74c711fdb8](s1_b1410d74c711fdb8/baseline.ttir) → [s2_76b63b45304c3d4f](s2_76b63b45304c3d4f/baseline.ttir) | [single](single/n1/optimized.ttir) |
| 15 | [s1_ebeced2da03592bb](s1_ebeced2da03592bb/baseline.ttir) → [s2_96121b18facfde16](s2_96121b18facfde16/baseline.ttir) | [single](single/n15/optimized.ttir) |
| 16 | [s1_abae1a43be35038b](s1_abae1a43be35038b/baseline.ttir) → [s2_96121b18facfde16](s2_96121b18facfde16/baseline.ttir) | [single](single/n16/optimized.ttir) |
| 31 | [s1_1be6e262e3967285](s1_1be6e262e3967285/baseline.ttir) → [s2_96121b18facfde16](s2_96121b18facfde16/baseline.ttir) | [single](single/n31/optimized.ttir) |
| 32 | [s1_b6e42e1a543027c8](s1_b6e42e1a543027c8/baseline.ttir) → [s2_96121b18facfde16](s2_96121b18facfde16/baseline.ttir) | [single](single/n32/optimized.ttir) |
| 63 | [s1_1be6e262e3967285](s1_1be6e262e3967285/baseline.ttir) → [s2_547006aa50d86564](s2_547006aa50d86564/baseline.ttir) | [single](single/n63/optimized.ttir) |
| 64 | [s1_b6e42e1a543027c8](s1_b6e42e1a543027c8/baseline.ttir) → [s2_547006aa50d86564](s2_547006aa50d86564/baseline.ttir) | [single](single/n64/optimized.ttir) |
| 127 | [s1_add1207445bb2956](s1_add1207445bb2956/baseline.ttir) → [s2_547006aa50d86564](s2_547006aa50d86564/baseline.ttir) | [single](single/n127/optimized.ttir) |
| 128 | [s1_63a1ac9996ef025c](s1_63a1ac9996ef025c/baseline.ttir) → [s2_547006aa50d86564](s2_547006aa50d86564/baseline.ttir) | [single](single/n128/optimized.ttir) |
| 255 | [s1_add1207445bb2956](s1_add1207445bb2956/baseline.ttir) → [s2_d7f74db4c859a3f5](s2_d7f74db4c859a3f5/baseline.ttir) | [single](single/n255/optimized.ttir) |
| 256 | [s1_63a1ac9996ef025c](s1_63a1ac9996ef025c/baseline.ttir) → [s2_d7f74db4c859a3f5](s2_d7f74db4c859a3f5/baseline.ttir) | [single](single/n256/optimized.ttir) |
| 511 | [s1_e014a056bec5617d](s1_e014a056bec5617d/baseline.ttir) → [s2_d7f74db4c859a3f5](s2_d7f74db4c859a3f5/baseline.ttir) | [single](single/n511/optimized.ttir) |
| 1024 | [s1_a285dc1e753ed1f1](s1_a285dc1e753ed1f1/baseline.ttir) → [s2_31f9d3bf7131b631](s2_31f9d3bf7131b631/baseline.ttir) | [single](single/n1024/optimized.ttir) |
| 4096 | [s1_28c45cf243715dfa](s1_28c45cf243715dfa/baseline.ttir) → [s2_88a2d10890eb49a0](s2_88a2d10890eb49a0/baseline.ttir) | [single](single/n4096/optimized.ttir) |
| 16384 | [s1_bdf2fff94e9307dc](s1_bdf2fff94e9307dc/baseline.ttir) → [s2_0c687b60cd56a864](s2_0c687b60cd56a864/baseline.ttir) | [single](single/n16384/optimized.ttir) |
| 65535 | [s1_b2fe9a9e01646eec](s1_b2fe9a9e01646eec/baseline.ttir) → [s2_bc2393f13a8a59be](s2_bc2393f13a8a59be/baseline.ttir) | [s1_b2fe9a9e01646eec](s1_b2fe9a9e01646eec/baseline.ttir) → [s2_bc2393f13a8a59be](s2_bc2393f13a8a59be/baseline.ttir) |
| 65536 | [s1_a44ee9752ae46850](s1_a44ee9752ae46850/baseline.ttir) → [s2_bc2393f13a8a59be](s2_bc2393f13a8a59be/baseline.ttir) | [s1_a44ee9752ae46850](s1_a44ee9752ae46850/baseline.ttir) → [s2_bc2393f13a8a59be](s2_bc2393f13a8a59be/baseline.ttir) |
| 65537 | [s1_034dd58214519c1c](s1_034dd58214519c1c/baseline.ttir) → [s2_ae59506e5302562a](s2_ae59506e5302562a/baseline.ttir) | [s1_034dd58214519c1c](s1_034dd58214519c1c/baseline.ttir) → [s2_ae59506e5302562a](s2_ae59506e5302562a/baseline.ttir) |
| 262144 | [s1_0a6734a2e4f165bb](s1_0a6734a2e4f165bb/baseline.ttir) → [s2_dccbc9c1c8537f36](s2_dccbc9c1c8537f36/baseline.ttir) | [s1_0a6734a2e4f165bb](s1_0a6734a2e4f165bb/baseline.ttir) → [s2_dccbc9c1c8537f36](s2_dccbc9c1c8537f36/baseline.ttir) |
| 1048575 | [s1_158efc575a672182](s1_158efc575a672182/baseline.ttir) → [s2_fcbf1794196a034a](s2_fcbf1794196a034a/baseline.ttir) | [s1_158efc575a672182](s1_158efc575a672182/baseline.ttir) → [s2_fcbf1794196a034a](s2_fcbf1794196a034a/baseline.ttir) |
| 1048576 | [s1_8d7ab433d955671a](s1_8d7ab433d955671a/baseline.ttir) → [s2_fcbf1794196a034a](s2_fcbf1794196a034a/baseline.ttir) | [s1_8d7ab433d955671a](s1_8d7ab433d955671a/baseline.ttir) → [s2_fcbf1794196a034a](s2_fcbf1794196a034a/baseline.ttir) |
| 1048577 | [s1_280aa7df2ca90ccc](s1_280aa7df2ca90ccc/baseline.ttir) → [s2_0a091f47a2d6cc39](s2_0a091f47a2d6cc39/baseline.ttir) | [s1_280aa7df2ca90ccc](s1_280aa7df2ca90ccc/baseline.ttir) → [s2_0a091f47a2d6cc39](s2_0a091f47a2d6cc39/baseline.ttir) |
| 2097152 | [s1_9e6f29a469f79d6b](s1_9e6f29a469f79d6b/baseline.ttir) → [s2_fcbf1794196a034a](s2_fcbf1794196a034a/baseline.ttir) | [s1_9e6f29a469f79d6b](s1_9e6f29a469f79d6b/baseline.ttir) → [s2_fcbf1794196a034a](s2_fcbf1794196a034a/baseline.ttir) |
| 4194304 | [s1_9e6f29a469f79d6b](s1_9e6f29a469f79d6b/baseline.ttir) → [s2_9a87d1bc72b44cb8](s2_9a87d1bc72b44cb8/baseline.ttir) | [s1_9e6f29a469f79d6b](s1_9e6f29a469f79d6b/baseline.ttir) → [s2_9a87d1bc72b44cb8](s2_9a87d1bc72b44cb8/baseline.ttir) |
| 8388608 | [s1_bff0fd43e8a1f4f8](s1_bff0fd43e8a1f4f8/baseline.ttir) → [s2_9a87d1bc72b44cb8](s2_9a87d1bc72b44cb8/baseline.ttir) | [s1_bff0fd43e8a1f4f8](s1_bff0fd43e8a1f4f8/baseline.ttir) → [s2_9a87d1bc72b44cb8](s2_9a87d1bc72b44cb8/baseline.ttir) |
| 16777215 | [s1_e9cbaedd404da4b5](s1_e9cbaedd404da4b5/baseline.ttir) → [s2_a51fa07f6b02eb9b](s2_a51fa07f6b02eb9b/baseline.ttir) | [s1_e9cbaedd404da4b5](s1_e9cbaedd404da4b5/baseline.ttir) → [s2_a51fa07f6b02eb9b](s2_a51fa07f6b02eb9b/baseline.ttir) |
| 16777216 | [s1_bff0fd43e8a1f4f8](s1_bff0fd43e8a1f4f8/baseline.ttir) → [s2_a51fa07f6b02eb9b](s2_a51fa07f6b02eb9b/baseline.ttir) | [s1_bff0fd43e8a1f4f8](s1_bff0fd43e8a1f4f8/baseline.ttir) → [s2_a51fa07f6b02eb9b](s2_a51fa07f6b02eb9b/baseline.ttir) |
| 16777217 | [s1_ef62983cc15b682f](s1_ef62983cc15b682f/baseline.ttir) → [s2_66e5f2f14bfb31b7](s2_66e5f2f14bfb31b7/baseline.ttir) | [s1_ef62983cc15b682f](s1_ef62983cc15b682f/baseline.ttir) → [s2_66e5f2f14bfb31b7](s2_66e5f2f14bfb31b7/baseline.ttir) |
| 33554432 | [s1_3a6034d86a6e5a15](s1_3a6034d86a6e5a15/baseline.ttir) → [s2_a51fa07f6b02eb9b](s2_a51fa07f6b02eb9b/baseline.ttir) | [s1_3a6034d86a6e5a15](s1_3a6034d86a6e5a15/baseline.ttir) → [s2_a51fa07f6b02eb9b](s2_a51fa07f6b02eb9b/baseline.ttir) |
| 67108864 | [s1_3a6034d86a6e5a15](s1_3a6034d86a6e5a15/baseline.ttir) → [s2_9ef350f7240e8ae6](s2_9ef350f7240e8ae6/baseline.ttir) | [s1_3a6034d86a6e5a15](s1_3a6034d86a6e5a15/baseline.ttir) → [s2_9ef350f7240e8ae6](s2_9ef350f7240e8ae6/baseline.ttir) |

冻结映射和选择记录：[baseline.json](../tmp/manifests/baseline.json) · [manifest.json](../tmp/ablation/manifest.json) · [round2_manifest.json](../tmp/manifests/round2_manifest.json)。
