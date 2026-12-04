# NormQuant 标量精确除法的编译记录

冻结候选将每行倒数写为标量 `tt.precise_divf`。设备 10 上主测及复测的全部 30 个 shape 均在 TritonToLinalgIncubated 编译阶段失败，未产生候选计时。编译器报告 TypeRange 含 null type。

修订候选的标量倒数使用 `arith.divf`，保持 f32 类型、零行回退、输出 scale 和量化容差。两版之间只改该标量操作码。可从下面的清单逐点对照。

- [每个 shape 对应的两版 TTIR 和失败版 SHA256](manifest.json)
- [失败主测](../../../../norm_quant/tmp/h100_port/rejected/norm_quant_precise/main)和[失败复测](../../../../norm_quant/tmp/h100_port/rejected/norm_quant_precise/repeat)
- [原始编译器日志](compiler.log.gz)
