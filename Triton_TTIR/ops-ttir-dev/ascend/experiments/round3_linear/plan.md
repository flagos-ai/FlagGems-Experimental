# 三项 TTIR 候选

冻结 MM 的 `group_pid`、VectorAdd 的 `store_cs`、NormQuant 的 `early_residual`。分别对应原 H100 报告的分组 PID 取模简化、输出流式缓存提示和提前写出残差。MM 对每组每个输出列块仍分配连续的 group_size_m 个 program ID；按该数取模是一一映射。NormQuant 宽行在第一遍统计时写 Z，第二遍量化保留原运算。连续输入与独立输出遵循原合同。

附加独立测试 VectorAdd 的 `wide_vector`：小于 262144 元素使用原 1024 宽块，否则用 4096 宽块并保留尾 mask。保持 launch grid、ABI、编译参数；仅前 ceil(N/4096) 个 program 启用宽块。两种 VectorAdd 改写分别对照上一轮父版本。全表保留退步、相同机器码及失败，不按逐点最快候选拼接。

新增 `wide_auto_only`：前一轮两种宽块收益均集中在冻结选项开启 enable_auto_blockify 的配置族。预先冻结全族路由：当 grid>=65535（与 cases.Case.add 同界）采用 wide_vector TTIR，否则沿用父版；在独立进程中重新测完整 16 点。该选择受前一轮主测和复测启发，不能将新一轮当作未用过 shape 的盲测。

NormQuant 新增独立候选 `bounded_rne`。H100 用原生近偶舍入，昇腾 CANN 的 rint 在冻结 IR 中展开成 floor、浮点/奇偶比较和多层选择。对已夹在 [-127,127] 的 FP32 量化值，使用无 fastmath 的 (q+12582912)-12582912，按 FP32 最近偶数舍入。保持 clamp、类型转换、零行回退、返回 scale 和三输出不变；对照最新父版单独测试完整 30 点、七种压力输入及半整数边界。

MM 新增 `block_loads`。原 lowering 的 ttadapter 对 A、B 的循环携带指针张量出现嵌套标量 memref.load 与 DiscreteMemAccess。借鉴 H100 的二维描述符思路，直接将 A/B 改写为二维 tt.make_tensor_ptr 和带零填充边界的 tt.load，使后端看到 shape、stride 和每个 K 块的二维起点。保留原 PID、原分块、grid、ABI、tt.dot 累积和输出写入。先在 256³ 观察编译、正确性、配对性能与后端访问形式，再测全部 31 点。

v1 的 256³ 文件前端未能解析 index/i32 混用，失败记录位于 round3/results/block_loads。v2 仅在循环头声明 induction variable 为 i32。完整 31 点在设备 10 主测、设备 8 复测；所有配置均通过文件加载、数值和 A/A 校验。
