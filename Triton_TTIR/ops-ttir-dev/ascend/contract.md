# 昇腾 910 TTIR 实验契约

从 H100 每个算子的最终 `report_details.json` 读取测试点，与 [H100 测试矩阵](../H100/complex_suite/operator_details.csv) 逐项核对，保留顺序、dtype、因果标志及两阶段边界。[910C 冻结矩阵](experiments/matrix.json) 收录 13 个算子的 379 个测试点。实现和各自的数值容差取自原归档。MoE 的 tanh 和 NormQuant 的 rint 使用已在本机验证的 CANN 数学实现，两份源码收在各自的算子目录。[MoE 路由](moe_routing/original_triton.py) · [NormQuant](norm_quant/original_triton.py)。目标是 FlagTree 0.7.0（Triton 3.5.1）和 Ascend910_9382。

每点从源码按实际 launch 导出 TTIR，同时记录完整 options、运行时签名、grid 和所有阶段哈希。文件路径单独编译、加载、启动。两条路径须生成相同的解码后 IR 和 NPU 机器码，输出逐位一致。文件解析沿用源码前端处理 hacc.target 的方式，launcher 根据已验证的 IR 类型使用对应的 ABI 拼写。候选仅从冻结的 TTIR 文件改写。对应 baseline/candidate 的 shape、输入、grid、ABI、阶段、后端选项相同。INT4 使用预先验证的昇腾 16×16×16 分块和缓冲选项，MM 从原教程的配置表逐点选择。性能指标为预分配输入输出上的 NPU graph 完整设备序列时间。

先做数值验证、边界与压力输入，计时采用交错配对、记录顺序和全部样本，独立进程复测。最终接受还需通过 memcheck 和 racecheck 并核实工具实际检查到目标 kernel。全矩阵并不自动构成通过，失败、未运行及控制无效的点单列。设备特有的资源记录采用实际后端的 UB/运行模式；H100 与 NPU 的耗时分别归档。
