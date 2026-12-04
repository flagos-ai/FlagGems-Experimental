# 四个 H100 方法的昇腾复测

候选标签 h100_selection_v1。attention_dkdv 按 H100 相同顺序把 dV cast/dot 移至 dK dot 后。MoE 按精确 shape 和连续 stride 两阶段特化整数（只有匹配冻结 launch 的调用适用）。partial_topk 在至少有 K 个有效有限分数的 tile/merge 不再循环更新 id，完整 tile 去除加载掩码，尾部保留原实现。INT4 按每个 16×16×16 tile 共享 128 元素量化组，从一个 N 向量加载 scale/zero 并广播到八个 byte lane，同时给两个 nibble 使用。适用 K 为 128 倍数且 qGroupSize=128。

全部采用上一轮实测父版本及原始基线作同会话对照。保留有限输入和各算子的原语义、stage、grid、ABI、编译选项与 H100 测试点。主测、独立进程复测、数值与 canary 按通用 round3_run 执行，计时保留全部配对样本及 A/A。测试通过与否逐点保留。

MoE 的 v1 前 11 个主测点接近中性。预先冻结 v2 候选 h100_moe_groups_v2：保留 v1 的精确整数特化，在第二阶段直接复用 H100 的 rank 和 membership 两个 TTIR 改写（8×8 稳定排名决定前四组；按组广播并 reshape 成专家 membership）。在设备 15 完整测两轮，单独保存 v1 和 v2。
