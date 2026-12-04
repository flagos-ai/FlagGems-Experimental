# 昇腾稳定 partial top-k 的第四轮

冻结 30 个原 H100 shape 和两阶段的全部公共输出：每个局部块的 K 个值及 id、最终 K 个值及 id。有限 FP32 分数降序、相同分数按原始列号升序。±0 排名相同，应原样保留获选元素的 FP32 位模式。局部耗尽输出 (-inf, INT_MAX)。沿用原始 grid、ABI、原始输入及阶段边界。

先尝试两种完整候选 heads32_bits 和 heads64_bits。两者使用 H100 最终版 local 有序整型 key 加稳定选择、直接读取赢家源值以保留符号零；merge 仅比较各局部有序列表头，赢家 cursor 前进一级。32 位版本分开比较值 key 与最小 id，64 位版本合并成一个无符号 key。以各自单独标签冻结测量，主/复测-全矩阵使用同进程 original/round3-parent/candidate/A/A；特殊输入覆盖极限、次正规、并列、耗尽、跨组与 ±0，对每个局部/最终值逐位对照，并单列旧版本的精度。

因 fully-unrolled local donor 的 Bisheng 编译持续 10 分钟以上（单个 shape，保存 MLIR 和进程计数），另行冻结 heads_loop 和 heads_loop_raw。两者以显式 scf.for 循环压缩 merge 编译规模，比较当前头的有序整数 key、最小 ID，并选出对应 FP32 原始位。前者原样复用 round3 local；后者在 local 选到 ID 后直接取原输入以保存符号零。先筛索引 0/1/4/5。

heads_loop 系列触发了 FlagTree 的动态分散访问 BlockPtrAnalysis 断言，保留编译错误。下一候选 packed_loop 使用一次连续输入加载，原始符号零位也打包到低位。高 32 位表示 FP32 降序、低 32 位编码 31 位反向 ID 和原始符号。每轮用一次有符号 i64 max 同时选出获胜者，取代 FP32 max 加第二次 ID 归约；原始值通过解码恢复。局部和全局共用该算法，支持耗尽的 -inf/INT_MAX。

稳定精度对照 signed_id：把选中源值的 sign bit 编入 32 位 tile/id 键的最低位，高位仍按最小 id 排序。恢复选中 id 与原始 FP32 的精确符号，不增加不规则内存访问。适用原矩阵 id 小于 2^30。两阶段直接对 round3 TTIR 进行此改写。

另行预注册 batch4_sign 与 batch8_sign：重构 local 让一个 program 同时处理 B=4 或 8 个 1024 列 chunk，在 [B,1024] 上沿轴 1 做 K 次独立稳定选择。保留所有局部公共结果和不满组的 store mask，物理 local grid 的 y 维相应缩小；merge 保留同一输出精度的 signed_id。两者均跑全矩阵；首轮报告固定二者，复测检验筛选结论。

对 signed_id 原始输出实际检查发现某些输入的符号向量提取污染了 tie ID，典型表现为全部负数时 ID 变成 INT_MAX；这会影响每一类包含负值的测试。保留早期记录并冻新标签 tier_sign_v2，明确用有符号比较及 select 产生 0/1 符号、避免依赖向量右移的低位之外的值。按首轮批大小实测冻结规则：M≤4 或 N 不整除 1024 用原单块框架；M≥64 且 N=1048576 用 B4 避 UB，其余 M≥64 或 M=16 且 N≥262144 用 B8，其他 B4。候选接受依据独立复测与严格精度对照。
