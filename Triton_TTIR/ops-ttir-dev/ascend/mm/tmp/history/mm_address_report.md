# MM 地址表达的受控消融

**本例的关键触发因素是行列地址的 `% M` / `% N` 回绕。** 在同一512³矩阵、128×128×32 tile、GROUP_M=8、4warps/4stages及原始K mask下，仅删除回绕就使普通 `tl.load` 生成两处块拷贝。无需块指针，也无需将尺寸/stride全部设为constexpr。

从冻结教程函数体生成四个布尔因素的16个组合：尺寸constexpr、stride constexpr、去除行列回绕、循环内从基址重建地址。原源码、冻结基线和历史候选均未修改；每组源文件和全部IR独立归档。所有组使用同一输入和输出，CPU FP32 matmul后舍入FP16参考，16/16数值通过。[实验脚本](../scripts/mm_address_ablation_v1.py) · [16组原始结果](../audit_results/mm_address_ablation_v1/summary.json)

运行环境为本项目FlagTree 0.7.0 / Triton 3.5.1 / 910C物理芯片2。每图16次调用，3次、目标5ms，顺序诊断采样而非交错配对；以下耗时只作B级辅助观测，非最终加速比或全矩阵结论。

| 相对教程的改动 | ttadapter逐元素memref.load | 块memref.copy | 诊断中位数µs |
|---|---:|---:|---:|
| 保持原表达 | 2 | 0 | 4916.07 |
| 仅尺寸constexpr | 2 | 0 | 4912.40 |
| 仅stride constexpr | 2 | 0 | 4912.35 |
| 尺寸及stride constexpr | 1 | 1 | 848.42 |
| 仅循环内重建指针 | 1 | 1 | 857.56 |
| 仅去除行列回绕 | 0 | 2 | 8.33 |

全部8个去除回绕的组合都生成2次块拷贝、0处离散逐元素加载，诊断时间7.79–8.57µs；保留回绕的8组均有至少1处逐元素加载。constexpr或指针重建可以部分改善，但在这些组中未单独消除问题。指针重建与完全特化有条件交互，不能将各项收益独立相乘。

## 编译器源码证据

本机 `/root/FlagTree` 的commit为 `4f14b49a9ad27554a017097065cf57504ab0a2e4`，与已安装包标识一致。Ascend适配器调用结构化地址分析后再执行离散/非结构化转换。其 `third_party/flir/lib/Conversion/TritonToStructuredIncubated/PtrAnalysis.cpp` 的 `visitOperandRem` 在第1096–1110行明确限制：未启用optimizeDynamicOffset时，取余之前的动态offset或不满足整除条件会返回failure；动态除数也会返回failure。当前默认optimize_dynamic_offset=False。该函数随后还检查stride及形状的静态性与整除关系。

因此，规则地址 `base + row*stride + col` 与 `(row_start+lane)%M` 不等价于同一种可识别的访存模式。回绕会引入分段/跳转语义；即使某个运行实例完全整除、实际不会回绕，编译器仍需从当前IR证明它能用结构化块搬运。当前分析并非通用数学证明器，存在明确模式和静态条件限制。C级源码与IR证据，加上上述受控反例，支持本例的地址分析退化解释；没有采集每条失败诊断，不能宣称精确命中了哪一个return failure。

## 对FlagGems及边界的含义

FlagGems常规MM采用没有 `%M/%N` 的行列索引并显式mask，因此普通指针也可以编译成块拷贝；前次代表配置确实已验证。并非“普通指针必慢”或“constexpr必快”，关键是访问表达能否被当前分析器识别。

本消融只测试512³、全tile整除范围，去除回绕在此范围不改变有效输出。非整除的M/N不能直接删除回绕后继续沿用仅检查K的原load mask：需要补行列mask、块指针boundary_check或精确尺寸守卫，否则可能越界。任意gather、复杂mask和跨步输入也应逐项验证。块指针是明确传递结构的一种方式，简单普通指针加适当mask也是一种方式。
