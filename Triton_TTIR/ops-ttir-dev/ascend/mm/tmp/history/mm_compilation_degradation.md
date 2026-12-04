# 910C 上 Triton MM 的加载编译退化

## 问题现象

在 Ascend 910C 上使用 FlagTree 编译 Triton 矩阵乘教程时，原版内核出现严重性能退化。
**直接原因：当前 FlagTree 昇腾后端未能将“带取余的指针张量”识别为规则块访问，加载因此回退成逐元素循环。**

将输入加载改为二维块指针后，31 个性能 shape 相对教程基线的主测几何平均加速比达到 **765.19×**。

这个倍数表示恢复低效编译基线的性能，不能解读为比成熟 GEMM 实现快数百倍。
输入输出仍为 FP16、点积累加为 FP32，矩阵乘的数学计算量没有减少。

实验环境为 FlagTree 0.7.0+ascend.git4f14b49a、Triton 3.5.1，目标 Ascend910_9382。
毕昇编译工具链来自 CANN 9.0.1，运行库来自 CANN 9.1.0。
源码取自 Triton v3.7.0 教程，实际编译使用上述 FlagTree 环境。

## 原版的地址表达

教程通过行列索引回绕构造二维元素指针张量：

```python
rows = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
cols = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
kk = tl.arange(0, BLOCK_K)
a_ptrs = a_ptr + rows[:, None] * stride_am + kk[None, :] * stride_ak
b_ptrs = b_ptr + kk[:, None] * stride_bk + cols[None, :] * stride_bn
```

随后在 K 循环中调用 `tl.load`、`tl.dot`，并推进 A/B 指针。
`% M`、`% N` 用于将边缘 tile 的越界行列回绕到有效位置；输出另由 mask 限制。
这种写法具有合法语义，但增加了编译器识别规则块访问的难度。

## 退化出现在哪一层

原版 TTIR 中仍是一条操作加载整个 tile，没有显式的行列逐元素循环：

```text
scf.for k in K_blocks:
    a = tt.load a_ptrs, mask_a, zero_a
    b = tt.load b_ptrs, mask_b, zero_b
    accumulator = tt.dot a, b, accumulator
```

这里的指针张量描述每个元素的地址，尚未决定最终采用哪种加载方式。
退化发生在后续 **TTIR → 昇腾适配中间表示（ttadapter）** 的转换中。
原版编译产物出现嵌套循环、`tensor.extract`、单元素 `memref.load` 和 `tensor.insert`。
其语义可用以下伪代码表示；实际 mask 还会限制循环范围：

```python
for row in range(BLOCK_M):
    for col in range(BLOCK_K):
        address = a_ptrs[row, col]
        value = load_one_element(address)
        a_tile[row, col] = value
```

优化版在对应位置生成两处 `memref.copy`，分别构造 A/B 的块数据。
两侧均保留矩阵乘累加，区别主要在数据加载和装填路径。

## 原因与受控证据

当前地址分析器对取余前的动态 offset、动态除数、stride 和整除关系有明确限制，具体失败分支尚未定位。
**带取余的指针张量 → 未被识别为规则块访问 → 加载回退为逐元素循环 → 重复的地址处理和装填造成性能退化。**
这里的触发因素是源码中的取余表达，而非实际发生回绕；整除尺寸即使不会回绕，也可能触发同样退化。

以 128×128×32 分块为例，每个 K 步需加载 A/B 各 4096 个元素。
逐元素地址处理和 tile 装填会在所有输出 tile、所有 K 步中重复，形成严重供数开销。
恢复块搬运后，这项开销显著下降；具体硬件指令及各项开销占比尚未完全定位。

在同一 512³ 输入、相同分块和编译选项下，受控消融得到：

| 相对原版的改动 | 逐元素加载 / 块拷贝 | 诊断耗时（µs） |
|---|---:|---:|
| 无改动 | 2 / 0 | 4916.07 |
| 仅尺寸 constexpr | 2 / 0 | 4912.40 |
| 尺寸及 stride constexpr | 1 / 1 | 848.42 |
| 仅去除行列回绕 | 0 / 2 | 8.33 |

16 个组合全部通过数值检查，所有去除回绕的组合都恢复两处块拷贝。
这支持行列取余表达是本例的关键触发因素；实际数据整除或将参数设为 constexpr，都不能单独保证消除退化。
上述耗时为顺序诊断采样，不是交错配对的最终加速比，也不能外推到全部 shape。

## 规避方式与结论范围

可以使用 `tl.make_block_ptr` 显式描述形状、跨度和块起点，配合边界检查加载：

```python
a = tl.load(a_block, boundary_check=(0, 1), padding_option="zero")
b = tl.load(b_block, boundary_check=(0, 1), padding_option="zero")
accumulator = tl.dot(a, b, accumulator)
```

也可以采用不回绕的规则地址，并为 M/N/K 的边缘添加正确加载 mask。
不能直接删除取余后继续沿用原版仅检查 K 的 mask，否则非整除尺寸可能越界。
公开 Triton 块指针源码已在两进程各 31 个 shape 上复现接近 TTIR 候选的性能和一致输出。

普通 `tl.load` 并非必然退化：FlagGems 普通 MM 的代表配置也能生成块拷贝。
本例优化候选在 2048³、4096³ 上仍分别慢于预分配 torch.mm 对照约 3.47 倍和 4.01 倍。
因此，应将结果描述为特定地址表达在当前编译链中的性能退化与恢复。
结构化 IR 和编译器源码为 C 级证据，设备观测为 B 级，未代表全部配置完成工具验收。
