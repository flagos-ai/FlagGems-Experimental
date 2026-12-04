# FlagGems Ascend 加载写法复核

**并非所有特化算子都用块指针；普通指针形式的 `tl.load` 也可以被当前后端识别成块拷贝。** 本地仓库版本为 `d8dd76860470685354a13bef3b01695cb1e27883`，结论针对本地快照和当前 FlagTree 0.7.0 / Triton 3.5.1 / 910C，不代表所有版本、算子和 shape。

## 源码普查

范围是 `/root/FlagGems/src/flag_gems/runtime/backend/_ascend/ops` 下410个Python文件，AST精确统计显式 `tl` 调用：340个文件含3154处 `tl.load`，8个文件含20处 `tl.make_block_ptr`。这是源码调用点统计，不是执行次数，也不含别名、运行时生成的kernel或自动代码生成。`tl.make_block_ptr` 本身也要配合 `tl.load`，两个分类有重叠。[统计原始数据](audit_results/flaggems_load_v1/census.json)

块指针文件为 `bitwise_xor_tensor_.py`、`bmm_w8a8_int8.py`、`clamp_max_.py`、`flash_kernel.py`、`index_fill.py`、`matmul_bf16.py`、`matmul_int8.py` 和 `mm_w8a8_int8.py`。

- `matmul_bf16.py` 使用 make_block_ptr、boundary_check 和 tl.advance。
- `mm.py` 的常规 mm_kernel 使用二维普通指针张量、tl.load、循环推进A/B；M/N/K及stride均为constexpr，行列索引没有教程的 `% M` / `% N` 回绕。
- `mm.py` 的 `_mm_rectangular_kernel` 每个K步从基址重建规则地址，另有compile_hint。
- `rms_norm.py` 的普通路径采用一维行内地址和tl.load，同时存在可选TensorView路径。
- `silu.py` 使用pointwise_dynamic生成访存代码，配置明确 `prefer_block_pointer=False`。
- `clamp_max_.py` 同时有普通指针和块指针内核，并按dtype选择路径。

## 实际编译检查

从仓库用AST提取未改动的kernel函数体，移除libentry、autotune、heuristics等host包装，保留triton.jit。目标是检查给定配置下的lowering，不是测完整FlagGems的自动调优/分派最优性能；原源码哈希、提取文本、配置和编译产物均归档。没有修改FlagGems源码。

在查询为空闲的910C物理芯片2上，顺序编译并执行；MM用FP16输入输出及FP32累加，对CPU FP32 matmul后舍入FP16按既有容差校验。两组MM均固定128×128×32分块、4warps/4stages、GROUP_M=1，常规MM为SPLIT_K=1、EVEN_K=True。沿用Ascend入口的multibuffer=True、unit_flag=True、sync_solver=False。Clamp则核对原生CPU裁剪结果。

| 提取的实际kernel | 测试输入 | ttadapter块copy | DiscreteMemAccess | memref.load |
|---|---|---:|---:|---:|
| mm_kernel | 512³ / 2048³，FP16 | 各2 | 各0 | 各0 |
| _mm_rectangular_kernel | 512³ / 2048³，FP16 | 各2 | 各0 | 各0 |
| clamp_max_gs，普通指针 | N=131073，FP32 | 1 | 0 | 0 |
| clamp_max_bp，块指针 | N=131073，FP16 | 1 | 0 | 0 |

六个执行均通过输出检查。Clamp两行dtype不同，不可将两者耗时当作加载写法的公平性能对比。编译结构证据为C，附带的单路径5次graph耗时仅为B级辅助观测，未做配对和独立进程复测，也未做sanitizer。

[检查脚本](flaggems_load_probe_v1.py) · [逐项配置、哈希及输出检查](audit_results/flaggems_load_v1/summary.json) · [原始TTIR和ttadapter](audit_results/flaggems_load_v1)

## 如何解释与教程基线的差异

当前adapter能分析一部分普通指针表达，识别为结构化访存，所以不用块指针并不自动导致离散展开。后续16组受控消融已发现本例的关键触发因素：仅去除行列 `%M/%N` 回绕即可恢复块拷贝；仅尺寸或stride特化未消除问题。实际范围及源码证据见[地址表达消融](../mm/tmp/history/mm_address_report.md)。

真正应检查的是：当前shape、stride、mask及循环结构生成的ttadapter是否含离散逐元素访存，及下游机器码/Profiler和设备计时是否确认实际瓶颈。任意gather或复杂mask本来可能需要离散访问，不能把所有memref.load都判成编译错误；块copy的出现也不保证整体性能最优。块指针有助于明确规则布局，但不保证任意配置都不退化。

因此，已测FlagGems普通MM没有复现本项目教程基线的加载展开；其他算子和配置仍可能触发，必须逐项核验，不能从源码有没有make_block_ptr推断。静态普查不能证明整个仓库没有这类性能问题。
