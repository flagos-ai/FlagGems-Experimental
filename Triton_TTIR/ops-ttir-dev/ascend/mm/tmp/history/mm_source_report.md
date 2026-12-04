# Triton 源码复现 MM 块加载改写

本次按用户要求新增独立源码实验，不修改教程源码、原基线、TTIR 候选或历史结果。源码使用公开的 `tl.make_block_ptr` 和 `tl.load`，直接表达此前 `block_loads_v2` 的二维块指针。[源码](../scripts/mm_block_ptr_source_v1.py) · [配对脚本](../scripts/mm_source_compare_v1.py) · [边界脚本](../scripts/mm_source_stress_v1.py) · [原始结果](../../../experiments/audit_results)

**可以直接在 Triton 源码实现这项块加载优化，并复现数百倍恢复的量级；收益不是手改 TTIR 独有的能力。** 两个独立进程各完成31个性能shape，源码与现有TTIR候选在全部点上输出相同，全部源码ttadapter都具有2处memref.copy、0处DiscreteMemAccess、0处memref.load。

后续受控诊断发现：在512³整除配置上，普通指针仅去除行列回绕也能恢复块拷贝。因此块指针是可用实现，不是恢复高效加载的必要条件；边界限制和16组结果见[地址表达消融](mm_address_report.md)。

每图一次的完整矩阵 candidate/source 配对几何平均，主测0.997189×、独立复测0.979999×。独立源码 A/A 分别30/31、24/31合格，偏离集中在短核；原始数字完整保留，不把全矩阵约2%的差异归因于源码生成。中大矩阵仍接近相同，当前证据为B级。

三个代表点的源码/教程基线同轮配对结果如下，耗时单位µs。两列耗时分别取各轮中位数，倍数取同轮基线/源码比的中位数。

| 方阵 | 主测源码 | 主测教程基线 | 主测恢复倍数 | 复测源码 | 复测教程基线 | 复测恢复倍数 |
|---|---:|---:|---:|---:|---:|---:|
| 256³ | 12.20 | 1549.63 | 126.98× | 9.22 | 1546.12 | 167.82× |
| 2048³ | 244.44 | 215051.25 | 879.64× | 246.82 | 215059.81 | 871.29× |
| 4096³ | 1728.97 | 1680286.25 | 971.84× | 1731.89 | 1680384.03 | 970.31× |

256³主测A/A不合格，其精确倍数不晋级；另外两个代表点的两进程A/A均合格。本次未重测所有31点的教程基线，因此不宣称重新测得源码版全矩阵766×，也不乘以历史766×来构造新数字。

追加每图16次的短核复核覆盖索引0–13：candidate/source几何平均1.001173×、独立源码A/A为13/14合格。36/36个既有矩形、分组边界、padded行跨度和普通/零/抵消输入用例均通过源码及TTIR数值参考、输出一致、输入不变、输出行填充与尾部canary检查。数据汇总见[本次汇总](../audit_results/mm_source_summary.json)。这些检查未替代源码版独立sanitizer验收，不能晋级为完整A级。

源码保留分组 program 映射、tile、grid、FP16 输入输出、FP32 点积累加及输出 mask。对 A/B 的单位内维 stride，循环每次按 K 块起点构造块指针；通过二维边界检查和零填充处理边界，内维 stride 固定为 1，与现有 TTIR 候选的已测契约一致。实验入口核验 stride；不能将这个版本当作任意转置或跨步输入的通用实现。

```python
a_block = tl.make_block_ptr(
    base=a_ptr,
    shape=(M.to(tl.int64), K.to(tl.int64)),
    strides=(stride_am.to(tl.int64), 1),
    offsets=(pid_m * BLOCK_SIZE_M, k * BLOCK_SIZE_K),
    block_shape=(BLOCK_SIZE_M, BLOCK_SIZE_K),
    order=(1, 0),
)
a = tl.load(a_block, boundary_check=(0, 1), padding_option="zero")
# B 使用同样的二维块描述，再执行原点积。
accumulator = tl.dot(a, b, accumulator)
```

设备为已查询空闲的 910C 物理芯片 2，环境沿用 FlagTree 0.7.0 / Triton 3.5.1。每点采用原冻结配置，每图一次调用、7 轮、目标20ms，先校验完整输出与 canary，再进行 graph 捕获与重放校验。源码与 TTIR 使用同一输入，对两者输出执行 `torch.equal`，并分别核对 CPU FP32 matmul 后舍入 FP16 的既有参考。独立捕获源码 control graph 测量 A/A。对原教程基线的同轮设备计时只在三个代表点运行，不将历史基线与本轮耗时拼接成全矩阵收益。

源码产生的 TTIR、ttadapter、bcmlir 均逐点冻结。ttadapter 中的两次块拷贝及离散访存数量与手改 TTIR 的结构对照；完整 npubin 哈希不同，不能称机器码完全相同。编译结构证据为 C，设备配对观测为 B。

结论应按同次配对数据解读：本次要验证的是源码能否表达并复现块加载优化，不验证其是否优于厂商 GEMM。此前约 766× 相对退化教程基线的解释仍适用，见[实验审计](../../../experiments/audit_report.md)。

从 `ascend/experiments/` 运行，选择空闲芯片并指定新的输出目录，三个命令须依次运行：

```bash
ASCEND_RT_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  python mm_source_compare_v1.py audit_results/source_new_main
ASCEND_RT_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  python mm_source_compare_v1.py audit_results/source_new_repeat --seed 20261206
ASCEND_RT_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  python mm_source_stress_v1.py audit_results/source_new_stress
```
