# 昇腾 910C TTIR 算子实验

**[910C 实验总报告](all_report_910c.md)** 汇总 13 个算子、379 个 shape 的性能和优化方法。[早期五算子报告](all_report_910c_five_ops.md)和[冒烟测试](experiments/smoke/)记录初期验证。

## 复现总报告的最终结果

在仓库根目录运行。使用 Linux、Python 3.12.13、PyTorch 2.10.0、torch_npu 2.10.0.post2、FlagTree 0.7.0（Ascend 提交 `4f14b49a`，Triton 3.5.1）和 Ascend910_9382。原实验使用 CANN 9.0.1 的毕昇编译器与 CANN 9.1.0 运行时。用 `npu-smi info` 选择一个空闲物理设备，加载匹配的 CANN 环境后执行。[环境快照](environment.json)

~~~bash
ASCEND_RT_VISIBLE_DEVICES=0 python scripts/ascend.py --output-dir ./results/ascend
~~~

脚本对 13 个算子、379 个形状重建最终候选，包含 Sum 的单阶段融合与两阶段回退、MM 修复基线上的 K=256，以及 Top-K 的局部选择和归并。每个形状先从归档的前一版本执行原始 TTIR 改写，核对生成文件与发表版本的 SHA-256。输出目录须是新位置。附加 `--operator sum` 可仅选择一个算子。仅核对 TTIR 可在装有 Python 3.10+ 的 CPU 主机运行以下命令。

~~~bash
python scripts/ascend.py --verify-ir --output-dir ./results/ascend-ir
~~~

- `ir/` 和 `ir.csv` 保存重建的 TTIR 与逐形状、逐阶段的 SHA-256 索引。
- `measurements.csv` 和 `repeat.csv` 分别对应主测和独立进程复测。两轮都使用各自归档的种子、完整启动序列、数值参考和输出保护区检验。编译产物须符合归档的 npubin 哈希、grid、ABI 和 options。
- `raw/{main,repeat}/<算子>/<序号>.json` 保存本次执行的准确性、每轮次序和设备时间。各算子的计时协议按原始函数执行，包含对照 graph；A/A 中位数须在 0.97–1.03 内（见 `aa_valid`），运行时版本与设备记录于 `environment.json`。基线及优化耗时各自取轮中位数，每个形状的加速比取配对比例的中位数。报告的算术、几何平均使用主测内 `in_summary=1` 的 349 行。
- `baseline_kind=previous` 对应报告的 30 个 † 行。LayerNorm dX 和 NormQuant 的宽行原始基线在历史实验中超出片上缓冲区，对照为可运行的前一版本。`baseline_kind=matched` 对应 31 个 MM 形状。

## 按算子查看实验

每个算子目录提供 `original_triton.py`、`baseline.ttir`、`optimized.ttir` 和 `report.md`。顶层 TTIR 是代表配置。按输入形状查找具体版本、归并等后续阶段以及对应的原始计时，请打开该算子的 `ttir/README.md`。算子专属实验归档在各自的 `tmp/` 下。

| 算子报告 | 性能 shape 数 | 分组及阶段 |
|---|---:|---|
| [LayerNorm 前向](layer_norm/report.md) | 30 | [TTIR 与原始记录](layer_norm/ttir/README.md) |
| [Mean](mean/report.md) | 30 | [TTIR 与原始记录](mean/ttir/README.md) |
| [VarMean](var_mean/report.md) | 30 | [TTIR 与原始记录](var_mean/ttir/README.md) |
| [MM](mm/report.md) | 31 | [TTIR 与原始记录](mm/ttir/README.md) |
| [Sum](sum/report.md) | 30 | [TTIR 与原始记录](sum/ttir/README.md) |
| [LogSumExp](logsumexp/report.md) | 30 | [TTIR 与原始记录](logsumexp/ttir/README.md) |
| [Vector Add](vector_add/report.md) | 16 | [TTIR 与原始记录](vector_add/ttir/README.md) |
| [LayerNorm 反向 dX](layer_norm_backward_dx/report.md) | 30 | [TTIR 与原始记录](layer_norm_backward_dx/ttir/README.md) |
| [INT4 GEMM](int4_gemm/report.md) | 30 | [TTIR 与原始记录](int4_gemm/ttir/README.md) |
| [MoE Routing](moe_routing/report.md) | 30 | [TTIR 与原始记录](moe_routing/ttir/README.md) |
| [残差 RMSNorm + INT8 量化](norm_quant/report.md) | 30 | [TTIR 与原始记录](norm_quant/ttir/README.md) |
| [Attention dK/dV](attention_dkdv/report.md) | 32 | [TTIR 与原始记录](attention_dkdv/ttir/README.md) |
| [Partial Top-K](partial_topk/report.md) | 30 | [TTIR 与原始记录](partial_topk/ttir/README.md) |

## 复现实验

冻结输入来自同仓库的 [H100 算子归档](../H100/README.md)和[测试 shape 清单](../H100/complex_suite/operator_details.csv)。公共编译和测量脚本位于 [experiments/](experiments/)。在本平台目录用 [replay.sh](replay.sh) 启动时，脚本从 `experiments/` 读取旧版清单记录的相对路径。

[早期实验报告](experiments/report.md)给出 13 个算子的主测、复测及未通过的检查。[逐点索引](experiments/shape_results.json)按 H100 顺序列出 379 个 shape、实际执行的各阶段 TTIR 和原始记录。候选和失败记录保存在各自的版本目录。适用范围见[契约](contract.md)。

生成总报告可在本平台目录运行 `./replay.sh python build_all_report_v1.py`。更新总报告后，用 `./replay.sh python build_operator_catalog.py` 同步各算子报告与 TTIR 索引，或加 `--check` 只读核验。在设备上回放时，先用 `npu-smi info` 选择空闲物理芯片。下面保留早期版本的回放示例，每轮写入独立结果目录。

~~~bash
cd /root/ops-ttir-dev/ascend
export ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
./replay.sh python freeze.py
./replay.sh python summarize.py
./replay.sh python replay_case.py mm 0 mm_even_k_single
./replay.sh python replay_matrix.py main /tmp/ascend-mean-main --op mean
./replay.sh python replay_matrix.py repeat /tmp/ascend-mean-repeat --op mean
./replay.sh python replay_matrix.py main /tmp/ascend-dx-wide --op layer_norm_backward_dx --index 15
~~~

要重测当前 MM 报告所选的 K=256 版本，可在同一目录运行 `./replay.sh python -m mm_tiles_v1.measure main k256 --indices 0 --output /tmp/mm-k256-rerun`。其余最终候选见上表各算子索引。

早期实验的 `replay_matrix.py` 省略算子时重跑全矩阵。349 个点分别从配对的文件编译同一后端并测量。其余 30 点重编译分块候选并对照 CPU 参考值。main 和 repeat 使用独立进程和不同种子。MM 读取每个 shape 的原教程配置搜索结果。NPU graph 计时覆盖全部阶段，不含分配、编译或参考值计算。大核 MM 和 INT4 的每个 graph 含 1 次算子调用，其余为 16 次。各版本使用相同 graph 大小，按预估耗时确定 replay 次数。LayerNorm 反向的最终计时采用归档 JSON 的 3 轮 × 10ms。

源路径、TTIR 文件路径的解码 IR 和 npubin 哈希在 baseline 记录中。文件前端注册 Ascend 目标属性，并在核对 IR 的参数类型后使用源码 launcher 的 ABI 拼写。H100 的 CUDA 工具链和设备指标在本机对应为 FlagTree、毕昇编译器、NPU graph 和 MindStudio。[实际环境](environment.json)记录编译器与运行库各自的路径。设备频率未锁定或逐点核验，历史记录只包含运行时可见的物理设备号，后置设备快照不能充当逐点遥测。

参考的 FlagGems 版本为 d8dd76860470685354a13bef3b01695cb1e27883。大行归约参考[昇腾 RMSNorm INT8 的按列分块](https://github.com/flagos-ai/FlagGems/blob/d8dd76860470685354a13bef3b01695cb1e27883/src/flag_gems/runtime/backend/_ascend/ops/rms_norm_w8a16_int8.py)，MM 参考[昇腾 MM 的 EVEN_K 路径](https://github.com/flagos-ai/FlagGems/blob/d8dd76860470685354a13bef3b01695cb1e27883/src/flag_gems/runtime/backend/_ascend/ops/mm.py)。源级适配只有 MoE 的 CANN tanh 和 NormQuant 的 CANN rint。INT4 的昇腾分块及缓冲选项、attention 的 key 分块及部分归约配置属于基线配置，配对候选使用相同选项。稀疏尾部和缓冲区容量失败保留在原 shape 上。

stress.py 对 Mean 读取归档全部 42 个 shape 和 8 种分布，对 LayerNorm 使用 H100 原 full 与 round2-boundaries 用例生成器，对 INT4 使用 5 种分布和 30 个性能 shape。sanitizer.py 在单独进程检查代表用例，LayerNorm 前向和反向缩小行数以限制插桩开销。结果逐阶段记录工具是否实际运行、报告是否无告警以及插桩后的数值检查。报告中的研究候选均需结合这些限制解读。
