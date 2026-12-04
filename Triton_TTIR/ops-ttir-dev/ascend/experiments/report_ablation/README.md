# 910C 分步消融复现

在与总报告相同的 FlagTree、CANN 和 torch_npu 环境中运行。择一空闲芯片设置 `ASCEND_RT_VISIBLE_DEVICES`，同芯片各命令依次运行。脚本重编译 TTIR，在相同输入上逐版本校验公开输出及保护区，然后交错计时。输出 JSON 保留执行顺序、各版本微秒数、图大小、编译文件与二进制哈希。多阶段算子计完整调用。[910C 总报告](../../all_report_910c.md) · [环境记录](../../environment.json)

从仓库根目录执行以下命令可重跑两轮。每个 mode 使用独立 Python 进程，每轮用不同种子生成输入和计时顺序；结果写入新目录。

```bash
cd ascend/experiments
export ASCEND_RT_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
run_dir=$(mktemp -d /tmp/910c-ablation-XXXXXX)
for mode in main repeat; do
    for op in attention_dkdv int4_gemm moe_routing norm_quant; do
        python -m report_ablation.complex.measure "$op" "$mode" --output "$run_dir/complex" || exit 1
    done
    python -m report_ablation.reductions.run "$mode" mean sum logsumexp var_mean --output "$run_dir/reductions" || exit 1
    for op in layer_norm layer_norm_backward_dx; do
        python -m report_ablation.layernorm.run "$op" "$mode" --out "$run_dir/layernorm" || exit 1
    done
    for op in vector_add mm; do
        python -m report_ablation.memory.measure "$op" "$mode" --output "$run_dir/memory" || exit 1
    done
    python -m report_ablation.topk.measure "$mode" --output "$run_dir/topk" || exit 1
    for dist in all_equal integer_ties mixed_zero; do
        python -m report_ablation.topk.measure "$mode" --distribution "$dist" --output "$run_dir/topk" || exit 1
    done
    python -m report_ablation.reductions.method_steps "$mode" --output "$run_dir/reduction-steps" || exit 1
    python -m report_ablation.complex.measure int4_gemm "$mode" --split-int4 --output "$run_dir/int4-steps" || exit 1
done
```

| 算子 | 每轮 shape 数 | graph 内完整调用次数 | 随机轮次 × 每轮目标 |
|---|---:|---:|---|
| Attention dK/dV、NormQuant | 各 5 | 16 | 7 × 20 ms |
| INT4 GEMM | 4 | 1 | 7 × 20 ms |
| MoE Routing | 4 | 16 | 5 × 10 ms |
| Mean、Sum、LogSumExp、VarMean | 5、5、7、8 | 16 | 7 × 20 ms |
| LayerNorm 前向、dX | 各 30 | 16 | 7 × 10 ms |
| MM | 31 | 边长 <1024 时 16，其余 1 | 7 × 15 ms |
| VectorAdd | 16 | 16 | 7 × 15 ms |
| Partial Top-K | 全部 30 点，另在 index 15 复核三种并列输入 | 16 | 7 × 20 ms |

Top-K 的六版本实验从初始基线及上一稳定版出发，依次拆开单块调度、按 K 项写回、带边界检查的前缀排序、并列最大值处理。计时包含局部选择和归并。额外的 Mean / VarMean 和 INT4 中间版分别从同一组代表 shape 中取 3 / 3 和 4 点，直接比较地址、掩码、重载或参数加载宽度的变化。

每个 shape 的 A/A 控制使用同一起点 kernel、独立捕获的 graph。各节说明越过 ±3% 的点和对应增量的解释范围。Mean、Sum、VarMean 合计四个点，MoE 一个点及 VectorAdd 两个点有额外种子复核，dX 的 N=6144 另有一次同种子跨芯片复核。这些复核均保留在主测和复测以外。[归约复核](reductions/results/confirm) · [MoE 复核](complex/results/confirm) · [VectorAdd 复核](../../vector_add/tmp/report_ablation/memory/results/confirm) · [dX 复核](layernorm/aa_recheck)

MM 在发现同芯片有另一项任务后，在空闲芯片 7 上从头重跑两轮。dX 扩充矩阵时与该任务时间相邻的 6 个宽度在芯片 9 上以相同种子重测，其余正式 dX 样本来自芯片 3。同一进程内相邻版本始终使用相同的图大小、芯片和输入。[dX 排除样本](layernorm/excluded_contention) · [MM 有效样本](../../mm/tmp/report_ablation/memory/results)

在 `ascend/experiments/` 内运行 `python -m report_ablation.evidence` 可离线核验归档的 shape 覆盖、数值检查标志、逐轮标签、A/A 比值、TTIR 哈希和主复测产物一致性。运行 `python build_all_report_v1.py` 从归档结果和每算子的 Markdown 片段重建总报告。
