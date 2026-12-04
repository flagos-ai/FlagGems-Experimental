# 论文性能表的参考值

[逐点表](cases.csv)收录 H100 和昇腾 910C 各 13 个算子、379 个形状的首次完整主测。[算子汇总](summary.csv)收录 26 组算术平均和几何平均。各形状的延迟单位为 µs，取同组样本的中位数，加速比取同一轮基线延迟除以优化延迟后的中位数。分别对两个延迟中位数求比值，可能得到不同的数字。

在仓库根目录执行以下命令即可离线复核。它读取归档的逐轮计时和冻结的形状矩阵，重算逐点耗时、加速比和算子均值，核对两份总报告、各算子报告的性能表和两份 CSV。命令只需 Python 标准库。重建 CSV 使用 `--write`。设备重测入口见[仓库说明](../README.md)。

```sh
python reference/build.py --check
```

## 逐点表字段

| 字段 | 含义 |
|---|---|
| `platform,operator,case_index` | 联合主键。平台取 `h100`、`ascend`，算子名与平台目录一致。序号按各算子的报告表从 0 开始。 |
| `shape` | JSON 数组。维度次序见对应表头。Attention 最后一项是布尔值 `causal`。 |
| `baseline_us,optimized_us,speedup` | 与报告显示精度一致的基线耗时、优化耗时与配对加速比（4、4、6 位小数）。完整精度和逐轮时序可在 `timing_record` 中核对。 |
| `baseline_kind` | `original` 表示算子报告指定的初始基线；`matched` 表示 H100 MM 的 host-descriptor ABI 匹配基线或 910C MM 的块加载修复基线；`previous` 表示该形状可运行的前一版本。 |
| `in_summary` | 1 表示该形状计入报告的两种算子均值。 |
| `report_marker,timer_valid` | 原表脚注符号和历史主测的计时控制结果（1/0）。计时控制按原实验的检查方式判定。 |
| `report,report_line` | 仓库内的总报告路径和从 1 起算的对应行号。 |
| `timing_record,accuracy_record` | 仓库内的主测与数值校验记录。910C 每个形状有独立文件。H100 多个形状可能共享记录，部分融合算子的校验与计时保存在同一文件中。 |

## 平均值和历史限制

- `summary.csv` 中 `speedup` 是几何平均，`arithmetic_speedup` 是算术平均。两者均从未舍入的逐点配对比值等权计算。`included_cases/total_cases` 给出实际分母与总形状数。两个平台的总报告均按算子展示均值。
- 910C LayerNorm dX 与 Residual RMSNorm + INT8 各有 15 个宽行的原始基线编译时超出片上缓冲区容量。原表标记 `†`，展示该点相对可运行前一版本的**增量**加速比。这 30 个点保留完整的耗时和比值，`in_summary=0`，两个算子的均值分母均为 15。[910C 总报告](../ascend/all_report_910c.md)
- H100 MM 表中的候选均为 `host_pid`。31 点几何平均 1.049177× 包含 7 个计时控制无效的 `‡` 点。原报告给出 B 级性能证据，racecheck 记录 72 条警告。910C MM 主测中的 640³、768³ 也超出 ±3% 的 A/A 范围，独立复测的 A/A 通过。两张表的 `timer_valid=0` 合计 9 点，按原报告口径保留在相应均值中。[H100 MM](../H100/mm/report.md) · [910C MM](../ascend/mm/report.md)
- 数值对照由各算子的输入域、输出和容差定义，`timer_valid` 仅反映计时控制。数值误差、越界、竞争和设备工具覆盖范围应分别查阅对应算子的原报告和验证记录。[H100 实验要求](../H100/TTIR_EXPERIMENT_REQUIREMENTS.md) · [910C 实验契约](../ascend/contract.md)

早期实验、各轮搜索、源码回写、逐步消融和独立复测另见平台档案。参考表采用两份平台总报告用于逐点比较的主测数据。[H100 总报告](../H100/all_report_h100.md) · [910C 总报告](../ascend/all_report_910c.md)
