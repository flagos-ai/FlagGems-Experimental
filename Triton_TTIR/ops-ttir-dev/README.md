# TTIR 优化实验 · Paper artifact

本仓库提供每个测试形状的 Triton 源码、冻结基线、最终 TTIR、原始配对计时和论文表格。H100 和昇腾 910C 各有 13 个算子、379 个形状。根目录的 `reproduce.py` 是复现入口。

**For artifact evaluators.** On an idle H100 80 GB HBM3, activate the pinned Python environment and run the first command below, replacing `0` with your GPU index. It compiles and validates the published kernels, measures their device execution, and compares every shape and both operator means with the paper. The CPU-only command reconstructs the published tables from archived samples. [Environment and source provenance](docs/environment.md) · [H100 paper tables](H100/all_report_h100.md)

**H100 实测结果。** 数值对照通过 379/379。全部 379 个逐形状加速比与报告的偏差均小于 5%，各算子几何平均加速比的最大偏差为 0.84%。加入两项绝对时延和计时控制后，严格验收为 321/379。本次回放完整保留了超差及无效控制的形状。[真机验证与逐轮证据](verification/README.md)

## 在 H100 上复测

用 Git 克隆仓库以保留符号链接，按环境说明准备 Python 3.12、PyTorch 2.12.0+cu130 和官方 Triton 3.7.0。以下命令在一张空闲 GPU 上顺序运行全部 13 项。将 `0` 换成分配给实验的物理卡号。Attention dK/dV 采用报告规定的 1200 MHz SM 锁频，其驱动程序需要该卡的调频权限，结束时恢复自动频率。[环境安装与工具链哈希](docs/environment.md)

```bash
python reproduce.py --platform h100 --device 0
```

若在论文实验使用的同一台 H100 节点上，且已分配对应的空闲设备，可用 `--device original`。入口从主测证据解析各算子的物理 GPU UUID，按原卡执行。在多张原卡均空闲时，可加 `--jobs 7` 并行使用不同物理卡，每张卡的算子仍按顺序运行。在其他 H100 节点使用本机分配的卡号。部分算子的绝对时延对卡位敏感，例如归档中的 Partial Top-K 独立复测与主测相差约 7%。[原卡与独立复测记录](docs/h100-repeatability.md)

单独复测一个算子可加 `--operator layer_norm`。用 `--output-dir /path/to/new-run` 指定新目录。默认将结果写入 `runs/<时间戳>-<唯一后缀>/`。

| 运行产物 | 用途 |
|---|---|
| `reference/cases.csv`、`reference/summary.csv` | 本次从归档配对样本重新计算的论文表，含证据文件、报告行号和均值分母 |
| `h100-ir/` | 按形状和启动顺序索引的基线、最终 TTIR、SHA-256 及对应的选择证据 |
| `<算子>/measurements.csv` 及同目录下的原始记录 | 本次真机的基线与候选时延、逐轮样本、数值检查与计时控制 |
| `comparison.csv` | 对照每个形状的报告值、实测值、相对误差及失败原因 |
| `summary.csv`、`run.json` | 算术、几何平均加速比、实测覆盖率、运行参数及最终状态 |

逐点加速比取同轮基线时间与候选时间之比的中位数。两列时延各自取中位数。算子均值对报告矩阵内的形状等权计算。脚本默认以 **5% 相对误差** 分别检查基线时延、优化时延、逐点加速比以及算子均值。5% 是本复现入口采用的验收设置；可在运行前用 `--tolerance 0.05` 显式指定。缺测、数值失败、无效计时或超差会留下逐项记录并返回非零状态。H100 MM 使用同一 host-descriptor ABI 的匹配基线，31 点均计入已发表均值，其中 7 个点的历史计时控制失效。[统计口径与计时限制](reference/README.md) · [H100 MM 报告](H100/mm/report.md)

## 在 CPU 上复核论文数字

```bash
python reproduce.py --archive-only
```

此命令从归档主测的原始样本重算两份总报告的 758 行时延与加速比、26 组算子均值，按发表精度核对两份总报告及各算子报告，再写出 CSV。H100 用冻结基线和 91 份已发表候选的文本补丁重建全部最终 TTIR。逐形状索引记录 469 次基线阶段、454 次最终阶段，按 SHA-256 去重后共有 209 份 IR。每一项都核对历史选择记录，MM 和 Attention 还独立核对原始变换。910C 的最终改写也在 CPU 上重放，并逐阶段核对 TTIR 哈希。[可读的 H100 编辑](reference/edits/H100/README.md) · [逐点参考表](reference/cases.csv) · [均值和分母](reference/summary.csv)

## 与优化 Harness 的对应关系

论文表中的多阶段算子使用各自归档的完整启动序列。例如 H100 Sum 的某些形状将两次启动合并为一次，计时涵盖整个序列。配套 TTIR Harness 提供面向单个 kernel 的候选提交、数值验证、选择和独立回放。下面的命令在 H100 上用该 Harness 复评已发表的 LayerNorm 短行和长行候选；候选由归档回放程序提交，无需模型凭据。

```bash
git clone https://github.com/zhangjieBaai/ttir-harness.git ../ttir-harness
python reproduce.py --device 0 --harness-check ../ttir-harness
```

本次独立回放在 N=1024 和 N=15872 分别取得 **3.184403×** 和 **1.174803×**，与对应论文加速比相差 +0.42% 和 +0.63%。[逐点对照和原始计时](verification/h100-harness/paper_comparison.csv) · [留出回放摘要](verification/h100-harness/summary.json)

入口从 checkout 中读取修订 `857b0b9f418a024074e0c9973fb8057944f74779`，保留候选哈希、CPU 参考结果、留出种子 1091 的配对计时和与论文两行的差值。自动搜索和评测协议见配套仓库。[TTIR Harness](https://github.com/zhangjieBaai/ttir-harness/tree/857b0b9f418a024074e0c9973fb8057944f74779) · [两点实验协议](https://github.com/zhangjieBaai/ttir-harness/blob/857b0b9f418a024074e0c9973fb8057944f74779/docs/evaluation.md)

## 目录导航

| 平台 | 总报告 | 逐算子产物、实验协议和历史记录 |
|---|---|---|
| NVIDIA H100 | [H100 总报告](H100/all_report_h100.md) | [平台索引](H100/README.md) |
| 昇腾 910C | [910C 总报告](ascend/all_report_910c.md) | [平台索引](ascend/README.md) · [实验契约](ascend/contract.md) |

多配置算子的顶层 TTIR 是代表配置。各算子的 `ttir/README.md` 列出实际形状、配置族与阶段，`tmp/` 保存论文使用的原始证据、各轮候选及失败记录。两平台共用的上游源码和 H100 测试矩阵保留在 `H100/`。第三方版权声明和上游提交见[来源与许可](docs/environment.md)。
