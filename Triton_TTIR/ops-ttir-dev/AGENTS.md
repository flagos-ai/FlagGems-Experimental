# TTIR experiments

根目录的 `reproduce.py` 复核论文数据并启动真机回放，`reference/` 提供逐点参考值和对应证据。代码、IR、实验结果和报告按实际测量设备归档。

- NVIDIA H100 实验在 `H100/`。进入该目录工作，遵循 [H100 实验约定](H100/AGENTS.md)；源码、冻结 TTIR 与复现入口见 [平台说明](H100/README.md)。
- 昇腾 910C 实验在 `ascend/`。先读 [910C 实验契约](ascend/contract.md) 和 [平台说明](ascend/README.md)。各算子的入口与结果分别在 `ascend/<算子>/` 和 `ascend/<算子>/tmp/`，共用工具在 `ascend/experiments/`，使用 `ascend/replay.sh` 运行。`ascend/experiments/h100_port/` 属于在 910C 上执行的实验。
- 各平台保留原始测量和失败记录。新实验使用独立的候选及结果目录，报告中注明基线、覆盖范围和正确性边界。
