# TTIR 优化 Harness

[English README](README.md)

给定 Triton 源码和 shape，Harness 先实测原始 kernel，导出 `baseline.ttir`，再检查该文件能否按相同的 ABI、grid 和编译选项复现源码路径。后续候选直接从 TTIR 文件编译和启动。正确性与两次独立配对计时均通过后，改动才进入 `optimized.ttir`。

## 安装与首次验证

在 Linux 和 Python 3.10+ 上，从 checkout 安装。真机运行需在同一 Python 环境准备 PyTorch、NumPy 和对应设备的 Triton 工具链。昇腾还需配套的 `torch_npu` 和支持昇腾的 Triton 发行版。早期版本在 910C 上运行过，当前测量协议已在 NVIDIA H100、Triton 3.7.0 上验证。

```sh
python -m pip install .
ttir-harness init --name vector-smoke --source examples/vector_add.py --shape 4097
ttir-harness finish --name vector-smoke --reason '验证源码基线和 TTIR 文件回放'
ttir-harness replay --name vector-smoke --seed 1091
```

这个[向量加法示例](examples/vector_add.py)带有独立的 CPU 参考实现，4097 个元素会覆盖最后一个不满的 tile。上述命令可以在没有模型账号的设备上运行。配置好 Codex CLI 后，用新的会话名启动 Agent 优化：

```sh
ttir-harness optimize --name vector-search --source examples/vector_add.py --shape 4097 --max-rounds 5
```

## 数据位置

`--name` 按名称访问用户数据目录下的会话。默认数据目录为 `~/.local/state/ttir-harness`，也支持 `XDG_STATE_HOME` 和优先级更高的 `TTIR_HARNESS_HOME`。实验在其中的 `runs/<名称>/`，用户知识和新收录的案例在 `knowledge/`。显式指定目录可使用 `--run /外部路径` 和 `--knowledge-dir /外部知识库`。内置规则随 Python 包只读安装。

每个 run 都包含源码快照、`source_baseline.json`、`baseline.ttir`、各轮改动与原始样本、`optimized.ttir` 和 `report.md`。提交的 Triton 源码实现通过该测试输入的 oracle 后，还会生成 `optimized_triton.py`。报告另列源码与候选的机器码是否一致。

## 接入自己的算子

- 源码提供唯一的 `@triton.jit` 入口，或用 `--kernel` 指定。可在同一文件、旁边的 `<文件名>_case.py` 或通过 `--case` 提供 `build(shape, device, seed)`。它返回 [Case](ttir_harness/__init__.py)，声明全部参数、grid、输出、独立参考值、容差和重置方法。缺少适配器时默认 Agent 可尝试从源码推断，并记录假设。
- `context` 给 Agent 当前父版本及测量反馈。连续两次没有收益，或通过 `stalled` 明确给出停滞原因后，才加入知识卡。使用 `try` 提交 TTIR 与方法描述，`finish` 复测最终选择，`drive` 可继续中断的自动规划。
- 默认优化流程使用已配置的 Codex CLI。`--agent` 可对接其它提案程序；也可以直接提交本地文件。设备 worker 会执行提供的 Python 源码、case 和源码复现代码。

[代码结构、Agent 协议与测量口径](DESIGN.md) · [开发与测试](README.md#development)

## 论文实验与复现

用 `--knowledge-mode off|adaptive|always` 分别运行三种知识暴露策略。每次自动提案保留上下文、响应、规划耗时与轮数上限。预先列出的 shape 可用 `ttir-harness summarize --manifest matrix.json` 汇总。未完成、初始化失败和最终保留基线的点都占一个名额。用现有 H100 归档在两种行宽上复测 LayerNorm、核对原始样本及设计知识消融的命令见[实验指南](docs/evaluation.md)。
