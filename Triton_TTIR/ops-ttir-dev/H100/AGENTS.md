# H100 TTIR experiments

以下路径相对本平台目录 `H100/`。

- 跨算子复用的优化知识在 `knowledge/`：动手前读 `knowledge/ttir-model.md`（TTIR 能控制什么），选候选查 `knowledge/techniques.md`，失败时查 `knowledge/failure-patterns.md`，引用数字前核对 `knowledge/evidence-index.md`。已有结论必须标证据等级（A/B/C/D），B 级初筛数字不可写成最终加速比。
- 当前实验文档是 `layer_norm/tmp/history/optimization_plan.md`。先读契约，再运行实验。
- 不修改 `layer_norm/original_triton.py`、上游快照或顶层 `baseline.ttir` 指向的冻结文件；新优化只能直接改 TTIR。
- 同名候选不可静默重写。失败候选和结果保留，用新版本名修正。
- 固定官方 Triton 环境 `/root/venvs/ir-ops-dev/bin/python`。先隔离空闲 GPU；同一设备不并行跑 benchmark/sanitizer/其他 GPU 任务。
- 所有候选先正确性后性能；计时必须对照同路径重编译的 baseline，记录全部配对样本和 IR 哈希。
- 本轮 FP16、N/stride 都为 16 的倍数、无别名。新增范围/dtype 必须单独声明和验证，不能外推现有结论。
- Python 参考计算仅用于测试；候选 launch 仅使用从 TTIR 编译的 kernel。
- 提交前 `pre-commit run --all-files`。教程提取文件为冻结源码，已排除格式化。

- 每次主实验先运行 `verify_pipeline.py`：baseline.ttir 与 optimized.ttir 同用 Triton 3.7.0 原生后端，baseline 的 LLVM/PTX/cubin 必须与教程源码路径一致。禁止混入独立 llc 路径。`common.compile_ir` 会拒绝系统环境、FlagTree/FlagPrism 或错误 Triton 版本。

- 每项实验顶层保留 `original_triton.py`、`baseline.ttir`、`optimized.ttir` 和 `report.md`。脚本与原始证据放入 `tmp/`。多配置或多阶段时，按冻结清单在算子目录的 `ttir/` 中展示各组及各阶段，`ttir/README.md` 列出 shape 对应的实际文件。顶层配对仅作代表样例，报告须链接完整索引。归档脚本在本平台目录下使用 `./replay.sh` 复现。
