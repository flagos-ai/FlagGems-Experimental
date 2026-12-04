# H100 真机验证

这次完整回放从干净的 Linux checkout 启动，使用迁移后的 Python 环境。每个 H100 worker 编译由冻结基线和补丁重建的 TTIR，执行数值验证并测量完整启动序列。使用原主测 GPU 的 UUID 分配任务，最多七张独立 GPU 同时工作。单卡内逐算子串行。

```bash
python reproduce.py --platform h100 --device original --jobs 7
```

性能运行使用提交 `38a080fb883d6bbd2aa01315fd571e9cfd828af1`，历时 28 分 31 秒。每项相对误差的验收门限在测量前设为 5%。论文原表可通过 `python reproduce.py --archive-only` 从原始样本按发表精度重算。[同次运行记录](h100/run.json) · [论文参考表](../reference/cases.csv)

| 检查 | 达标数量 | 最大相对偏差 |
|---|---:|---:|
| 数值对照 | 379/379 | 采用各算子原数值判据 |
| 基线时延 | 343/379 | 7.48% |
| 优化时延 | 344/379 | 6.92% |
| 逐形状配对加速比 | 379/379 | 4.82% |
| 每算子算术平均加速比 | 13/13 | 0.93% |
| 每算子几何平均加速比 | 13/13 | 0.84% |

321/379 个形状同时通过数值对照、计时控制和三项性能门限，整轮状态为 `did_not_match`。47 个形状的基线或优化时延超差；另有 11 个 MM 形状的时延和加速比均在门限内，但计时控制无效。表中保留全部 31 个 MM 形状用于与原表同分母比较。运行中缺测、重复和算子进程异常均为零。[逐点偏差与原因](h100/comparison.csv) · [每算子的均值与覆盖数](h100/summary.csv)

解压 `evidence.zip` 可按形状复算同轮时延比值的中位数。公开包收录每个算子的测量表、所选两臂的逐轮样本、数值验证摘录及完整原始文件的 SHA-256。由 `python scripts/export_verification.py RUN_DIR NEW_DIR` 导出，导出时重新核对 379 行与 13 个均值汇总。[证据包](h100/evidence.zip) · [文件指纹与字段说明](h100/README.md) · [来源索引](h100/index.json)

Harness 两个 LayerNorm 行宽的独立留出回放与时钟补测分别归档。正式矩阵的每个形状都来自上述同一次运行。[Harness 两点结果](h100-harness/paper_comparison.csv) · [跨卡与频率补测](../docs/h100-repeatability.md)
