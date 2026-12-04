# partial top-k 两阶段稳定选择与逐位精度

第四轮候选 `tier_sign_v2` 保留全部局部 (value, id) 和最终 (value, id)。与第三轮父版本相比，30 个 H100 shape 的设备图配对几何平均为主测 **1.0106×**、独立复测 **1.0095×**；与最初的昇腾基线分别为 **1.0395×、1.0384×**。两轮 A/A 均合格 30/30。这些是 B 级性能观测。[逐点摘要](performance.csv) · [主测](../round4/results/tier_sign_v2/main) · [独立复测](../round4/results/tier_sign_v2/repeat)

## 改写与性能

局部选择把一个 program 的工作从一个 1024 列 tile 改为同时处理 4 或 8 个 tile，通过二维向量在各组内独立归约。局部输出、工作区形状、第二阶段输入以及最终输出保持原来的合同。两阶段均在最小 id 归约时用 32 位整数携带被选中元素的原始符号，其中高位是原始 id，最低位是符号。这样两种零以相同的数值参与稳定排序，写出时从获胜元素恢复其精确表示。精确 id 在本实验中小于 2^30，耗尽的局部位置独立输出 (-inf, INT_MAX)。[冻结计划](plan.md) · [改写及 grid 规则](edits.py) · [批量二维归约](batch.py)

| 局部执行方式 | shape | 对第三轮主测 | 对第三轮复测 |
|---|---:|---:|---:|
| 每 program 单 tile，低行数或稀疏尾块 | 15 | 0.9528× | 0.9519× |
| 每 program 4 tile | 4 | 1.1117× | 1.1117× |
| 每 program 8 tile | 11 | 1.0576× | 1.0560× |

批量配置合计 15 个点，配对几何平均为 1.0718× / 1.0706×。候选保留单块分支的符号精度成本。用于选择批量大小的早期测量和独立复测分别保留。

## 精度审计

独立 CPU 稳定排序直接从原输入取出获胜元素的 FP32 位模式。每个局部块和全局输出分别检查每一项 FP32 位和 int32 ID，另外比较数值、保护区与只读输入的位。九种分布覆盖随机数、全相等、整数并列、交替 ±0、正负次正规、最大/最小有限值及规格化边界、相邻浮点值、跨 tile 边界的并列最大值。稀疏尾行和 K=16 都在原 30 个 shape 内。范围为有限 FP32 输入。

| 候选 | shape × 分布 | 检查的局部/最终获胜项 | 局部/最终值位错误 | 局部/最终 ID 错误 | 用例通过 |
|---|---|---:|---:|---:|---:|
| 第三轮父版本，6 个不同 (N,K)，M=1 | 6×9 | 147528 / 504 | 8192 / 28 | 0 / 0 | 48/54 |
| 本轮 tier_sign_v2，全部性能 shape | 30×9 | 31423464 / 107352 | **0 / 0** | **0 / 0** | **270/270** |

父版本的 8220 处位差全部是混合 ±0 时的零符号；按数值比较均为相等。本轮全部 270 个压力输入的数值错误、输入改写及 canary 异常也均为零。[逐点精度](precision/tier_sign_v2) · [父版本审计](precision/round3_parent) · [CPU 位对照](precision.py)

## Profiler 与验收

Ascend Profiler 代表点的每个阶段各取 5 次启动耗时中位数：

| (M,N,K) | 局部阶段 父→候选 (µs) | 归并阶段 父→候选 (µs) |
|---|---:|---:|
| (64,262144,16)，8 tile | 3434.057 → 3069.103 | 37.922 → 38.461 |
| (64,1048576,8)，4 tile | 7004.640 → 5652.272 | 30.841 → 34.520 |

这两点的主要收益位于改写的局部阶段。MindStudio 的代表点 0（单 tile）实际检查到 `partial_select`，racecheck 和数值通过，memcheck 有寄存器复位告警；批量分支的状态以对应工具目录为准，性能候选继续保留 B 级。[Profiler 原始记录](../round4/profiles/tier_sign_v2) · [工具结果](../round4/sanitizer/tier_sign_v2)

## 其他候选

- 完全展开的 H100 sorted-list-head 候选 heads32_bits 和 heads64_bits 在单个局部程序的毕昇编译上耗时过长，保存进程 CPU 时间与生成的 MLIR 后主动终止。中间的头部游标循环候选触发 TritonToLinalgIncubated 的 BlockPtrAnalysis::parseSelect 断言。[编译快照](rejected) · [heads_loop 失败记录](../round4/results/heads_loop/main)
- 一次 64 位归约的 packed_loop 对代表 shape 0 和 4 仅为父版本 0.0154× 和 0.0079×，shape 1 未通过精度，shape 5 的宽归并超过片上 UB 限制。[四点记录](../round4/results/packed_loop/main)
- 早期 signed_id、batch4_sign 和 batch8_sign 版本保留向量右移提取符号的写法，部分稀疏尾块在常规数值对照即失败，signed_id 对 mixed_zero 和负次正规还会返回错误 id。宽 batch8 配置有 UB 超限。最终版本用整数负号比较和显式 select 产生 0/1 符号，并对最大负载收窄至 batch4。[早期精度](precision/signed_id) · [候选原始样本](../../../experiments/round4/results)

## 复现

从 `ascend/experiments/` 目录运行，先选择空闲设备。性能命令使用新输出目录。精度命令默认读取归档候选二进制哈希与 launch grid，并跳过已有记录；重新生成精度文件时在独立工作副本内移开已有 precision/tier_sign_v2 目录。

~~~bash
export ASCEND_RT_VISIBLE_DEVICES=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python round3_run.py main partial_topk round4_topk.edits tier_sign_v2 --round4 --output /tmp/topk-round4
python round3_run.py repeat partial_topk round4_topk.edits tier_sign_v2 --round4 --output /tmp/topk-round4
python -m round4_topk.precision tier_sign_v2 --indices $(seq 0 29)
~~~
