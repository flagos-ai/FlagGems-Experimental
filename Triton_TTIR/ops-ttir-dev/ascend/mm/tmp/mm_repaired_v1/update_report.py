"""Replace MM's historical degraded-baseline metric with the fresh repaired baseline."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
summary = json.loads((ROOT / "results" / "summary.json").read_text())
rows = [
    json.loads(p.read_text())
    for p in sorted((ROOT / "results" / "main").glob("*.json"))
]


# This experiment predates the consolidated report generator. Only its legacy
# report layout supports replacing the old MM section.
def update_legacy_report(report, rows, summary):
    s = report.read_text()
    if not any(h in s for h in ("### MM的已确认解释", "### MM的基线重建与额外优化")):
        return
    s = s.replace(
        "MM约766×来自教程地址回绕造成的加载退化；",
        "MM已在Triton源码修复地址回绕加载退化，重新导出基线；额外TTIR候选未显示稳定收益，最终回退修复后基线；",
    )
    s = s.replace(
        "MM另有代表矩阵对照、两轮完整矩阵的源码复现和地址表达消融。",
        "MM另有代表矩阵对照、源码复现和地址表达消融；本次基于修复源码重新导出的基线完成31点主复测及54项边界验证。",
    )
    s = s.replace(
        "相对各算子最初Ascend源码基线，同路径编译；",
        "相对各算子最初Ascend源码基线（MM改为修复后的源码基线），同路径编译；",
    )
    s = s.replace(
        "相对初始Ascend基线；只在有原始基线的点上计算。",
        "相对初始Ascend基线，MM使用本次修复后基线；只在有对应基线的点上计算。",
    )
    s = s.replace(
        "| MM（退化基线恢复） | 765.194853× | 31/31 |",
        "| MM（修复后基线，回退） | 1.000000× | 31/31 |",
    )
    mem = sum(
        r["passed"]
        for r in summary["sanitizer"]
        if r["label"] == "baseline" and r["mode"] == "memcheck"
    )
    race = sum(
        r["passed"]
        for r in summary["sanitizer"]
        if r["label"] == "baseline" and r["mode"] == "racecheck"
    )
    s = s.replace(
        "| MM（退化基线恢复） | 36/36 | 1/1 | 1/1 | 约766×是恢复退化教程基线；源码可复现，地址取余是已消融触发因素，中大矩阵仍慢于torch.mm。 |",
        f"| MM（修复后基线，回退） | 54/54 | {mem}/1 | {race}/1 | 修复源码重新导出基线，31点两轮通过；两次K展开未晋级，工具结果为本次新基线256³代表配置。 |",
    )
    a = s.index(
        "### MM的已确认解释"
        if "### MM的已确认解释" in s
        else "### MM的基线重建与额外优化"
    )
    b = s.index("\n## 复核说明", a)
    s = s[:a] + """### MM的基线重建与额外优化

本次将输入加载改为二维块指针，在Triton源码修复退化，然后重新生成baseline.ttir。
保留原分组program映射、逐点tile/grid/options、FP16输入输出及FP32累加，使用二维boundary_check和零填充处理边缘。
修复版和TTIR文件路径在全部31点、两个独立进程中生成相同ttadapter、bcmlir及npubin，数值输出一致。历史约765.19×只描述相对退化教程的恢复，本次不再将它计作TTIR优化收益。

本次尝试运行时整除分支省去加载边界检查（数值失败），以及带尾部累加分支的两次K展开（编译失败）。
无分支两次K展开保留完整加载边界检查，对奇数K块补一个零块；其主测与复测几何平均分别为0.993868×、0.994835×，未显示稳定收益，最终回退修复后基线。
1.000000×表示选用同一个修复后kernel，不是重新测得的性能提升。两轮独立捕获基线A/A均31/31在±3%内，仍不能据此把约0.5%的差异解释为确定退化机制。

[修复源码、完整TTIR索引和复现说明](mm/tmp/mm_repaired_v1/report.md) · [全部样本及汇总](mm/tmp/mm_repaired_v1/results/summary.json)。
本次没有重新配对torch.mm，旧的厂商对照不代表新一轮计时。
""" + s[b:]
    a = s.index("### MM（")
    b = s.index("\n### MoE Routing", a)
    section = """### MM（修复后基线，额外候选未晋级）

基线来源：Triton矩阵乘教程的修复版源码，输入使用tl.make_block_ptr、二维boundary_check和零填充，已在源码层消除加载退化。
Shape为(M,N,K)，A[M,K]×B[K,N]，FP16输入输出、FP32点积累加。连续、无别名输入，内维stride=1；附加验证包含行填充跨度、矩形、分组边界与非整K块，尺寸和跨度仍限制为16的倍数。
CPU FP32矩阵乘法后舍入FP16参考，atol=0.01、rtol=0.001。

基线按原冻结配置从修复源码重新导出，文件入口和源码的下游IR及npubin完全相同。额外TTIR候选为无分支两次K展开，全部点正确且输出一致，但主测0.993868×、复测0.994835×，未显示稳定收益，最终不晋级。
54/54项专项检查通过新基线源码及候选的参考值、输出一致、输入不变、行填充与尾部canary。

计时：空闲物理芯片6，两个独立进程，7轮、每轮目标20ms、每图1次调用，随机交错配对；记录完整options、ABI、IR/二进制哈希及全部样本。基线控制graph独立捕获；A/A合格标准±3%，两轮均31/31合格。
证据为B级设备观测和C级编译结构，不外推到任意布局或全shape工具验收。

**最终相对修复后基线：1.000000×（回退）。** 下表展示本次主测修复后基线的时间；最终选用相同kernel，两列相同表示回退身份关系，并非额外独立配对样本。
候选的完整31点实际配对数据见[本次专项报告](mm/tmp/mm_repaired_v1/report.md)。

| Shape | 修复后基线时间（µs） | 最终版本时间（µs） | 最终加速比 |
|---|---:|---:|---:|
"""
    for r in rows:
        t = r["us"]["baseline"]
        section += f"| {tuple(r['shape'])} | {t:.4f} | {t:.4f} | 1.000000×（回退） |\n"
    s = s[:a] + section + s[b:]
    s = s.replace(
        "MM的高倍数反映退化教程基线的恢复；", "MM已使用修复后基线且额外候选未晋级；"
    )
    report.write_text(s)


update_legacy_report(ROOT.parents[2] / "all_report_910c.md", rows, summary)
checks = "\n".join(
    f"- {r['label']} {r['mode']}: {'严格通过' if r['passed'] else '未通过'}；命中目标={r['target_checked']}、输出校验={r['numerical_output']}、无告警={r['clean']}。"  # noqa: E501
    for r in summary["sanitizer"]
)
detail = (
    """# MM：修复Triton后重建基线并尝试TTIR优化

修复版使用公开二维块指针，保留教程分组映射、原冻结配置、FP16输入输出和FP32累加，边界加载检查M/N/K并零填充。内维stride=1，尺寸和stride为16的倍数、有限输入、无别名；不声明任意转置或跨步支持。
原教程快照、原基线和历史候选保持冻结。本轮授权修改源码，因此使用独立[repaired_triton.py](repaired_triton.py)重建Ascend基线，不改H100归档。

[代表baseline.ttir](baseline.ttir) · [最终optimized.ttir](optimized.ttir)
[全部配置TTIR](ttir/README.md) · [原始结果](results/summary.json)。
顶层optimized.ttir明确回退为baseline，未晋级失败或无稳定收益的候选。

31点主测和独立复测中，源码与文件的ttadapter、bcmlir、npubin哈希完全相同，完整输出逐位一致。54项矩形、分组边界、行跨度、非整K块、普通/零/抵消输入均通过参考、输入不变和canary。
编译缓存可能保留最初等价源码的loc，实际源码哈希另记录在每点JSON，不把调试loc当作源文件身份。

尝试和结论：

- guarded_loads_v1：运行时整除guard下省去加载边界检查，256³数值失败，65490/65536元素不符，最大绝对误差99.734375；未计时。具体后端原因未定位。
- unroll2_v2：带尾部累加分支的两次K展开，下游scf.for的iter_arg/yield地址空间ub/cc与gm不一致，编译失败；[编译日志](screen.log)。
- unroll2_padded_v3：无分支两次展开，奇数K块时利用完整boundary_check补零块，按原顺序FP32累加；31点正确，54项边界通过。
主测几何0.993868×、复测0.994835×，未显示稳定收益，保留修复后基线。A/A两轮31/31在±3%内。

工具仅覆盖本次256³配置，结果如下，不继承历史工具通过数：

"""
    + checks
    + """

计时为B级设备观测，静态结构为C级；不把代表工具配置等同于全矩阵验收。历史765.19×恢复倍数留在旧报告及退化诊断文档，不作为当前TTIR收益。本轮未重测torch.mm。

| Shape | 修复后基线（µs） | 展开候选（µs） | 同轮配对加速比 |
|---|---:|---:|---:|
"""
)
for r in rows:
    detail += f"| {tuple(r['shape'])} | {r['us']['baseline']:.4f} | {r['us']['candidate']:.4f} | {r['speedup']:.6f}× |\n"  # noqa: E501
detail += """
复现须先选择空闲物理芯片。重放已冻结的代表文件并验证完整输出：

```bash
cd /root/ops-ttir-dev/ascend/experiments
export ASCEND_RT_VISIBLE_DEVICES=6 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python mm_repaired_v1/check.py baseline
python mm_repaired_v1/check.py candidate
```

重新测量使用--output-root指定 experiments 内的新目录，已有结果会拒绝覆盖。两个独立进程依次执行：

```bash
python mm_repaired_v1/run.py main --output-root mm_repaired_rerun
python mm_repaired_v1/run.py repeat --output-root mm_repaired_rerun
```
"""
(ROOT / "report.md").write_text(detail)
