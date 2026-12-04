"""Verify raw paired measurements and build the shape-to-IR index."""

import json
import statistics
from pathlib import Path

from freeze import HERE, digest

TAGS = dict(
    mm="mm_even_k_single",
    int4_gemm="int4_single",
    attention_dkdv="flat_heads",
    partial_topk="topk_local",
    moe_routing="round2",
    norm_quant="round2",
    logsumexp="round2",
    layer_norm_backward_dx="dx_10ms",
)
NOTES = {
    "attention_dkdv": "合并连续 batch/head 偏移",
    "int4_gemm": "复用高低半字节的组索引",
    "layer_norm": "列分块从 8192 缩小到 2048",
    "layer_norm_backward_dx": "共用倒数，大行分块归约",
    "logsumexp": "缩窄索引",
    "mean": "缩窄地址偏移",
    "mm": "K 整除时省去两个输入掩码",
    "moe_routing": "位运算代替组索引除余",
    "norm_quant": "提取公共归一化因子，大行分块归约",
    "partial_topk": "展开局部筛选循环",
    "sum": "在两阶段内缩窄索引",
    "var_mean": "缩窄 Welford 内核索引",
    "vector_add": "整块使用无掩码加载和存储",
}


def load(path):
    return json.loads((HERE / path).read_text())


def ir(path, sha):
    assert digest((HERE / path).read_bytes()) == sha, path
    return str(path)


def shape_record(op, i, shape):
    tag = TAGS.get(op, "round1")
    base = "baseline_v3" if op == "logsumexp" else "baseline_v2"
    if op == "logsumexp" and i == 21:
        tag, base = "lse_tile256", "baseline_tile256"
    if op == "sum" and i == 0:
        tag = "sum_aa"
    bp = Path("results", base, op, f"{i:02}.json")
    br = load(bp)
    assert br["shape"] == shape
    row = dict(op=op, index=i, shape=shape, baseline_record=str(bp))
    if br["status"] != "PASS":
        assert op in ("norm_quant", "layer_norm_backward_dx")
        up = Path("results/lane_default_v1", op, f"{i:02}.json")
        u = load(up)
        assert (
            u["status"] == "CANDIDATE_ONLY"
            and u["shape"] == shape
            and u["checks"]["guards"]
        )
        folder = Path("ir", op, u["group"])
        return dict(
            **row,
            status="candidate_only",
            accuracy_record=str(up),
            stages=[
                dict(
                    source=ir(folder / "source_without_binary.ttir", u["source_ttir"]),
                    candidate=ir(folder / "lane_default_v1.ttir", u["candidate_ttir"]),
                )
            ],
        )
    for mode in ("main", "repeat"):
        rp = Path("results", tag, mode, op, f"{i:02}.json")
        r = load(rp)
        assert r["status"] == "MEASURED" and r["shape"] == shape, rp
        raw = r["raw"]
        assert len(raw) == r["rounds"]
        for s in raw:
            assert (
                sorted(s["order"])
                == sorted(s["us"])
                == ["baseline", "candidate", "control"]
            )
            assert all(v > 0 for v in s["us"].values())
        for key, denom in [("speedup", "candidate"), ("aa", "control")]:
            assert r[key] == statistics.median(
                s["us"]["baseline"] / s["us"][denom] for s in raw
            )
        assert all(r["accuracy"][k]["guards"] for k in ("baseline", "candidate"))
        stages = []
        for a, b in zip(br["stages"], r["stages"], strict=True):
            assert a["key"] == b["group"] and a["source"]["ttir"] == b["baseline"]
            assert (
                a["source"]["npubin"] == a["baseline"]["npubin"] == b["baseline_npubin"]
            )
            folder = Path("ir", op, b["group"])
            stages.append(
                dict(
                    baseline=ir(folder / "baseline.ttir", b["baseline"]),
                    candidate=ir(folder / (tag + ".ttir"), b["candidate"]),
                    binary=b["candidate_npubin"],
                )
            )
        if mode == "main":
            row.update(stages=stages, device=r["device"])
        else:
            assert row["stages"] == stages and row["device"] == r["device"]
        row[mode] = dict(record=str(rp), speedup=r["speedup"], aa=r["aa"])
    return dict(
        **row,
        status="paired",
        aa_valid=all(0.97 <= row[m]["aa"] <= 1.03 for m in ("main", "repeat")),
    )


def report():
    matrix = load("matrix.json")["operators"]
    lines = [
        "# 昇腾 910 的 13 算子 TTIR 实验",
        "",
        "测试点取自 H100 最终报告。表中是 B 级计时观测，每点取交错轮次配对比的中位数，再对 shape 取几何平均。"
        "A/A 列统计两次测量均在 [0.97, 1.03] 内的点，平均值保留配对点中的退步和控制偏离。",
        "",
        "| 算子 | H100 点数 | 两轮配对 | 仅候选正确性 | A/A 合格 | 主测 | 复测 | TTIR 改写 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    index = []
    for op, entry in matrix.items():
        rows = [shape_record(op, i, s) for i, s in enumerate(entry["shapes"])]
        paired = [r for r in rows if r["status"] == "paired"]
        geos = [
            statistics.geometric_mean(r[m]["speedup"] for r in paired)
            for m in ("main", "repeat")
        ]
        lines.append(
            f"| {op} | {len(rows)} | {len(paired)} | {len(rows)-len(paired)} | "
            f"{sum(r['aa_valid'] for r in paired)} | {geos[0]:.4f}× | {geos[1]:.4f}× | {NOTES[op]} |"
        )
        index.extend(rows)
    assert len(index) == 379
    (HERE / "shape_results.json").write_text(json.dumps(index, indent=2) + "\n")
    lines.extend(
        [
            "",
            "[第四轮五项优化与精度](round4/report.md) · "
            "[第三轮全 13 算子实验](round3/report.md) · [后续三项归一化优化实验](h100_port/report.md) · "
            "[逐点 TTIR、参数及原始样本](shape_results.json) · [冻结矩阵](matrix.json) · [复现](README.md)",
            "",
            "| 算子 | 额外压力用例两侧均通过 | 工具实际检查的阶段及模式 | 工具和数值均通过 |",
            "|---|---:|---:|---:|",
        ]
    )
    for op in matrix:
        stress = [
            json.loads(p.read_text())
            for p in (HERE / "results/stress_v1" / op).glob("*.json")
        ]
        sani = [
            json.loads(p.read_text())
            for p in (HERE / "results/sanitizer_v2").glob(op + "-*.json")
        ]
        stat = (
            f"{sum(r['passed'] for r in stress)}/{len(stress)}"
            if stress
            else "未做此套"
        )
        lines.append(
            f"| {op} | {stat} | {sum(r['target_checked'] for r in sani)}/{len(sani)} | "
            f"{sum(r['passed'] for r in sani)}/{len(sani)} |"
        )
    lines.extend(
        [
            "",
            "MindStudio 对代表配置检查。掩码寄存器告警、潜在竞争、工具缺少目标记录以及插桩输出错误均保留。"
            "INT4 报告 UB 上的潜在 WAR 冲突。Mean 的非对齐边界出现输出残留 sentinel。"
            "[压力验证](results/stress_v1) · [MindStudio](results/sanitizer_v2)",
            "",
            "LayerNorm 反向和 NormQuant 各有 15 个大行点的源码基线超过 UB 容量。"
            "1024 列分块候选在默认编译选项下通过参考值和尾部 canary，这 30 点没有基线耗时。"
            "当前未按 H100 全部验收条件晋级候选。",
        ]
    )
    (HERE / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    report()
