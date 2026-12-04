"""Publish measured ratios and a per-shape index of the actual two-stage TTIR files."""

import json
import os
import statistics

from freeze import H100_ROOT

from .evidence import HERE, ROOT, aggregate, entries, read

VARIANT = "tie_fast_v2"


def link(artifact, directory):
    return os.path.relpath((HERE / artifact["file"]).resolve(), directory.resolve())


def main():
    rows = entries(VARIANT)
    audit = aggregate(rows)
    folder = HERE / "topk_r5_local/results/distributions_tie_v2"
    distributions = {}
    for p in sorted(folder.glob("*.json")):
        rec = read(p)
        assert rec["variant"] == VARIANT and rec["shape"] == [16, 262144, 8]
        assert len(rec["raw"]) == 7 and all(
            not any(v["errors"].values()) and v["guards"]
            for v in rec["correctness"].values()
        )
        measured = statistics.median(
            r["us"]["parent"] / r["us"]["candidate"] for r in rec["raw"]
        )
        assert rec["speedup"] == measured
        distributions[rec["distribution"]] = measured
    assert len(distributions) == 6
    validation = ROOT / "checks" / VARIANT
    suites = {
        name: read(validation / filename)
        for name, filename in (
            ("matrix", "summary.json"),
            ("prefix", "prefix_summary.json"),
            ("ties", "ties_summary.json"),
        )
    }
    assert [s["checked"] for s in suites.values()] == [270, 15, 15]
    assert all(s["checked"] == s["passed"] for s in suites.values())
    witnesses = sorted((HERE / "topk_r5_alt/tie_witness").glob("*.json"))
    assert len(witnesses) == 27
    for path in witnesses:
        w = read(path)
        assert (
            w["passed"]
            and w["guards"]
            and w["inputs_unchanged"]
            and not any(w["errors"].values())
        )
        for stage, tested in zip(
            rows[w["index"]]["main"]["stages"], w["artifacts"], strict=True
        ):
            assert tested["npubin"] == stage["candidate"]["npubin"]
            assert tested["sha256"] == stage["candidate"]["ttir"]
    result = dict(
        validation=dict(
            suites={name: s["passed"] for name, s in suites.items()},
            extra_witnesses=len(witnesses),
            tools=suites["matrix"]["tools"],
        ),
        variant=VARIANT,
        protocol="7 rounds, 20 ms, 16 complete two-stage calls per graph",
        distributions_vs_previous=distributions,
        timing=audit,
    )
    (ROOT / "results" / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    directory = ROOT / "ttir"
    directory.mkdir(exist_ok=True)
    index = [
        "# Partial Top-K 的两阶段 TTIR",
        "",
        "两个阶段分别写出局部及最终的 FP32 值和 INT32 列号。表中链接到各次设备计时实际编译的文件，"
        "每个文件的哈希、ABI、编译选项及启动 grid 可在对应的主测记录中核查。",
        "",
        "| (M, N, K) | 初始局部 / 归并 | 上一版局部 / 归并 | 本轮局部 / 归并 | 主测配对记录 |",
        "|---|---|---|---|---|",
    ]
    for e in rows:
        stages = e["main"]["stages"]
        versions = [
            " · ".join(
                f"[{name}]({link(s[label], directory)})"
                for name, s in zip(("局部", "归并"), stages, strict=True)
            )
            for label in ("original", "parent", "candidate")
        ]
        index.append(
            f"| {tuple(e['shape'])} | "
            + " | ".join(versions)
            + f" | [样本](../results/{VARIANT}/main/{e['index']:02}.json) |"
        )
    (directory / "README.md").write_text("\n".join(index) + "\n")
    for filename, artifact in (
        ("baseline.ttir", rows[15]["main"]["stages"][0]["original"]),
        ("optimized.ttir", rows[15]["main"]["stages"][0]["candidate"]),
    ):
        path = ROOT / filename
        if not path.is_symlink():
            path.symlink_to(link(artifact, ROOT))
        assert path.resolve() == (HERE / artifact["file"]).resolve()
    src = ROOT / "original_triton.py"
    h100_source = H100_ROOT / "partial_topk/original_triton.py"
    if not src.is_symlink():
        src.symlink_to(os.path.relpath(h100_source, ROOT.resolve()))
    assert src.resolve() == h100_source.resolve() and src.is_file()


if __name__ == "__main__":
    main()
