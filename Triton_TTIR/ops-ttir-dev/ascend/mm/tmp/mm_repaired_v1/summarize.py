"""Summarize fresh paired data; retain the repaired baseline when no gain is shown."""

import json
import math
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text())


def geo(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


summary = {}
for mode in ("main", "repeat"):
    rows = [read(p) for p in sorted((ROOT / "results" / mode).glob("*.json"))]
    assert len(rows) == 31
    summary[mode] = {
        "count": len(rows),
        "candidate_geo": geo([r["speedup"] for r in rows]),
        "aa_pass": sum(0.97 <= r["aa"] <= 1.03 for r in rows),
        "all_pipeline_equal": all(r["pipeline_equal"] for r in rows),
        "all_outputs_equal": all(r["outputs_equal"] for r in rows),
    }
summary["selected"] = "repaired baseline; unroll2_padded_v3 not promoted"
summary["selected_ratio"] = 1.0
summary["stress_count"] = len(list((ROOT / "results" / "stress").glob("*.json")))
summary["sanitizer"] = [
    read(p) for p in sorted((ROOT / "results" / "sanitizer").glob("*.json"))
]
(ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
rows = [read(p) for p in sorted((ROOT / "results" / "main").glob("*.json"))]
for name in ("baseline.ttir", "optimized.ttir"):
    p = ROOT / name
    original = ROOT.parents[2] / "experiments" / rows[0]["artifacts"]["baseline"]["file"]
    if not p.exists():
        shutil.copyfile(original, p)
index = [
    "# 修复后 MM TTIR 索引",
    "",
    "顶层 baseline.ttir / optimized.ttir 均展示 shape 0 的修复后基线。额外候选未晋级；optimized.ttir 明确回退。每点配置、ABI、源码和文件路径哈希、全部配对样本保存在 results/main 和 results/repeat。",  # noqa: E501
    "",
    "| Index | Shape | Baseline / 额外候选 |",
    "|---|---|---|",
]
for r in rows:
    index.append(
        f"| {r['index']} | {tuple(r['shape'])} | [baseline]({Path(r['artifacts']['baseline']['file']).relative_to('mm_repaired_v1/ttir')}) · [unroll2_padded_v3]({Path(r['artifacts']['candidate']['file']).relative_to('mm_repaired_v1/ttir')}) |"  # noqa: E501
    )
(ROOT / "ttir" / "README.md").write_text("\n".join(index) + "\n")
print(json.dumps(summary, indent=2))
