"""Verify component measurements and report the paired incremental/cumulative ratios."""

import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASCEND = ROOT.parents[1]
MATRICES = {
    "attention_dkdv": [("five points", [2, 5, 10, 18, 26])],
    "int4_gemm": [("four points", [0, 1, 12, 16])],
    "moe_routing": [("four points", [0, 1, 12, 13])],
    "norm_quant": [("narrow", [0, 7, 13]), ("wide, stream anchor", [15, 17])],
}


def read(path):
    return json.loads(path.read_text())


def paired(record, numerator, denominator):
    return statistics.median(
        row["us"][numerator] / row["us"][denominator] for row in record["raw"]
    )


def verify(record):
    names = record["steps"]
    assert len(set(names)) == len(names) and len(record["raw"]) == record["rounds"]
    assert set(record["correctness"]) == set(names)
    assert all(v["guards"] for v in record["correctness"].values())
    for sample in record["raw"]:
        assert set(sample["order"]) == set(sample["us"]) == set(names) | {"control"}
        assert len(sample["order"]) == len(names) + 1
        assert all(t > 0 and math.isfinite(t) for t in sample["us"].values())
    assert record["aa"] == paired(record, names[0], "control")
    assert record["first_to_final"] == paired(record, names[0], names[-1])
    for a, b in zip(names, names[1:]):
        assert record["adjacent"][b] == paired(record, a, b)
    for stage in record["stages"]:
        for build in stage["versions"].values():
            assert (
                hashlib.sha256((ASCEND / build["file"]).read_bytes()).hexdigest()
                == build["ttir"]
            )


def table(op, indices):
    root = ROOT / "int4_steps_v2" if op == "int4_gemm" else ROOT
    runs = {}
    for mode in ("main", "repeat"):
        records = [read(root / "results" / mode / op / f"{i:02}.json") for i in indices]
        for r in records:
            assert r["mode"] == mode and r["steps"] == records[0]["steps"]
            verify(r)
        runs[mode] = records
    for a, b in zip(runs["main"], runs["repeat"], strict=True):
        assert a["shape"] == b["shape"] and a["stages"] == b["stages"]
        assert a["seed"] != b["seed"]
    steps = runs["main"][0]["steps"]
    for prev, step in zip(steps, steps[1:]):
        values = [
            statistics.geometric_mean(paired(r, base, step) for r in runs[mode])
            for base in (prev, steps[0])
            for mode in ("main", "repeat")
        ]
        yield f"{step:15s} {values[0]:.4f} / {values[1]:.4f}   {values[2]:.4f} / {values[3]:.4f}"


if __name__ == "__main__":
    for name, groups in MATRICES.items():
        for label, points in groups:
            print(
                f"{name} ({label}):     increment main/repeat    cumulative main/repeat"
            )
            print("\n".join(table(name, points)))
