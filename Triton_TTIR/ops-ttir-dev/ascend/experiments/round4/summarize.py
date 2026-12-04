"""Audit paired fourth-round candidates against their performance and precision records."""

import csv
import hashlib
import json
import statistics
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CANDIDATES = dict(
    var_mean="rows_group_v2",
    partial_topk="tier_sign_v2",
    vector_add="v4_aligned",
    sum="sum_dual_output",
    layer_norm_backward_dx="dx_batch_v3",
)


@lru_cache(None)
def file_hash(path):
    return hashlib.sha256((ROOT.parent / path).read_bytes()).hexdigest()


def load(row, variant, mode):
    op, i = row["op"], row["index"]
    path = ROOT / "results" / variant / mode / op / f"{i:02}.json"
    data = json.loads(path.read_text())
    assert (
        data["shape"] == row["shape"]
        and data["status"] == "MEASURED"
        and data["index"] == i
    ), path
    assert data["seed"] == (42 if mode == "main" else 123) + i
    assert len(data["raw"]) == data["rounds"]
    for name, lhs, rhs in [
        ("total", "original", "candidate"),
        ("increment", "parent", "candidate"),
        ("aa", "parent", "control"),
    ]:
        if name == "total" and row["status"] != "paired":
            assert data[name] is None
        else:
            assert data[name] == statistics.median(
                t["us"][lhs] / t["us"][rhs] for t in data["raw"]
            ), path
    seq = data.get("executions")
    if seq is None:
        seq = {label: [s[label] for s in data["stages"]] for label in data["accuracy"]}
    assert set(seq) == set(data["accuracy"]) and all(
        v["guards"] for v in data["accuracy"].values()
    )
    for stages in seq.values():
        for stage in stages:
            assert file_hash(stage["file"]) == stage["ttir"], path
    return data, seq


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "op",
            "index",
            "shape",
            "variant",
            "increment_main",
            "increment_repeat",
            "total_main",
            "total_repeat",
            "aa_main",
            "aa_repeat",
        ]
    )
    for row in json.loads((ROOT.parent / "shape_results.json").read_text()):
        op = row["op"]
        if op not in CANDIDATES:
            continue
        v = CANDIDATES[op]
        a, left = load(row, v, "main")
        b, right = load(row, v, "repeat")
        assert left == right
        writer.writerow(
            [
                op,
                row["index"],
                json.dumps(row["shape"]),
                v,
                a["increment"],
                b["increment"],
                a["total"],
                b["total"],
                a["aa"],
                b["aa"],
            ]
        )


if __name__ == "__main__":
    main()
