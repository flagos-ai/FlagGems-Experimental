"""Verify the chosen complete experiments and emit paired point-level comparisons."""

import csv
import hashlib
import json
import statistics
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VARIANTS = {
    "attention_dkdv": "h100_selection_v1",
    "int4_gemm": "h100_selection_v1",
    "layer_norm": "ln_reuse",
    "layer_norm_backward_dx": "dx_exact",
    "logsumexp": "lse_dispatch_v3",
    "mean": "reduce_h100_v1",
    "mm": "block_loads_v2",
    "moe_routing": "h100_moe_groups_v2",
    "norm_quant": "bounded_rne",
    "partial_topk": "h100_selection_v1",
    "sum": "reduce_h100_v1",
    "var_mean": "var_short_v2",
    "vector_add": "wide_auto_only",
}


@lru_cache(None)
def file_hash(name):
    return hashlib.sha256((ROOT.parent / name).read_bytes()).hexdigest()


def checked(row, variant, mode):
    op, i = row["op"], row["index"]
    path = ROOT / "results" / variant / mode / op / f"{i:02}.json"
    d = json.loads(path.read_text())
    assert (d["status"], d["op"], d["index"], d["shape"]) == (
        "MEASURED",
        op,
        i,
        row["shape"],
    ), path
    assert (d["total"] is not None) == (row["status"] == "paired"), path
    assert d["seed"] == (42 if mode == "main" else 123) + i
    assert len(d["raw"]) == d["rounds"]
    for f, left, right in (
        ("total", "original", "candidate"),
        ("increment", "parent", "candidate"),
        ("aa", "parent", "control"),
    ):
        if d[f] is not None:
            assert (
                statistics.median(r["us"][left] / r["us"][right] for r in d["raw"])
                == d[f]
            ), path
    labels = {"candidate", "parent"} | (
        {"original"} if d["total"] is not None else set()
    )
    assert set(d["accuracy"]) == labels
    for stage in d["stages"]:
        for label in labels:
            assert file_hash(stage[label]["file"]) == stage[label]["ttir"], path
    assert all(v["guards"] for v in d["accuracy"].values()), path
    return d


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "op",
            "index",
            "shape",
            "variant",
            "equal_parent_binary",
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
        v = VARIANTS[op]
        a, b = (checked(row, v, m) for m in ["main", "repeat"])
        assert (
            a["stages"] == b["stages"]
            and a["launches_per_graph"] == b["launches_per_graph"]
        )
        same = all(
            s["parent"]["npubin"] == s["candidate"]["npubin"] for s in a["stages"]
        )
        writer.writerow(
            [
                op,
                row["index"],
                json.dumps(row["shape"]),
                v,
                int(same),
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
