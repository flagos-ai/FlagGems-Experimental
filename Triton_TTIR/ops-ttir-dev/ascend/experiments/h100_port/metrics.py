"""Audit frozen timing records and emit one row per H100 shape to stdout."""

import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OPS = ("layer_norm", "layer_norm_backward_dx", "norm_quant")


def load_trial(mode, row):
    op, index = row["op"], row["index"]
    path = ROOT / mode / op / f"{index:02}.json"
    data = json.loads(path.read_text())
    assert (data["op"], data["index"], data["shape"], data["status"]) == (
        op,
        index,
        row["shape"],
        "MEASURED",
    ), path
    assert data["seed"] == {"main": 42, "repeat": 123, "confirm": 2026}[mode] + index
    assert data["grid"] == [row["shape"][0], 1, 1]
    stages = data["stages"]
    assert stages["parent"]["file"] == row["stages"][0]["candidate"]
    assert ("original" in stages) == (row["status"] == "paired")
    for label, stage in stages.items():
        assert data["accuracy"][label]["guards"]
        assert (
            hashlib.sha256((ROOT.parent / stage["file"]).read_bytes()).hexdigest()
            == stage["ttir"]
        )
    assert len(data["raw"]) == data["rounds"]
    for sample in data["raw"]:
        assert set(sample["order"]) == set(sample["us"]) == set(stages) | {"control"}
        assert list(sample["us"]) == sample["order"] and min(sample["us"].values()) > 0
    for field, a, b in (
        ("increment", "parent", "candidate"),
        ("aa", "parent", "control"),
        ("total", "original", "candidate"),
    ):
        if a in stages:
            assert data[field] == statistics.median(
                r["us"][a] / r["us"][b] for r in data["raw"]
            )
        else:
            assert data[field] is None
    return data


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    modes = ("main", "repeat", "confirm")
    metrics = ("increment", "aa", "total")
    writer.writerow(
        ["op", "index", "M", "N", "candidate_ttir"]
        + [f"{mode}_{field}" for mode in modes for field in metrics]
    )
    matrix = json.loads((ROOT.parent / "matrix.json").read_text())
    rows = json.loads((ROOT.parent / "shape_results.json").read_text())
    for op in OPS:
        selected = [row for row in rows if row["op"] == op]
        assert [r["shape"] for r in selected] == matrix["operators"][op]["shapes"]
        for row in selected:
            trials = [
                load_trial(m, row) for m in (modes if op == "layer_norm" else modes[:2])
            ]
            assert all(t["stages"] == trials[0]["stages"] for t in trials)
            out = [
                op,
                row["index"],
                *row["shape"],
                trials[0]["stages"]["candidate"]["file"],
            ]
            for t in trials:
                out.extend(t[field] for field in metrics)
            writer.writerow(out + [""] * ((len(modes) - len(trials)) * len(metrics)))


if __name__ == "__main__":
    main()
