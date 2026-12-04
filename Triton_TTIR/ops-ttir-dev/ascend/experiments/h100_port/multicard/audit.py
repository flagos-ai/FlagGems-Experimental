"""Verify multi-card LayerNorm records against the archived independent repeat."""

import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEVICES = ((0, 0), (1, 2), (4, 8), (6, 12))
LABELS = ("original", "parent", "candidate", "control")


def measured_row(path, reference, device):
    data = json.loads(path.read_text())
    for field in (
        "op",
        "index",
        "shape",
        "status",
        "seed",
        "abi",
        "grid",
        "options",
        "stages",
        "rounds",
        "rep_ms",
    ):
        assert data[field] == reference[field], (path, field)
    assert data["status"] == "MEASURED" and data["device"] == str(device), path
    assert all(data["accuracy"][label]["guards"] for label in LABELS[:3]), path
    samples = data["raw"]
    assert len(samples) == data["rounds"] == 5
    assert [s["order"] for s in samples] == [s["order"] for s in reference["raw"]], path
    assert all(
        set(s["us"]) == set(LABELS) and min(s["us"].values()) > 0 for s in samples
    )
    for key, a, b in (
        ("total", "original", "candidate"),
        ("increment", "parent", "candidate"),
        ("aa", "parent", "control"),
    ):
        assert (
            statistics.median(s["us"][a] / s["us"][b] for s in samples) == data[key]
        ), path
    medians = [
        statistics.median(s["us"][label] for s in samples) for label in LABELS[:3]
    ]
    return [
        data["index"],
        *data["shape"],
        *medians,
        data["total"],
        data["increment"],
        data["aa"],
    ]


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "card",
            "physical_device",
            "trial",
            "index",
            "M",
            "N",
            "original_us",
            "parent_us",
            "candidate_us",
            "original_over_candidate",
            "parent_over_candidate",
            "aa",
        ]
    )
    shapes = json.loads((ROOT.parents[1] / "matrix.json").read_text())["operators"][
        "layer_norm"
    ]["shapes"]
    for card, device in DEVICES:
        for trial in range(1, 4):
            for index, shape in enumerate(shapes):
                suffix = Path("repeat") / "layer_norm" / f"{index:02}.json"
                reference = json.loads((ROOT.parent / suffix).read_text())
                assert reference["index"] == index and reference["shape"] == shape
                path = ROOT / f"device{device}" / f"run{trial}" / suffix
                writer.writerow(
                    [card, device, trial, *measured_row(path, reference, device)]
                )


if __name__ == "__main__":
    main()
