"""Verify and summarize the VectorAdd launch geometry and measured speedups."""

import csv
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "experiments" / "round4_vector"
ASCEND = ROOT.parent
CHECKS = ("main", "repeat", "other_card")


def read(path):
    return json.loads(path.read_text())


def trial(variant, mode):
    root = ASCEND / "round4/results" if mode != "other_card" else ROOT / "second_card"
    tag = "repeat" if mode == "other_card" else mode
    rows = [
        read(file)
        for file in sorted((root / variant / tag / "vector_add").glob("*.json"))
    ]
    assert len(rows) == 16
    for index, row in enumerate(rows):
        assert (
            row["index"] == index
            and row["shape"] == [2 ** (12 + index)]
            and row["status"] == "MEASURED"
        )
        for label, a, b in (
            ("aa", "parent", "control"),
            ("increment", "parent", "candidate"),
            ("total", "original", "candidate"),
        ):
            assert row[label] == st.median(s["us"][a] / s["us"][b] for s in row["raw"])
    return rows


def main():
    sessions = {k: trial("v4_aligned", k) for k in CHECKS}
    with (ROOT / "by_shape.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "N",
                "parent_grid",
                "candidate_grid",
                "main_increment",
                "main_total",
                "repeat_increment",
                "repeat_total",
                "other_card_increment",
                "other_card_total",
                "candidate_ttir",
            ]
        )
        for rows in zip(*sessions.values()):
            assert all(row["stages"] == rows[0]["stages"] for row in rows)
            (stage,) = rows[0]["stages"]
            writer.writerow(
                [
                    rows[0]["shape"][0],
                    stage["parent"]["grid"][0],
                    stage["candidate"]["grid"][0],
                    *[r[k] for r in rows for k in ("increment", "total")],
                    stage["candidate"]["file"],
                ]
            )
    for mode, rows in sessions.items():
        print(
            mode,
            *(st.geometric_mean(r[k] for r in rows) for k in ("increment", "total")),
            sum(0.97 <= r["aa"] <= 1.03 for r in rows)
        )
    path = ASCEND / "round4/profiles/v4_aligned/vector_add/11"
    out = {}
    for name in ("parent", "candidate"):
        (file,) = (path / name).rglob("kernel_details.csv")
        with file.open() as f:
            rows = [r for r in csv.DictReader(f) if r["Name"] == "add_kernel"]
        assert len(rows) == 5
        out[name] = {
            "path": str(file.relative_to(ASCEND)),
            "count": len(rows),
            **{
                key: st.median(float(r[key]) for r in rows)
                for key in (
                    "Duration(us)",
                    "Block Num",
                    "aiv_vec_ratio",
                    "aiv_mte2_ratio",
                    "aiv_mte3_ratio",
                )
            },
        }
    (ROOT / "profile.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
