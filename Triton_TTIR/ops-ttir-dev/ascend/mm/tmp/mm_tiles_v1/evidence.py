"""Verify the frozen K=256 benchmark samples used by the 910C report."""

import hashlib
import json
import math
import statistics

from freeze import HERE

ROOT = HERE / "mm_tiles_v1"


def read(path):
    return json.loads(path.read_text())


def verified_rows(mode):
    paths = sorted((ROOT / "results" / mode / "k256").glob("*.json"))
    expected = read(HERE / "matrix.json")["operators"]["mm"]["shapes"]
    indices = list(range(5)) if mode == "short" else list(range(len(expected)))
    assert len(paths) == len(indices)
    rows = []
    for i, path in zip(indices, paths, strict=True):
        row = read(path)
        assert row["index"] == i and row["shape"] == expected[i]
        assert row["variant"] == "k256" and set(row["accuracy"]) == {
            "baseline",
            "candidate",
        }
        assert all(check["guards"] for check in row["accuracy"].values())
        for artifact in row["artifacts"].values():
            assert (
                hashlib.sha256((HERE / artifact["file"]).read_bytes()).hexdigest()
                == artifact["sha256"]
            )
        parent = read(HERE / f"mm_repaired_v1/results/main/{i:02}.json")
        assert (
            parent["artifacts"]["baseline"]["hashes"]["npubin"]
            == row["artifacts"]["baseline"]["npubin"]
        )
        for field in ("options", "abi", "grid", "config"):
            assert parent[field] == row[field]
        raw = row["raw"]
        assert len(raw) == 7
        for sample in raw:
            assert (
                sorted(sample["order"])
                == sorted(sample["us"])
                == ["baseline", "candidate", "control"]
            )
            assert all(t > 0 and math.isfinite(t) for t in sample["us"].values())
        for field, label in [("speedup", "candidate"), ("aa", "control")]:
            assert row[field] == statistics.median(
                s["us"]["baseline"] / s["us"][label] for s in raw
            )
        assert all(
            t == statistics.median(s["us"][label] for s in raw)
            for label, t in row["us"].items()
        )
        rows.append(row)
    return rows


def report_entries():
    entries = []
    for a, b in zip(verified_rows("main"), verified_rows("repeat"), strict=True):
        assert a["artifacts"] == b["artifacts"] and a["seed"] != b["seed"]
        entries.append(
            dict(
                index=a["index"],
                shape=a["shape"],
                main=a,
                repeat=b,
                same_parent_binary=a["artifacts"]["baseline"]["npubin"]
                == a["artifacts"]["candidate"]["npubin"],
                base_record=a["artifacts"]["baseline"]["file"],
            )
        )
    return entries


def timing_stats(rows):
    return dict(
        count=len(rows),
        geo=statistics.geometric_mean(r["speedup"] for r in rows),
        faster=sum(r["speedup"] > 1 for r in rows),
        above_target=sum(r["speedup"] >= 1.05 for r in rows),
        aa_failed=[r["shape"][0] for r in rows if not 0.97 <= r["aa"] <= 1.03],
        elementwise_equal=sum(r["different_elements"] == 0 for r in rows),
    )
