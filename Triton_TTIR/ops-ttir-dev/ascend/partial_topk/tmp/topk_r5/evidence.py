"""Cross-check both timing runs, the two launch grids and the frozen TTIR files."""

import json
import math
import statistics

from freeze import HERE, digest

ROOT = HERE / "topk_r5"


def read(path):
    return json.loads(path.read_text())


def checked(row, mode, variant):
    i = row["index"]
    result = read(ROOT / "results" / variant / mode / f"{i:02}.json")
    old = read(HERE / f"round4/results/tier_sign_v2/main/partial_topk/{i:02}.json")
    assert result["shape"] == row["shape"] == old["shape"]
    assert (
        result["index"] == i
        and result["variant"] == variant
        and result["status"] == "MEASURED"
    )
    assert result["seed"] == (509 if mode == "main" else 2029) + i
    assert (
        result["launches_per_graph"] == 16
        and result["rounds"] == 7
        and result["rep_ms"] == 20
    )
    assert len(result["raw"]) == 7 and len(result["stages"]) == 2
    for stage, previous in zip(result["stages"], old["stages"], strict=True):
        assert stage["parent"] == previous["candidate"]
        assert stage["original"] == previous["original"]
        assert (
            stage["options"] == previous["options"] and stage["abi"] == previous["abi"]
        )
        for label in ("original", "parent", "candidate"):
            rec = stage[label]
            assert digest((HERE / rec["file"]).read_bytes()) == rec["ttir"]
    labels = ["candidate", "control", "original", "parent"]
    for r in result["raw"]:
        assert sorted(r["us"]) == sorted(r["order"]) == labels
        assert all(math.isfinite(t) and t > 0 for t in r["us"].values())
    for v, lhs, rhs in (
        ("total", "original", "candidate"),
        ("increment", "parent", "candidate"),
        ("aa", "parent", "control"),
    ):
        assert result[v] == statistics.median(
            r["us"][lhs] / r["us"][rhs] for r in result["raw"]
        )
    for label in labels:
        assert result["us"][label] == statistics.median(
            r["us"][label] for r in result["raw"]
        )
    assert all(v["guards"] for v in result["accuracy"].values())
    assert result["accuracy"]["candidate"]["matches_parent_bits"]
    return result


def aggregate(rows):
    result = {}
    for mode in ("main", "repeat"):
        samples = [row[mode] for row in rows]
        result[mode] = {
            key: statistics.geometric_mean(s[key] for s in samples)
            for key in ("total", "increment")
        }
        result[mode]["above_target"] = {
            key: sum(s[key] >= 1.05 for s in samples) for key in ("total", "increment")
        }
        result[mode]["aa_failed"] = [
            s["index"] for s in samples if not 0.97 <= s["aa"] <= 1.03
        ]
    return result


def entries(variant):
    result = []
    for row in read(HERE / "shape_results.json"):
        if row["op"] != "partial_topk":
            continue
        a, b = (checked(row, m, variant) for m in ("main", "repeat"))
        assert a["stages"] == b["stages"]
        result.append(dict(shape=a["shape"], index=a["index"], main=a, repeat=b))
    assert len(result) == 30
    return result
