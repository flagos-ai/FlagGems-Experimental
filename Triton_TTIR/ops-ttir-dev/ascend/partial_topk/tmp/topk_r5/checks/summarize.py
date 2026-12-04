"""Audit the stability, signed-zero and guard evidence against measured TTIR files."""

import argparse
import json
from pathlib import Path

from freeze import HERE, digest
from round4_topk.precision import DISTS
from topk_r5.checks.validate import PREFIX_DISTS, TIE_DISTS, read


def summarize(main, pressure, tools, *, indices=range(30), distributions=DISTS):
    sums = {"local": 0, "final": 0}
    failures = []
    compared = 0
    for index in indices:
        rec = read(main / f"{index:02}.json")
        for name in distributions:
            result = read(pressure / f"{index:02}-{name}.json")
            assert result["shape"] == rec["shape"] and result["distribution"] == name
            for stage, info in zip(rec["stages"], result["stages"], strict=True):
                cand = stage["candidate"]
                assert (
                    cand["ttir"]
                    == info["ttir"]
                    == digest((HERE / cand["file"]).read_bytes())
                )
                assert (
                    cand["npubin"] == info["compiled_npubin"]
                    and cand["grid"] == info["grid"]
                )
                assert (
                    stage["options"] == info["options"] and stage["abi"] == info["abi"]
                )
            m, n, k = result["shape"]
            assert result["counts"] == dict(
                local=m * ((n + 1023) // 1024) * k, final=m * k
            )
            good = (
                all(v == 0 for v in result["errors"].values())
                and result["guards"]
                and result["input_bits_unchanged"]
            )
            good = good and all(
                result.get("rows_identical_to_verified_first_row", [True])
            )
            assert good == result["passed"]
            if not good:
                failures.append([index, name])
            compared += 1
            for key in sums:
                sums[key] += result["counts"][key]
    checks = {}
    for p in sorted(tools.glob("*/*/*.json")):
        data = read(p)
        stage = data["stage"]
        ref = read(main / f"{data['index']:02}.json")["stages"][stage]["candidate"]
        assert ref["ttir"] == data["ttir"]
        for checked in data["checks"]:
            assert (
                checked["shape"] == data["shape"] and checked["selected_stage"] == stage
            )
            assert ref["grid"] == checked["stages"][stage]["grid"]
        info = checks.setdefault(
            data["mode"], dict(count=0, strict=0, active=0, numeric=0, files=[])
        )
        info["count"] += 1
        info["strict"] += int(data["passed"])
        info["active"] += int(data["target_checked"])
        info["numeric"] += int(data["numerical_output"])
        info["files"].append(str(p.relative_to(HERE) if p.is_absolute() else p))
    return dict(
        checked=compared,
        passed=compared - len(failures),
        failures=failures,
        items=sums,
        tools=checks,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("main", type=Path)
    p.add_argument("pressure", type=Path)
    p.add_argument("tools", type=Path)
    p.add_argument(
        "--prefix",
        action="store_true",
        help="audit specialized prefix cases instead of the 30×9 suite",
    )
    p.add_argument(
        "--ties",
        action="store_true",
        help="audit full-score order and hidden frontier cases",
    )
    p.add_argument("--output", type=Path, help="write a standalone JSON summary")
    a = p.parse_args()
    cases = (
        dict(indices=(0, 1, 4, 18, 29), distributions=PREFIX_DISTS) if a.prefix else {}
    )
    if a.ties:
        cases = dict(indices=(0, 1, 4, 18, 29), distributions=TIE_DISTS)
    payload = json.dumps(summarize(a.main, a.pressure, a.tools, **cases), indent=2)
    if a.output is None:
        print(payload)
    else:
        a.output.write_text(payload + "\n")
