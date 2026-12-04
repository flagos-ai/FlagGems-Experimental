import argparse
import json
import statistics
import traceback

import torch

import cases
import native
from baselines import write
from freeze import HERE, digest, freeze
from round4_topk.precision import compare, test_values
from timing import TimedGraph, paired

from .edits import grid, rewrite


def launches(i, variant):
    edit = rewrite
    if variant in ("tie_fast_v2", "tie_repair_v3"):
        from .ties import rewrite as edit
    op = "partial_topk"
    rec = json.loads(
        (HERE / f"round4/results/tier_sign_v2/main/{op}/{i:02}.json").read_text()
    )
    shape = rec["shape"]
    host = next(
        r
        for r in json.loads((HERE / "shape_results.json").read_text())
        if r["op"] == op and r["index"] == i
    )
    stages = json.loads((HERE / host["baseline_record"]).read_text())["stages"]
    torch.manual_seed(1090 + i)
    case = cases.make(op, shape, cases.load(op))
    funcs = {"parent": [], "candidate": []}
    for j, (r, step, h) in enumerate(zip(rec["stages"], case.steps, stages)):
        parent = HERE / r["candidate"]["file"]
        orig = r["candidate"]["grid"]
        text = edit(op, i, shape, j, parent.read_text(), variant)
        dest = (
            HERE / "topk_r5_local/ir" / variant / digest(text)[:20] / "candidate.ttir"
        )
        freeze(dest, text)
        for label, path, g in [
            ("parent", parent, orig),
            ("candidate", dest, grid(i, shape, j, orig, variant)),
        ]:
            ck = native.from_file(path, r["options"], r["abi"])
            if label == "parent":
                assert digest(ck.kernel) == r["candidate"]["npubin"]
            funcs[label].append(
                native.launcher(ck, (step[0], tuple(g), step[2], step[3]), h)
            )
    return shape, case, funcs


def measure(i, variant):
    shape, case, funcs = launches(i, variant)
    checks = {}
    for name in (
        "random",
        "mixed_zero",
        "cross_chunk",
        "negative_subnormal",
        "all_equal",
    ):
        test_values(case.inputs[0], name)
        case.clear()
        for fn in funcs["candidate"]:
            fn()
        r = compare(case, shape)
        checks[name] = r
        if not all(x == 0 for x in r["errors"].values()) or not r["guards"]:
            return dict(status="accuracy_fail", checks=checks)
    case.inputs[0].normal_()
    graphs = {k: TimedGraph(v, count=16) for k, v in funcs.items()}
    raw = paired(graphs, 3, 8, 1090 + i)
    ratio = statistics.median(s["us"]["parent"] / s["us"]["candidate"] for s in raw)
    return dict(
        index=i,
        shape=shape,
        variant=variant,
        status="measured",
        checks=checks,
        raw=raw,
        speedup=ratio,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("variant")
    p.add_argument("indices", nargs="+", type=int)
    a = p.parse_args()
    native.init()
    torch.set_num_threads(4)
    for i in a.indices:
        try:
            r = measure(i, a.variant)
        except Exception:
            r = {"status": "error", "error": traceback.format_exc()}
        write(HERE / f"topk_r5_local/results/{a.variant}/{i:02}.json", r)
        print(i, r["status"], r.get("speedup", r.get("error", "")[-900:]), flush=True)
