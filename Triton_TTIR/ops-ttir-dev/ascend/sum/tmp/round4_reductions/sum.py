"""Whole-graph Sum timings with public partial and final outputs."""

import argparse
import os
import statistics
import traceback

import torch

import cases
import native
from accuracy import verify
from baselines import write
from freeze import HERE, digest, freeze
from round3_run import read
from round4_reductions.kernels import sum_fused
from timing import TimedGraph, paired

VARIANT = "sum_dual_output"
ROOT = HERE / "round4"
LABELS = ("original", "parent", "candidate")


def prepare(index, n, variant=VARIANT, instrumented=False):
    case = cases.make("sum", [n], cases.load("sum"))
    old = read(f"round3/results/reduce_h100_v1/main/sum/{index:02}.json")
    base = read(f"results/baseline_v2/sum/{index:02}.json")
    calls = {name: [] for name in LABELS}
    execs = {name: [] for name in LABELS}
    for s, rec, step in zip(old["stages"], base["stages"], case.steps, strict=True):
        for name in LABELS:
            if name == "candidate" and n <= 16384:
                continue
            prev = s["original" if name == "original" else "candidate"]
            f = HERE / prev["file"]
            assert digest(f.read_bytes()) == prev["ttir"]
            ck = native.from_file(f, s["options"], s["abi"])
            if not instrumented:
                assert digest(ck.kernel) == prev["npubin"]
            calls[name].append(native.launcher(ck, step, rec))
            execs[name].append(
                dict(**prev, grid=s["grid"], abi=s["abi"], options=s["options"])
            )
    if n <= 16384:
        template = (HERE / old["stages"][0]["candidate"]["file"]).read_text()
        ir = sum_fused(template, n)
        dst = ROOT / "ir" / variant / "sum" / digest(ir)[:20] / "candidate.ttir"
        freeze(dst, ir)
        abi = ["*fp32"] * 3
        opts = old["stages"][0]["options"]
        ck = native.from_file(dst, opts, abi)
        args = (case.inputs[0], case.buffers[0][0], case.buffers[1][0])
        fn = ck[(1, 1, 1)]
        calls["candidate"].append(lambda: fn(*args))
        execs["candidate"].append(
            dict(
                file=str(dst.relative_to(HERE)),
                npubin=digest(ck.kernel),
                ttir=digest(ir),
                grid=[1, 1, 1],
                abi=abi,
                options=opts,
            )
        )
    return case, calls, execs


def run(index, n, mode):
    seed = (42 if mode == "main" else 123) + index
    torch.manual_seed(seed)
    case, calls, execs = prepare(index, n)
    accuracy = {}
    for name in LABELS:
        case.clear()
        for fn in calls[name]:
            fn()
        accuracy[name] = verify("sum", [n], case)
    graphs = {name: TimedGraph(v, count=16) for name, v in calls.items()}
    graphs["control"] = graphs["parent"]
    raw = paired(graphs, 7, 20, seed)

    def ratio(a, b):
        return statistics.median(r["us"][a] / r["us"][b] for r in raw)

    return dict(
        status="MEASURED",
        seed=seed,
        executions=execs,
        accuracy=accuracy,
        raw=raw,
        rounds=7,
        rep_ms=20,
        launches_per_graph=16,
        total=ratio("original", "candidate"),
        increment=ratio("parent", "candidate"),
        aa=ratio("parent", "control"),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["main", "repeat"])
    args = ap.parse_args()
    native.init()
    torch.set_num_threads(4)
    for i, (n,) in enumerate(cases.MATRIX["sum"]["shapes"]):
        dst = ROOT / "results" / VARIANT / args.mode / "sum" / f"{i:02}.json"
        if dst.exists():
            continue
        try:
            result = run(i, n, args.mode)
        except Exception:
            result = dict(status="FAIL", error=traceback.format_exc())
        write(
            dst,
            dict(
                op="sum",
                shape=[n],
                index=i,
                device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                **result,
            ),
        )
        print(i, result["status"], result.get("increment"), flush=True)
