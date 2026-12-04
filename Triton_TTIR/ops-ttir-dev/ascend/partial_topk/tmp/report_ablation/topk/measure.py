"""Interleave both complete Top-K stages at each step of the local rewrite."""

import argparse
import json
import os
import statistics
from pathlib import Path

import torch

import cases
import native
from accuracy import verify
from baselines import write
from freeze import HERE, digest, freeze
from round4_topk.edits import safe_sign
from round4_topk.precision import test_values
from round4_topk.winner import sign_ids
from timing import TimedGraph, paired
from topk_r5_local.edits import local

ROOT = HERE / "report_ablation/topk"
INDICES = range(30)


def load(path):
    return json.loads(path.read_text())


def intermediate(text, grid):
    key = digest(text)
    path = ROOT / "ir" / key[:20] / "partial_select.ttir"
    freeze(path, text)
    return dict(file=str(path.relative_to(HERE)), ttir=key, grid=grid)


def measure(i, mode, distribution="random"):
    seed = (1753 if mode == "main" else 3793) + i
    torch.manual_seed(seed)
    final_run = load(HERE / f"topk_r5/results/tie_fast_v2/main/{i:02}.json")
    prefix_run = load(HERE / f"topk_r5/results/guarded_prefix_v1/main/{i:02}.json")
    old_run = load(HERE / f"round4/results/tier_sign_v2/main/partial_topk/{i:02}.json")
    shape = final_run["shape"]
    case = cases.make("partial_topk", shape, cases.load("partial_topk"))
    test_values(case.inputs[0], distribution)
    first, second = final_run["stages"]
    r3 = old_run["stages"][0]["parent"]
    parent_ir = (HERE / r3["file"]).read_text()
    assert digest(parent_ir) == r3["ttir"]
    old = first["parent"]
    old_ir = (HERE / old["file"]).read_text()
    versions = {
        "original": [first["original"], second["original"]],
        "previous": [old, second["parent"]],
        "single": [
            intermediate(safe_sign(sign_ids(parent_ir)), first["grid"]),
            second["parent"],
        ],
        "stash": [
            intermediate(local(old_ir, shape, "stash"), first["grid"]),
            second["parent"],
        ],
        "prefix": [s["candidate"] for s in prefix_run["stages"]],
        "ties": [s["candidate"] for s in final_run["stages"]],
    }
    assert all(
        seq[1]["ttir"] == second["parent"]["ttir"]
        for label, seq in versions.items()
        if label != "original"
    )
    launches, artifacts = {}, {}
    for label, seq in versions.items():
        launches[label], artifacts[label] = [], []
        for s, info, step in zip(seq, final_run["stages"], case.steps, strict=True):
            path = HERE / s["file"]
            assert digest(path.read_bytes()) == s["ttir"]
            ck = native.from_file(path, info["options"], info["abi"])
            binary = digest(ck.kernel)
            assert s.get("npubin", binary) == binary
            launch_step = step[0], tuple(s["grid"]), step[2], step[3]
            abi = dict(runtime_indices=list(range(len(info["abi"]))))
            launches[label].append(native.launcher(ck, launch_step, abi))
            artifacts[label].append(
                dict(
                    **(s | {"npubin": binary}), options=info["options"], abi=info["abi"]
                )
            )

    case.clear()
    for fn in launches["previous"]:
        fn()
    verify("partial_topk", shape, case)
    reference = [v.cpu() for v, _ in case.buffers]

    def check(label):
        torch.npu.synchronize()
        for (v, guard), expected in zip(case.buffers, reference, strict=True):
            assert (guard.cpu() == 73).all()
            got = v.cpu()
            assert torch.equal(got, expected)
            if label != "original":
                assert torch.equal(got.view(torch.int32), expected.view(torch.int32))
        return dict(guards=True, max_checked_abs_error=0.0)

    checks = {}
    for label, functions in launches.items():
        case.clear()
        for fn in functions:
            fn()
        checks[label] = check(label)
    graphs = {
        label: TimedGraph(functions, count=16) for label, functions in launches.items()
    }
    graphs["control"] = TimedGraph(launches["original"], count=16)
    for label, graph in graphs.items():
        case.clear()
        graph.elapsed(1)
        check("original" if label == "control" else label)
    raw = paired(graphs, 7, 20, seed)
    aa = statistics.median(r["us"]["original"] / r["us"]["control"] for r in raw)
    return dict(
        op="partial_topk",
        index=i,
        shape=shape,
        distribution=distribution,
        mode=mode,
        seed=seed,
        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        artifacts=artifacts,
        checks=checks,
        control="original",
        aa=aa,
        launches_per_graph=16,
        rounds=7,
        rep_ms=20,
        raw=raw,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["main", "repeat"])
    p.add_argument("--output", type=Path, default=ROOT / "results")
    p.add_argument(
        "--distribution",
        choices=("random", "all_equal", "integer_ties", "mixed_zero"),
        default="random",
    )
    args = p.parse_args()
    torch.set_num_threads(4)
    native.init()
    root = (
        args.output
        if args.distribution == "random"
        else args.output / "distributions" / args.distribution
    )
    for index in INDICES if args.distribution == "random" else (15,):
        output = root / args.mode / "partial_topk" / f"{index:02}.json"
        if output.exists():
            continue
        record = measure(index, args.mode, args.distribution)
        write(output, record)
        print(index, record["aa"], flush=True)
