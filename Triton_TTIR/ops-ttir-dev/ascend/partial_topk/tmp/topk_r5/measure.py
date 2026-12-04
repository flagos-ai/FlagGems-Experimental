"""Paired end-to-end measurements against both original and published two-stage kernels."""

import argparse
import importlib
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
from timing import TimedGraph, paired

ROOT = HERE / "topk_r5"
PUBLISHED = HERE / "round4/results/tier_sign_v2/main/partial_topk"


def prepare(index, module, variant):
    published = json.loads((PUBLISHED / f"{index:02}.json").read_text())
    shape = published["shape"]
    stages = []
    for j, old in enumerate(published["stages"]):
        parent = old["candidate"]
        source = (HERE / parent["file"]).read_text()
        assert digest(source) == parent["ttir"]
        text = module.rewrite("partial_topk", index, shape, j, source, variant)
        grid = module.candidate_grid(
            "partial_topk",
            index,
            shape,
            j,
            original_grid=tuple(old["grid"]),
            variant=variant,
        )
        path = ROOT / "ir" / variant / digest(text)[:20] / "candidate.ttir"
        freeze(path, text)
        stage = dict(
            abi=old["abi"],
            options=old["options"],
            grid=old["grid"],
            original=old["original"],
            parent=parent,
            candidate=dict(
                file=str(path.relative_to(HERE)), ttir=digest(text), grid=list(grid)
            ),
        )
        stages.append(stage)
    return dict(index=index, shape=shape, stages=stages, variant=variant)


def measure(record, mode):
    i, shape, stages = record["index"], record["shape"], record["stages"]
    seed = i + {"main": 509, "repeat": 2029, "screen": 3037, "recheck": 4829}[mode]
    torch.manual_seed(seed)
    case = cases.make("partial_topk", shape, cases.load("partial_topk"))
    labels = (
        ["original", "parent", "candidate"]
        if mode != "screen"
        else ["parent", "candidate"]
    )
    launches = {label: [] for label in labels}
    for stage, step in zip(stages, case.steps, strict=True):
        assert list(step[1]) == stage["grid"] and step[3] == stage["options"]
        for label in labels:
            artifact = stage[label]
            path = HERE / artifact["file"]
            assert digest(path.read_bytes()) == artifact["ttir"]
            ck = native.from_file(path, stage["options"], stage["abi"])
            binary = digest(ck.kernel)
            assert artifact.get("npubin", binary) == binary
            artifact["npubin"] = binary
            actual = step[0], tuple(artifact["grid"]), step[2], step[3]
            launches[label].append(
                native.launcher(
                    ck, actual, {"runtime_indices": list(range(len(stage["abi"])))}
                )
            )

    # The published version is checked once against a stable CPU sort of the full input.
    # Reuse all four checked arrays to validate other launches and graph replay.
    def snapshot():
        torch.npu.synchronize()
        assert all((guard.cpu() == 73).all() for _, guard in case.buffers)
        return [v.cpu() for v, _ in case.buffers]

    accuracy = {}
    case.clear()
    for fn in launches["parent"]:
        fn()
    accuracy["parent"] = verify("partial_topk", shape, case)
    reference = snapshot()

    def validate(label):
        for got, want in zip(snapshot(), reference, strict=True):
            assert torch.equal(got, want), (i, label)
            if label != "original":
                assert torch.equal(got.view(torch.int32), want.view(torch.int32)), (
                    i,
                    label,
                    "bits",
                )
        return dict(
            guards=True,
            matches_cpu_stable_outputs=True,
            matches_parent_bits=label != "original",
        )

    for label in labels:
        case.clear()
        for fn in launches[label]:
            fn()
        accuracy[label] = validate(label)
    count = 4 if mode == "screen" else 16
    graphs = {k: TimedGraph(v, count=count) for k, v in launches.items()}
    graphs["control"] = TimedGraph(launches["parent"], count=count)
    for label, graph in graphs.items():
        case.clear()
        graph.elapsed(1)
        validate("parent" if label == "control" else label)
    rounds, rep_ms = (3, 8) if mode == "screen" else (7, 20)
    raw = paired(graphs, rounds, rep_ms, seed)

    def ratio(a, b):
        return statistics.median(r["us"][a] / r["us"][b] for r in raw)

    return dict(
        **record,
        status="MEASURED",
        op="partial_topk",
        mode=mode,
        seed=seed,
        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        accuracy=accuracy,
        launches_per_graph=count,
        rounds=rounds,
        rep_ms=rep_ms,
        raw=raw,
        us={k: statistics.median(r["us"][k] for r in raw) for k in graphs},
        increment=ratio("parent", "candidate"),
        total=ratio("original", "candidate") if "original" in graphs else None,
        aa=ratio("parent", "control"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["export", "main", "repeat", "screen", "recheck"])
    p.add_argument("module")
    p.add_argument("variant")
    p.add_argument("--indices", type=int, nargs="+", default=range(30))
    p.add_argument("--output", type=Path, default=ROOT / "results")
    a = p.parse_args()
    module = importlib.import_module(a.module)
    if a.mode != "export":
        torch.set_num_threads(4)
        native.init()
    for i in a.indices:
        dest = a.output / a.variant / a.mode / f"{i:02}.json"
        if dest.exists():
            continue
        r = prepare(i, module, a.variant)
        if a.mode != "export":
            r = measure(r, a.mode)
        write(dest, r)
        print(i, r.get("increment"), r.get("total"), r.get("aa"), flush=True)
