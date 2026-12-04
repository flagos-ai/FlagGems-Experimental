"""Measure file-entry TTIR against the source-repaired frozen artifacts."""

import argparse
import json
import os
import statistics
import traceback
from pathlib import Path

import torch

import cases
import native
from accuracy import verify
from baselines import write
from freeze import HERE, digest, freeze
from timing import TimedGraph, paired

from .edits import candidate

ROOT = HERE / "mm_tiles_v1"


def parent(index):
    return json.loads(
        (HERE / f"mm_repaired_v1/results/main/{index:02}.json").read_text()
    )


def kernels(rec, variant, instrument=False):
    original = rec["artifacts"]["baseline"]
    baseline = HERE / original["file"]
    ir = baseline.read_text()
    assert digest(ir).startswith(baseline.parent.name)
    optimized = candidate(ir, rec["config"], variant)
    dest = ROOT / "ttir" / baseline.parent.name / (variant + ".ttir")
    freeze(dest, optimized)
    paths = dict(baseline=baseline, candidate=dest)
    cks = {
        name: native.from_file(path, rec["options"], rec["abi"])
        for name, path in paths.items()
    }
    if not instrument:
        assert digest(cks["baseline"].kernel) == original["hashes"]["npubin"]
    artifacts = {
        name: dict(
            file=str(path.relative_to(HERE)),
            sha256=digest(path.read_bytes()),
            npubin=digest(cks[name].kernel),
        )
        for name, path in paths.items()
    }
    return cks, artifacts


def run(i, variant, mode):
    rec = parent(i)
    seed = {"screen": 157, "main": 325, "repeat": 781, "short": 1523}[mode] + i
    torch.manual_seed(seed)
    case = cases.make("mm", rec["shape"], cases.load("mm"), mm_config=rec["config"])
    step = case.steps[0]
    assert list(step[1]) == rec["grid"] and step[3] == rec["options"]
    cks, artifacts = kernels(rec, variant)
    funcs = {k: native.launcher(ck, step, rec) for k, ck in cks.items()}
    accuracy, outputs = {}, []
    for name, launch in funcs.items():
        case.clear()
        launch()
        accuracy[name] = verify("mm", rec["shape"], case)
        outputs.append(case.buffers[0][0].cpu())
    diffs = int(torch.count_nonzero(outputs[0] != outputs[1]))
    count = 16 if mode == "short" else 1
    graphs = {k: TimedGraph([fn], count) for k, fn in funcs.items()}
    graphs["control"] = TimedGraph([funcs["baseline"]], count)
    for graph in graphs.values():
        case.clear()
        graph.elapsed(1)
        verify("mm", rec["shape"], case)
    raw = paired(
        graphs, 3 if mode == "screen" else 7, 8 if mode == "screen" else 20, seed
    )

    def ratio(den):
        return statistics.median(r["us"]["baseline"] / r["us"][den] for r in raw)

    return dict(
        index=i,
        shape=rec["shape"],
        variant=variant,
        config=rec["config"],
        grid=rec["grid"],
        options=rec["options"],
        abi=rec["abi"],
        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        seed=seed,
        launches_per_graph=count,
        artifacts=artifacts,
        accuracy=accuracy,
        different_elements=diffs,
        us={k: statistics.median(r["us"][k] for r in raw) for k in graphs},
        raw=raw,
        aa=ratio("control"),
        speedup=ratio("candidate"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["screen", "main", "repeat", "short"])
    p.add_argument(
        "variants", nargs="+", choices=["pid", "store", "k128", "k128store", "k256"]
    )
    p.add_argument("--indices", nargs="+", type=int, default=range(31))
    p.add_argument("--output", type=Path, default=ROOT / "results")
    args = p.parse_args()
    torch.set_num_threads(4)
    native.init()
    for i in args.indices:
        for variant in args.variants:
            target = args.output / args.mode / variant / f"{i:02}.json"
            if target.exists():
                continue
            try:
                result = run(i, variant, args.mode)
            except Exception:
                if args.mode != "screen":
                    raise
                result = dict(index=i, variant=variant, error=traceback.format_exc())
            write(target, result)
            print(
                i,
                variant,
                result.get("speedup", result.get("error", "")[-350:]),
                flush=True,
            )
