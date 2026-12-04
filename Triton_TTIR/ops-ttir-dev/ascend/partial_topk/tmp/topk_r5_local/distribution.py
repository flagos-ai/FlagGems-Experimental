"""Measure the complete previous and selected Top-K on the same verified distribution."""

import argparse
import os
import statistics

import torch

import native
from baselines import write
from freeze import HERE
from round4_topk.precision import compare, test_values
from timing import TimedGraph, paired

from .screen import launches


def run(variant, distributions):
    index, seed = 15, 1090 + 15
    folder = (
        "distributions"
        if variant == "prefix_sort"
        else "distributions_" + variant.replace("tie_fast", "tie")
    )
    shape, case, funcs = launches(index, variant)
    assert shape == [16, 262144, 8]
    for name in distributions:
        target = HERE / "topk_r5_local/results" / folder / (name + ".json")
        if target.exists():
            raise FileExistsError(target)
        if name in ("prefix_cutoff_collision", "subnormal_nonwinner"):
            from topk_r5.checks.validate import stress_values

            stress_values(case.inputs[0], name, shape[-1])
        else:
            test_values(case.inputs[0], name)
        start = case.inputs[0].cpu().view(torch.int32)
        correctness = {}
        for label, fns in funcs.items():
            case.clear()
            for fn in fns:
                fn()
            correctness[label] = compare(case, shape)
            assert not any(correctness[label]["errors"].values())
            assert correctness[label]["guards"]
        assert torch.equal(start, case.inputs[0].cpu().view(torch.int32))
        graphs = {label: TimedGraph(fns, count=16) for label, fns in funcs.items()}
        graphs["control"] = TimedGraph(funcs["parent"], count=16)
        for graph in graphs.values():
            case.clear()
            graph.elapsed(1)
            checked = compare(case, shape)
            assert not any(checked["errors"].values()) and checked["guards"]
        raw = paired(graphs, 7, 20, seed)
        medians = {
            label: statistics.median(r["us"][label] for r in raw) for label in graphs
        }
        speedup = statistics.median(
            r["us"]["parent"] / r["us"]["candidate"] for r in raw
        )
        aa = statistics.median(r["us"]["parent"] / r["us"]["control"] for r in raw)
        write(
            target,
            dict(
                index=index,
                shape=shape,
                variant=variant,
                distribution=name,
                device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                seed=seed,
                correctness=correctness,
                launches_per_graph=16,
                rounds=7,
                rep_ms=20,
                raw=raw,
                us=medians,
                speedup=speedup,
                aa=aa,
            ),
        )
        print(name, medians, speedup, aa, flush=True)


if __name__ == "__main__":
    native.init()
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "variant",
        choices=["prefix_sort", "tie_fast_v2", "tie_repair_v3"],
        nargs="?",
        default="prefix_sort",
    )
    parser.add_argument(
        "--distributions",
        nargs="+",
        choices=(
            "random",
            "all_equal",
            "integer_ties",
            "mixed_zero",
            "prefix_cutoff_collision",
            "subnormal_nonwinner",
        ),
        default=("random", "all_equal", "integer_ties", "mixed_zero"),
    )
    args = parser.parse_args()
    run(args.variant, args.distributions)
