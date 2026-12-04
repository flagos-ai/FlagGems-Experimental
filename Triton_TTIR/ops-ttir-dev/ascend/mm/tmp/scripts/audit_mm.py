"""Independent representative MM audit; preserve frozen artifacts and prior results."""

# A direct CLI launch can resolve this operator-local script outside the engine.
if __name__ == "__main__" and __package__ is None:
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments"))

import argparse
import os
import statistics

import cases
import native
import torch
from accuracy import verify
from baselines import write
from freeze import HERE, digest
from round3_run import read
from timing import TimedGraph, paired


def audit(index, seed, rounds, rep_ms):
    rec = read(f"round3/results/block_loads_v2/repeat/mm/{index:02}.json")
    row = next(
        r for r in read("shape_results.json") if r["op"] == "mm" and r["index"] == index
    )
    base = read(row["baseline_record"])["stages"][0]
    cfg = read(f"results/mm_autotune_v1/{index:02}.json")["selected"]
    torch.manual_seed(seed + index)
    case = cases.make("mm", rec["shape"], cases.load("mm"), mm_config=cfg)
    step = case.steps[0]
    stage = rec["stages"][0]
    assert list(step[1]) == stage["grid"] and step[3] == stage["options"]
    snapshot = [x.cpu().clone() for x in case.inputs]
    funcs = {}
    for label in ("original", "parent", "candidate"):
        artifact = stage[label]
        assert digest((HERE / artifact["file"]).read_bytes()) == artifact["ttir"]
        kernel = native.from_file(
            HERE / artifact["file"], stage["options"], stage["abi"]
        )
        assert digest(kernel.kernel) == artifact["npubin"]
        funcs[label] = native.launcher(kernel, step, base)
    out = case.buffers[0][0]
    funcs["torch_mm"] = lambda: torch.mm(*case.inputs, out=out)
    correctness = {}
    for label, fn in funcs.items():
        case.clear()
        fn()
        correctness[label] = verify("mm", rec["shape"], case)
        assert all(torch.equal(x.cpu(), old) for x, old in zip(case.inputs, snapshot))
    measurements = {}
    for count in (1, 16):
        labels = list(funcs) if count == 1 else ["candidate", "torch_mm"]
        graphs = {label: TimedGraph([funcs[label]], count=count) for label in labels}
        # A separately captured graph, rather than an alias of the measured graph.
        graphs["candidate_control"] = TimedGraph([funcs["candidate"]], count=count)
        replay_accuracy = {}
        for label, graph in graphs.items():
            case.clear()
            graph.elapsed(1)
            replay_accuracy[label] = verify("mm", rec["shape"], case)
            assert all(
                torch.equal(x.cpu(), old) for x, old in zip(case.inputs, snapshot)
            )
        raw = paired(graphs, rounds=rounds, rep_ms=rep_ms, seed=seed + index + count)
        med = {
            label: statistics.median(r["us"][label] for r in raw) for label in graphs
        }
        measurements[str(count)] = dict(
            raw=raw,
            us=med,
            replay_accuracy=replay_accuracy,
            torch_over_candidate=statistics.median(
                r["us"]["torch_mm"] / r["us"]["candidate"] for r in raw
            ),
            aa=statistics.median(
                r["us"]["candidate"] / r["us"]["candidate_control"] for r in raw
            ),
        )
    return dict(
        index=index,
        shape=rec["shape"],
        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        seed=seed,
        rounds=rounds,
        rep_ms=rep_ms,
        stages=rec["stages"],
        correctness=correctness,
        measurements=measurements,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--rep-ms", type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(4)
    native.init()
    for i in (0, 14, 30):
        dest = HERE / args.output / f"{i:02}.json"
        assert not dest.exists(), dest
        result = audit(i, args.seed, args.rounds, args.rep_ms)
        write(dest, result)
        print(i, {k: v["us"] for k, v in result["measurements"].items()}, flush=True)
