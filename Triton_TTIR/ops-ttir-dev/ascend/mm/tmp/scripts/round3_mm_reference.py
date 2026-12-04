"""Pair the measured MM artifact with preallocated torch.mm on three representative shapes."""

# A direct CLI launch can resolve this operator-local script outside the engine.
if __name__ == "__main__" and __package__ is None:
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments"))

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


def measure(index):
    op = "mm"
    rec = read(f"round3/results/block_loads_v2/repeat/mm/{index:02}.json")
    cfg = read(f"results/mm_autotune_v1/{index:02}.json")["selected"]
    torch.manual_seed(123 + index)
    case = cases.make(op, rec["shape"], cases.load(op), mm_config=cfg)
    (step,) = case.steps
    (stage,) = rec["stages"]
    assert list(step[1]) == stage["grid"] and step[3] == stage["options"]
    candidate = stage["candidate"]
    kernel = native.from_file(HERE / candidate["file"], stage["options"], stage["abi"])
    assert digest(kernel.kernel) == candidate["npubin"]
    row = next(
        r for r in read("shape_results.json") if r["op"] == op and r["index"] == index
    )
    launch = native.launcher(kernel, step, read(row["baseline_record"])["stages"][0])
    ((out, _),) = case.buffers

    def pytorch():
        torch.mm(*case.inputs, out=out)

    funcs = {"torch_mm": pytorch, "candidate": launch}
    accuracy = {}
    for name, fn in funcs.items():
        case.clear()
        fn()
        accuracy[name] = verify(op, rec["shape"], case)
    graphs = {name: TimedGraph([fn], count=1) for name, fn in funcs.items()}
    graphs["control"] = graphs["torch_mm"]
    raw = paired(graphs, 7, 20, 123 + index)
    return dict(
        shape=rec["shape"],
        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        candidate=candidate,
        accuracy=accuracy,
        raw=raw,
        us={k: statistics.median(r["us"][k] for r in raw) for k in graphs},
        torch_over_candidate=statistics.median(
            r["us"]["torch_mm"] / r["us"]["candidate"] for r in raw
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    native.init()
    for i in [0, 14, 30]:
        result = measure(i)
        write(HERE / "round3/torch_mm" / f"{i:02}.json", result)
        print(i, result["us"], flush=True)
