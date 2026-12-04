"""Exercise the seven archived NormQuant distributions on candidate and parent."""

# A direct CLI launch can resolve this operator-local script outside the engine.
if __name__ == "__main__" and __package__ is None:
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments"))

import os
import traceback

import native
import torch
from accuracy import verify
from baselines import write
from h100_port import OUT, prepare, read

DISTRIBUTIONS = (
    "normal",
    "zero",
    "constant",
    "offset",
    "cancellation",
    "tiny",
    "signed_weight",
)


def fill(inputs, mode):
    x, r, w = inputs
    for t in inputs:
        t.normal_()
    w.clamp_(-8, 8)
    if mode == "zero":
        x.zero_()
        r.zero_()
    elif mode == "constant":
        x.fill_(2)
        r.fill_(-0.5)
    elif mode == "offset":
        x.mul_(0.5).add_(1000)
        r.mul_(0.5)
    elif mode == "cancellation":
        r.copy_(-x)
        r[:, 0] = 0
    elif mode == "tiny":
        x.mul_(1e-4)
        r.mul_(1e-4)
    elif mode == "signed_weight":
        w[::2] = -8
        w[1::2] = 8


def stress(row):
    op, i = row["op"], row["index"]
    case, kernels, manifest = prepare(row, small=True)
    shape = list(case.inputs[0].shape)
    results = []
    for j, mode in enumerate(DISTRIBUTIONS):
        seed = 42 + 7 * i + j
        torch.manual_seed(seed)
        fill(case.inputs, mode)
        original_inputs = [v.cpu() for v in case.inputs]
        checks = {}
        for label in ("parent", "candidate"):
            try:
                case.clear()
                kernels[label]()
                checks[label] = verify(op, shape, case)
                q = case.buffers[1][0].cpu()
                assert q.min() >= -127
                for v, ref in zip(case.inputs, original_inputs):
                    assert torch.equal(v.cpu(), ref)
                checks[label]["input_unchanged"] = True
            except Exception:
                checks[label] = dict(error=traceback.format_exc())
        results.append(dict(mode=mode, seed=seed, checks=checks))
    return dict(
        shape=row["shape"],
        test_shape=shape,
        index=i,
        stages=manifest["stages"],
        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        distributions=results,
        passed=all("error" not in c for r in results for c in r["checks"].values()),
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    native.init()
    for row in read("shape_results.json"):
        if row["op"] == "norm_quant":
            dest = OUT / "stress" / row["op"] / f"{row['index']:02}.json"
            if dest.exists():
                continue
            result = stress(row)
            write(dest, result)
            print(row["index"], result["passed"], flush=True)
