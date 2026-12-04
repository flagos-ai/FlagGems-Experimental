"""Validate the source rewrite on the existing 36 padded rectangular MM cases."""

# A direct CLI launch can resolve this operator-local script outside the engine.
if __name__ == "__main__" and __package__ is None:
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments"))

import argparse
import os

import cases
import mm_block_ptr_source_v1 as source
import native
import torch
from accuracy import verify
from baselines import write
from freeze import HERE, digest
from round3_linear.validate import specs
from round3_run import read


def check(index, shape, mode, config):
    rec = read(f"round3/results/block_loads_v2/main/mm/{index:02}.json")
    stage = rec["stages"][0]
    row = next(
        r for r in read("shape_results.json") if r["op"] == "mm" and r["index"] == index
    )
    base = read(row["baseline_record"])["stages"][0]
    case = cases.make("mm", shape, cases.load("mm"), mm_config=config)
    m, n, k = shape
    a = cases.sample((m, k + 16))[:, :k]
    b = cases.sample((k, n + 16))[:, :n]
    backing = torch.full((m * (n + 16) + 32,), 73.0, device="npu", dtype=a.dtype)
    matrix = backing[:-32].view(m, n + 16)
    y = matrix[:, :n]
    case.inputs = (a, b)
    case.buffers[0] = (y, backing[-32:])
    fn, grid, args, options = case.steps[0]
    runtime_args = (a, b, y, m, n, k, *a.stride(), *b.stride(), *y.stride(), *args[12:])
    step = (fn, grid, runtime_args, options)
    case.steps[0] = step
    if mode == "zero":
        a.zero_()
    elif mode == "alternating":
        b[::2, :].copy_(b[1::2, :])
        a[:, 1::2].copy_(-a[:, ::2])
    snapshot = [x.cpu().clone() for x in case.inputs]
    artifact = stage["candidate"]
    kernel = native.from_file(HERE / artifact["file"], options, base["abi"])
    assert digest(kernel.kernel) == artifact["npubin"]
    funcs = dict(
        source=lambda: source.matmul_kernel[grid](*runtime_args, **options),
        candidate=native.launcher(kernel, step, base),
    )
    checks, outputs = {}, []
    for label, launch in funcs.items():
        case.clear()
        launch()
        checks[label] = verify("mm", shape, case)
        assert (matrix[:, n:].cpu() == 73).all()
        assert all(torch.equal(x.cpu(), old) for x, old in zip(case.inputs, snapshot))
        outputs.append(y.cpu().clone())
    assert torch.equal(*outputs)
    return dict(
        index=index,
        shape=shape,
        mode=mode,
        config=config,
        checks=checks,
        source_candidate_equal=True,
        row_padding=16,
        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    args = parser.parse_args()
    torch.set_num_threads(4)
    native.init()
    torch.manual_seed(20261207)
    for j, spec in enumerate(specs("mm", "block_loads_v2")):
        dest = HERE / args.output / f"{j:03}.json"
        assert not dest.exists(), dest
        write(dest, check(*spec))
        print(j, "PASS", flush=True)
