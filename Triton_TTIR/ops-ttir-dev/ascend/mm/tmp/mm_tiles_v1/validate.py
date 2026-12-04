"""Replay K=256 files with rectangular, padded and partial reduction tiles."""

import argparse
import json
import os

import torch

import cases
import native
from accuracy import verify
from baselines import write
from mm_tiles_v1.measure import ROOT, kernels, parent
from round3_linear.validate import specs


def stress_cases():
    tests = list(specs("mm", "block_loads_v2"))
    families = {tuple(config): i for i, _, _, config in tests}
    for config, i in families.items():
        bm, bn, old_k = config[:3]
        for k in (old_k - 16, old_k + 16, 240, 256, 272, 528):
            for mode in ("normal", "zero", "alternating"):
                tests.append((i, [bm + 16, bn + 16, k], mode, list(config)))
    return tests


def check(index, shape, mode, config, instrument=False):
    rec = parent(index)
    case = cases.make("mm", shape, cases.load("mm"), mm_config=config)
    m, n, k = shape
    a_full, b_full = cases.sample((m, k + 16)), cases.sample((k, n + 16))
    a, b = a_full[:, :k], b_full[:, :n]
    a_full[:, k:] = 91
    b_full[:, n:] = 87
    if mode == "zero":
        a.zero_()
    elif mode == "alternating":
        a[:, 1::2].copy_(-a[:, ::2])
        b[::2].copy_(b[1::2])
    backing = torch.full((m * (n + 16) + 64,), 73.0, device="npu", dtype=a.dtype)
    matrix = backing[32:-32].view(m, n + 16)
    y = matrix[:, :n]
    case.inputs, case.buffers[0] = (a, b), (y, backing[-32:])
    fn, grid, args, opts = case.steps[0]
    runtime = (a, b, y, m, n, k, *a.stride(), *b.stride(), *y.stride(), *args[12:])
    step = (fn, grid, runtime, opts)
    original = [tensor.cpu() for tensor in (a_full, b_full)]
    # Under sanitizer launch just the candidate, so a clean result identifies this artifact.
    cks, artifacts = kernels(rec, "k256", instrument)
    labels = ["candidate"] if instrument else ["baseline", "candidate"]
    outputs, checks = [], {}
    for label in labels:
        case.clear()
        native.launcher(cks[label], step, rec)()
        checks[label] = verify("mm", shape, case)
        assert (matrix[:, n:].cpu() == 73).all() and (backing[:32].cpu() == 73).all()
        assert all(
            torch.equal(t.cpu(), old) for t, old in zip((a_full, b_full), original)
        )
        outputs.append(y.cpu())
    if not instrument:
        assert torch.equal(outputs[0], outputs[1])
    return dict(
        index=index,
        shape=shape,
        mode=mode,
        config=config,
        accuracy=checks,
        matched_baseline=not instrument,
        guards=True,
        inputs_unchanged=True,
        candidate=artifacts["candidate"],
        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tool_family", nargs="?", type=int, choices=[0, 1, 2])
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(910256)
    native.init()
    if args.tool_family is not None:
        i = args.tool_family
        cfg = parent(i)["config"]
        shape = [cfg[0] + 16, cfg[1] + 16, 272]
        print(json.dumps(check(i, shape, "normal", cfg, instrument=True)), flush=True)
    else:
        rows = [check(*spec) for spec in stress_cases()]
        write(ROOT / "results/stress.json", rows)
        print(len(rows), "passed", flush=True)
