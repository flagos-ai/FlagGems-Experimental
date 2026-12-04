"""Additional finite-data and boundary checks for the three Ascend candidates."""

import argparse
import json
import os
import traceback
from pathlib import Path

import cases
import native
import torch
from accuracy import verify
from baselines import write
from freeze import HERE, digest
from h100_nq_stress import DISTRIBUTIONS, fill

OUT = HERE / "round3_linear/stress"
VARIANTS = dict(
    group_pid="mm",
    block_loads_v2="mm",
    store_cs="vector_add",
    wide_vector="vector_add",
    early_residual="norm_quant",
    bounded_rne="norm_quant",
)
BOUNDARIES = [
    16,
    32,
    1008,
    1024,
    1040,
    2032,
    2048,
    2064,
    98432,
    4194288,
    4194320,
    262144 - 16,
    262144,
    262144 + 16,
    262144 + 4096 - 16,
    262144 + 4096 + 16,
]


def read(path):
    return json.loads(path.read_text())


def specs(op, variant):
    if op == "norm_quant":
        for i, (rows, n) in enumerate(cases.MATRIX[op]["shapes"]):
            for mode in DISTRIBUTIONS:
                yield i, [min(3, rows), n], mode, None
        if variant == "bounded_rne":
            for i, (rows, n) in enumerate(cases.MATRIX[op]["shapes"]):
                yield i, [min(3, rows), n], "half_codes", None
    elif op == "vector_add":
        for n in BOUNDARIES:
            for mode in ("normal", "constant", "cancellation"):
                yield 0, [n], mode, None
    else:
        seen = set()
        for i, _ in enumerate(cases.MATRIX[op]["shapes"]):
            config = read(HERE / "results/mm_autotune_v1" / f"{i:02}.json")["selected"]
            if tuple(config) in seen:
                continue
            seen.add(tuple(config))
            bm, bn, bk, group = config[:4]
            for m in (
                bm * group - 16,
                bm * group,
                bm * group + 16,
                bm * (group + 3) - 16,
            ):
                for mode in ("normal", "zero", "alternating"):
                    yield i, [m, bn + 16, bk * 2], mode, config


def check(op, variant, index, shape, mode, config):
    rec = read(HERE / "round3/results" / variant / "main" / op / f"{index:02}.json")
    (stage,) = rec["stages"]
    case = cases.make(op, shape, cases.load(op), mm_config=config)
    (step,) = case.steps
    if variant == "block_loads_v2":
        m, n, k = shape
        a = cases.sample((m, k + 16))[:, :k]
        b = cases.sample((k, n + 16))[:, :n]
        backing = torch.full((m * (n + 16) + 32,), 73.0, device="npu", dtype=a.dtype)
        matrix = backing[:-32].view(m, n + 16)
        y = matrix[:, :n]
        case.inputs = (a, b)
        case.buffers[0] = (y, backing[-32:])
        fn, grid, args, options = step
        step = (
            fn,
            grid,
            (a, b, y, m, n, k, *a.stride(), *b.stride(), *y.stride(), *args[12:]),
            options,
        )
        case.steps[0] = step
    if mode == "half_codes":
        x, r, w = case.inputs
        x.fill_(1)
        r.zero_()
        # Uniform activations and binary-exact FP16 weights give true halfway
        # quantizer levels in real arithmetic, including positive and negative.
        levels = torch.arange(w.numel(), device="cpu") % 254 - 127
        weights = (levels.float() + 0.5) / 16
        weights[0] = 127 / 16
        w.copy_(weights)
    elif op == "norm_quant":
        fill(case.inputs, mode)
    elif op == "mm":
        a, b = case.inputs
        if mode == "zero":
            a.zero_()
        if mode == "alternating":
            b[::2, :].copy_(b[1::2, :])
            a[:, 1::2].copy_(-a[:, ::2])
    else:
        x, y = case.inputs
        if mode == "constant":
            x.fill_(1.25)
            y.fill_(-0.125)
        if mode == "cancellation":
            x.mul_(1e20)
            y.copy_(-x)
    source = [x.cpu() for x in case.inputs]
    base = read(HERE / "results/baseline_v2" / op / f"{index:02}.json")
    indices = (
        base["stages"][0]["runtime_indices"]
        if base["stages"]
        else list(range(len(stage["abi"])))
    )
    checks = {}
    parent_outputs = []
    for label in ("parent", "candidate"):
        file = HERE / stage[label]["file"]
        assert digest(file.read_bytes()) == stage[label]["ttir"]
        ck = native.from_file(file, stage["options"], stage["abi"])
        assert digest(ck.kernel) == stage[label]["npubin"]
        case.clear()
        native.launcher(ck, step, dict(runtime_indices=indices))()
        checks[label] = verify(op, shape, case)
        if variant == "block_loads_v2":
            assert (matrix[:, n:].cpu() == 73).all()
            checks[label]["row_padding"] = 16
        if variant == "bounded_rne":
            outputs = [t.cpu() for t, guard in case.buffers]
            if label == "parent":
                parent_outputs = outputs
            else:
                before = parent_outputs[1].int()
                after = outputs[1].int()
                checks[label]["Q_different_from_parent"] = int((before != after).sum())
                checks[label]["Q_elements"] = before.numel()
                checks[label]["Q_max_delta"] = int((before - after).abs().max())
                assert torch.equal(outputs[0], parent_outputs[0]) and torch.equal(
                    outputs[2], parent_outputs[2]
                )
        for x, saved in zip(case.inputs, source):
            assert torch.equal(x.cpu(), saved)
    return dict(stages={label: stage[label] for label in checks}, checks=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--output", type=Path, default=OUT)
    a = parser.parse_args()
    op = VARIANTS[a.variant]
    torch.set_num_threads(4)
    native.init()
    for i, (index, shape, mode, config) in enumerate(specs(op, a.variant)):
        dst = a.output / a.variant / f"{i:03}.json"
        if dst.exists():
            continue
        torch.manual_seed(42 + i)
        try:
            result = check(op, a.variant, index, shape, mode, config)
            passed = True
        except Exception:
            result = dict(error=traceback.format_exc())
            passed = False
        write(
            dst,
            dict(
                shape=shape,
                mode=mode,
                index=index,
                passed=passed,
                seed=42 + i,
                device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                **result,
            ),
        )
        if i % 32 == 0 or not passed:
            print(i, passed, flush=True)
