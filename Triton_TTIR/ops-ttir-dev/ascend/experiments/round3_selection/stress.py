"""Exercise archived distributions and compare both frozen TTIR paths on the NPU."""

import argparse
import json
import os
import traceback
from unittest.mock import patch

import torch

import cases
import native
from accuracy import verify
from baselines import write
from freeze import HERE, digest

OUT = HERE / "round3_selection" / "stress"
MODES = {
    "moe_routing": (
        "normal",
        "ties",
        "group_ties",
        "bias_dominant",
        "saturated",
        "negative",
    ),
    "partial_topk": (
        "equal",
        "integer_ties",
        "signed_zero",
        "increasing",
        "positive_subnormal",
        "negative_subnormal",
    ),
    "attention_dkdv": ("normal", "zero_do", "constant", "large"),
    "int4_gemm": ("random", "extreme_nibble", "zero_scale", "zero", "constant"),
}


def make(op, shape, mode, seed):
    torch.manual_seed(seed)
    if op == "attention_dkdv":
        # cases.make computes FP64 saved statistics and gradients from these inputs.
        sample = cases.sample
        calls = iter(range(4))

        def distributed(*args, **kwargs):
            i = next(calls)
            t = sample(*args, **kwargs)
            if mode == "zero_do" and i == 3:
                t.zero_()
            if mode == "constant" and i < 2:
                t.fill_(0.5)
            if mode == "large" and i < 2:
                t.mul_(3)
            return t

        with patch.object(cases, "sample", distributed):
            return cases.make(op, shape, cases.load(op))
    case = cases.make(op, shape, cases.load(op))
    if op == "int4_gemm":
        a, packed, scale, z = case.inputs
        a.mul_(0.25)
        scale.mul_(0.125)
        if mode == "zero":
            a.zero_()
        if mode == "zero_scale":
            scale.zero_()
        if mode == "extreme_nibble":
            packed.fill_(240)
            z.fill_(7.5)
        if mode == "constant":
            a.fill_(0.125)
            packed.fill_(136)
            z.fill_(8)
    elif op == "partial_topk":
        (x,) = case.inputs
        if mode == "equal":
            x.fill_(2)
        if mode == "integer_ties":
            x.copy_(torch.randint(-4, 5, x.shape, device="npu"))
        if mode == "signed_zero":
            x.zero_()
            x[:, ::2] = -0.0
        if mode == "increasing":
            x.copy_(torch.arange(shape[1], device="npu").float())
        if mode.endswith("subnormal"):
            bits = torch.arange(1, shape[1] + 1, dtype=torch.int32) % 8388607 + 1
            if mode.startswith("negative"):
                bits = bits.bitwise_or(-2147483648)
            x.copy_(bits.view(torch.float32).npu())
    else:
        x, b = case.inputs
        if mode == "ties":
            x.zero_()
            b.zero_()
        if mode == "group_ties":
            x.copy_(
                torch.arange(shape[1], device="npu").remainder(shape[1] // 8).float()
                / 32
            )
            b.zero_()
        if mode == "bias_dominant":
            b.mul_(100)
        if mode == "saturated":
            x.mul_(100)
            b.zero_()
        if mode == "negative":
            x.fill_(-100)
            b.zero_()
    return case


def check(row, variant, mode):
    op, i, shape = row["op"], row["index"], row["shape"]
    record = json.loads(
        (HERE / "round3/results" / variant / "main" / op / f"{i:02}.json").read_text()
    )
    base = json.loads((HERE / row["baseline_record"]).read_text())
    case = make(op, shape, mode, 257 + i)
    source = (
        (case.steps[0][2][j] for j in (0, 1, 2, 4, 8, 9))
        if op == "attention_dkdv"
        else case.inputs
    )
    originals = [(v, v.cpu()) for v in source]
    out = {}
    for label in ("parent", "candidate"):
        try:
            case.clear()
            hashes = []
            for s, host, step in zip(
                record["stages"], base["stages"], case.steps, strict=True
            ):
                stage = s[label]
                path = HERE / stage["file"]
                assert digest(path.read_bytes()) == stage["ttir"]
                ck = native.from_file(path, s["options"], s["abi"])
                assert digest(ck.kernel) == stage["npubin"]
                native.launcher(ck, step, host)()
                hashes.append(stage["ttir"])
            torch.npu.synchronize()
            if op == "moe_routing" and mode == "negative":
                g, w, ids = [v.cpu() for v, _ in case.buffers]
                assert g.eq(0).all() and w.eq(0).all()
                assert torch.equal(ids, torch.arange(8).expand(shape[0], 8))
                assert all(v.cpu().eq(73).all() for _, v in case.buffers)
            else:
                verify(op, shape, case)
            assert all(torch.equal(v.cpu(), saved) for v, saved in originals)
            out[label] = dict(passed=True, ttir=hashes)
        except Exception:
            out[label] = dict(passed=False, error=traceback.format_exc())
    return dict(
        shape=shape,
        mode=mode,
        seed=257 + i,
        checks=out,
        passed=all(r["passed"] for r in out.values()),
        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("op", choices=MODES)
    p.add_argument("variant")
    p.add_argument("--indices", type=int, nargs="+", required=True)
    a = p.parse_args()
    native.init()
    torch.set_num_threads(4)
    for row in json.loads((HERE / "shape_results.json").read_text()):
        if row["op"] == a.op and row["index"] in a.indices:
            for mode in MODES[a.op]:
                path = OUT / a.variant / a.op / f"{row['index']:02}-{mode}.json"
                if not path.exists():
                    record = check(row, a.variant, mode)
                    write(path, record)
                    print(path.name, record["passed"], flush=True)
