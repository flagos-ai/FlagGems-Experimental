"""Replay measured reduction kernels on their archived stress distributions."""

import argparse
import json
import os
import traceback
from pathlib import Path

import torch

import cases
import native
from accuracy import verify
from baselines import write
from freeze import HERE, digest
from stress import definitions


def vary_variance(x, name):
    if name == "constant":
        x.fill_(3.5)
    elif name == "offset":
        x.add_(10000)
    elif name == "lowvar":
        x.mul_(0.001).add_(1)
    elif name == "zero":
        x.zero_()
    elif name == "alternating":
        x[:, ::2] = 10000
        x[:, 1::2] = -10000
    elif name == "outlier":
        x.fill_(1)
        x[:, 0] = 10000


def check_outputs(op, shape, mode, case):
    if op in ("mean", "logsumexp"):
        x = case.inputs[0]
        actual, guard = case.buffers[0]
        assert (guard.cpu() == 73).all()
        width = max(1, (1 << 20) // (shape[1] * shape[2]))
        for a, b in zip(x.split(width), actual.split(width)):
            a = a.cpu().double()
            expected = a.mean(1) if op == "mean" else a.logsumexp(1)
            torch.testing.assert_close(
                b.cpu().float(),
                expected.half().float(),
                rtol=0.002 if op == "mean" else 0.001,
                atol=0.002,
                equal_nan=True,
            )
    elif op == "sum" and mode in ("nan", "posinf", "neginf", "mixed_inf"):
        x = case.inputs[0].cpu().double()
        block = case.steps[0][2][-1]
        mid = (
            torch.nn.functional.pad(x, (0, (-len(x)) % block)).reshape(-1, block).sum(1)
        )
        for (v, g), ref in zip(case.buffers, (mid, x.sum().reshape(1))):
            assert (g.cpu() == 73).all()
            torch.testing.assert_close(
                v.cpu().double(), ref, equal_nan=True, rtol=2e-5, atol=2e-5
            )
    else:
        verify(op, shape, case)


def run(row, variant, tool=False):
    op, i, shape = row["op"], row["index"], row["shape"]
    base = json.loads((HERE / row["baseline_record"]).read_text())
    rec = json.loads(
        (HERE / "round3/results" / variant / "main" / op / f"{i:02}.json").read_text()
    )
    case = cases.make(
        op, shape, cases.load(op), profile=Path(row["baseline_record"]).parts[1]
    )
    fns = {key: [] for key in (["candidate"] if tool else ["parent", "candidate"])}
    for st, step, abi in zip(rec["stages"], case.steps, base["stages"], strict=True):
        for key in fns:
            f = HERE / st[key]["file"]
            assert digest(f.read_bytes()) == st[key]["ttir"]
            ck = native.from_file(f, st["options"], st["abi"])
            if os.environ.get("TRITON_ENABLE_SANITIZER") != "true":
                assert digest(ck.kernel) == st[key]["npubin"]
            fns[key].append(native.launcher(ck, step, abi))
    defs = definitions(op, {"patterns", "DISTRIBUTIONS", "prepare"})
    modes = (
        ["normal"]
        if tool
        else defs["patterns"](shape[0]) if op == "sum" else defs["DISTRIBUTIONS"]
    )
    checks = []
    x = case.inputs[0]
    for idx, mode in enumerate(modes):
        torch.manual_seed(42 + 17 * i + idx)
        x.normal_()
        (vary_variance if op == "var_mean" else defs["prepare"])(x, mode)
        saved = x.cpu()
        for key, launches in fns.items():
            result = dict(mode=mode, label=key)
            try:
                case.clear()
                for fn in launches:
                    fn()
                torch.npu.synchronize()
                check_outputs(op, shape, mode, case)
                torch.testing.assert_close(
                    x.cpu(), saved, atol=0, rtol=0, equal_nan=True
                )
                result["passed"] = True
            except Exception:
                result.update(passed=False, error=traceback.format_exc(limit=3))
            checks.append(result)
    return dict(
        shape=shape,
        index=i,
        device=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        checks=checks,
        stages=[{k: r[k] for k in fns} for r in rec["stages"]],
        passed=all(c["passed"] for c in checks),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op")
    parser.add_argument("variant")
    parser.add_argument("tool_index", nargs="?", type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    native.init()
    for row in json.loads((HERE / "shape_results.json").read_text()):
        if row["op"] != args.op or (
            args.tool_index is not None and row["index"] != args.tool_index
        ):
            continue
        dst = (
            HERE
            / "round3_reductions/stress"
            / args.variant
            / args.op
            / f"{row['index']:02}.json"
        )
        if args.tool_index is None and dst.exists():
            continue
        res = run(row, args.variant, args.tool_index is not None)
        if args.tool_index is None:
            write(dst, res)
        else:
            assert res["passed"], res
        print(row["index"], "accuracy", res["passed"], flush=True)
