"""Ascend replays of archived correctness cases, outside graph timing."""

import argparse
import ast
import json
import os
import traceback

import cases
import native
import torch
from accuracy import verify
from baselines import write
from freeze import H100_ROOT, HERE, digest, freeze
from rewrites import rewrite, round2


def definitions(op, names):
    path = H100_ROOT / op / "tmp/scripts/validate.py"
    nodes = []
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(
            getattr(t, "id", "") in names for t in node.targets
        ):
            nodes.append(node)
    namespace = dict(torch=torch, EPS=1e-5)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def kernels(op, c, variant, measured_index=None):
    paths, functions = [], []
    for step in c.steps:
        ck, rec = native.baseline(op, step)
        baseline = native.path_for(op, rec["key"], "baseline")
        if variant == "h100_port":
            # Use a measured file for this 2048-column tier. Above the widest
            # measured tier, exercise its runtime fallback on the actual N.
            n = step[2][7]
            widths = [shape[1] for shape in cases.MATRIX[op]["shapes"]]
            index = measured_index
            if index is None:
                index = min(
                    range(len(widths)),
                    key=lambda i: abs((widths[i] - 1) // 2048 - (n - 1) // 2048),
                )
            record = json.loads(
                (HERE / "h100_port/main" / op / f"{index:02}.json").read_text()
            )
            stage = record["stages"]["candidate"]
            dest = HERE / stage["file"]
            ir = dest.read_text()
            assert digest(ir) == stage["ttir"]
        else:
            dest = native.path_for(op, rec["key"], variant)
            ir = (round2 if op == "int4_gemm" else rewrite)(op, baseline.read_text())
            freeze(dest, ir)
        opt = native.from_file(dest, step[3], rec["abi"])
        functions.append([native.launcher(k, step, rec) for k in (ck, opt)])
        paths.append(
            dict(
                group=rec["key"],
                baseline=digest(baseline.read_bytes()),
                candidate=digest(ir),
            )
        )
    return paths, list(zip(*functions))


def check(op, spec, variant, helper, measured_index=None, kernel_provider=kernels):
    shape, mode, pad, eps = spec
    c = cases.make(op, shape, cases.load(op))
    if op == "layer_norm":
        m, n = shape
        x = cases.sample((m, n + pad))[:, :n]
        if mode == "constant":
            x.fill_(2)
        elif mode == "offset":
            x.add_(1000)
        elif mode == "normal":
            x.mul_(0.5).add_(-2.3)
        w, b = (torch.rand(n, device="npu", dtype=x.dtype) for _ in range(2))
        storage = torch.empty((m, n + pad), device="npu", dtype=x.dtype)
        y = storage[:, :n]
        mu, inv = [v for v, g in c.buffers[1:]]
        fn, grid, _, opts = c.steps[0]
        c.steps[0] = fn, grid, (x, y, w, b, mu, inv, n + pad, n, eps, 8192), opts
        c.inputs = (x, w, b)
    elif op == "mean":
        (x,) = c.inputs
        helper["prepare"](x, mode)
    elif op == "int4_gemm":
        a, packed, scales, z = c.inputs
        a.mul_(0.25)
        scales.mul_(0.125)
        if mode == "zero":
            a.zero_()
        elif mode == "zero_scale":
            scales.zero_()
        elif mode == "extreme_nibble":
            packed.fill_(240)
            z.fill_(7.5)
        elif mode == "constant":
            a.fill_(0.125)
            packed.fill_(136)
            z.fill_(8)
    originals = [v.cpu() for v in c.inputs]
    stages, seq = kernel_provider(op, c, variant, measured_index)
    out = dict(stages=stages, checks={})
    if op == "mean":
        ref = originals[0].double().mean(1).half().float()
        ref_native = x.float().mean(1).half().cpu().float()
    if op == "layer_norm":
        xc, wc, bc = originals
        actual_ref = torch.nn.functional.layer_norm(xc, (n,), wc, bc, eps).float()
        v64, mu_ref = torch.var_mean(xc.double(), dim=-1, correction=0)
        inv_ref = (v64 + eps).rsqrt().float()
    for label, launches in zip(("baseline", "candidate"), seq):
        try:
            c.clear()
            if op == "mean":
                c.buffers[0][0].fill_(123.0)
            if op == "layer_norm":
                storage.fill_(float("nan"))
            for launch in launches:
                launch()
            torch.npu.synchronize()
            for v, saved in zip(c.inputs, originals):
                torch.testing.assert_close(
                    v.cpu(), saved, atol=0, rtol=0, equal_nan=True
                )
            assert all((g.cpu() == 73).all() for _, g in c.buffers)
            if op == "mean":
                got = c.buffers[0][0].cpu().float()
                for oracle in (ref, ref_native):
                    torch.testing.assert_close(
                        got, oracle, atol=0.002, rtol=0.002, equal_nan=True
                    )
            elif op == "layer_norm":
                err = (y.cpu().float() - actual_ref).abs().max().item()
                assert err < 0.01, err
                torch.testing.assert_close(
                    mu.cpu(), mu_ref.float(), atol=1e-5, rtol=2e-5
                )
                torch.testing.assert_close(inv.cpu(), inv_ref, atol=1e-5, rtol=2e-4)
                assert storage[:, n:].cpu().isnan().all()
            else:
                verify(op, shape, c)
                if label == "baseline":
                    baseline_result = c.buffers[0][0].cpu()
                else:
                    assert torch.equal(baseline_result, c.buffers[0][0].cpu())
            out["checks"][label] = "PASS"
        except Exception:
            out["checks"][label] = traceback.format_exc()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("op", choices=["mean", "layer_norm", "int4_gemm"])
    p.add_argument(
        "--h100-port",
        action="store_true",
        help="check frozen LayerNorm static-unroll candidates",
    )
    a = p.parse_args()
    if a.h100_port and a.op != "layer_norm":
        p.error("--h100-port requires layer_norm")
    op = a.op
    torch.set_num_threads(4)
    torch.manual_seed(42)
    native.init()
    variant = "int4_single" if op == "int4_gemm" else "round1"
    if a.h100_port:
        variant = "h100_port"
    helper = definitions(op, {"cases", "prepare", "DISTRIBUTIONS"})
    if op == "mean":
        specs = [
            (r["shape"], d, 0, None)
            for r in cases.archived(op)["mapping"].values()
            for d in helper["DISTRIBUTIONS"]
        ]
    elif op == "layer_norm":
        specs = [
            ([m, n], d, pad, eps)
            for suite in ("full", "round2-boundaries")
            for m, n, pad, d, eps in helper["cases"](suite)
        ]
    else:
        specs = [
            (s, d, 0, None)
            for s in cases.MATRIX[op]["shapes"]
            for d in ("random", "extreme_nibble", "zero_scale", "zero", "constant")
        ]
    for i, spec in enumerate(specs):
        root = "h100_port/stress" if a.h100_port else "results/stress_v1"
        dst = HERE / root / op / f"{i:03}.json"
        if dst.exists():
            continue
        try:
            result = check(op, spec, variant, helper)
        except Exception:
            result = dict(error=traceback.format_exc())
        passed = all(
            result.get("checks", {}).get(k) == "PASS" for k in ("baseline", "candidate")
        )
        write(
            dst,
            dict(
                spec=spec,
                variant=variant,
                device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                passed=passed,
                **result,
            ),
        )
        if i % 15 == 0 or not passed:
            print(op, i, passed, flush=True)

    if a.h100_port:
        # Force the one-tile file down its runtime fallback just beyond 2048.
        spec = ([17, 2064], "normal", 16, 1e-5)
        dst = HERE / "h100_port/fallback" / op / "one_tile.json"
        if not dst.exists():
            torch.manual_seed(42)
            result = check(op, spec, variant, helper, measured_index=0)
            passed = all(v == "PASS" for v in result["checks"].values())
            write(
                dst,
                dict(
                    spec=spec,
                    measured_index=0,
                    device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                    passed=passed,
                    **result,
                ),
            )
            print(op, "forced fallback", passed, flush=True)
