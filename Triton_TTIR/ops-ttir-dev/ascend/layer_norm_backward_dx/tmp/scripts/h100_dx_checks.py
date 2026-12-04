"""Replay archived dX stress cases and check the exact performance candidate with MindStudio."""

# A direct CLI launch can resolve this operator-local script outside the engine.
if __name__ == "__main__" and __package__ is None:
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments"))

import argparse
import functools
import json
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import native
import torch
from baselines import write
from freeze import HERE, digest
from stress import definitions

OP = "layer_norm_backward_dx"
ROOT = HERE / "h100_port"
NAME = "layer_norm_bwd_dx"
# One measured representative from each distinct compiled group.
GROUPS = [(1024, 0), (2048, 1), (4096, 3), (8192, 7), (16384, 15)]


@functools.cache
def kernel(index, variant):
    rec = json.loads((ROOT / "main" / OP / f"{index:02}.json").read_text())
    stage = rec["stages"][variant]
    path = HERE / stage["file"]
    assert digest(path.read_bytes()) == stage["ttir"]
    ck = native.from_file(path, rec["options"], rec["abi"])
    if os.getenv("TRITON_ENABLE_SANITIZER", "false") != "true":
        assert digest(ck.kernel) == stage["npubin"]
    return ck, stage["ttir"]


def check(
    spec, seed, variant="candidate", hash_output=False, load_kernel=None, grid_for=None
):
    m, n, pad, mode = spec[:4]
    torch.manual_seed(seed)
    if load_kernel is None:
        ck, sha = kernel(next(idx for largest, idx in GROUPS if n <= largest), variant)
    else:
        ck, sha = load_kernel(n)
    stride = n + pad
    assert n % 16 == stride % 16 == 0
    x = torch.randn((m, stride), dtype=torch.float16)
    dy = torch.randn_like(x)
    w = torch.randn(n, dtype=x.dtype)
    xv, dyv = x[:, :n], dy[:, :n]
    if mode == "normal":
        xv.mul_(0.5).add_(-2.3)
    elif mode == "offset":
        xv.add_(1000)
    elif mode == "constant":
        xv.fill_(2)
    elif mode == "lowvar":
        xv.mul_(0.001).add_(1)
    elif mode == "zero_dy":
        dyv.zero_()
    else:
        offset = spec[4]
        xv.fill_(offset)
        if mode == "noise":
            xv.add_((torch.randn((m, n)) * 0.02).half())
        else:
            xv[:, 0] = offset + max(offset / 1024, 0.125)
        if mode == "correlated":
            dyv.copy_(xv - offset)
            w.fill_(1)
        elif mode == "alternating":
            dyv.fill_(1)
            w.fill_(1)
            w[1::2] = -1

    mu, inv = torch.empty(m), torch.empty(m)
    for off in range(0, m, 64):
        rows = slice(off, off + 64)
        v, u = torch.var_mean(xv[rows].double(), dim=1, correction=0)
        mu[rows], inv[rows] = u, (v + 1e-5).rsqrt()
    inputs = (dy, x, w, mu, inv)
    dev = tuple(t.npu() for t in inputs)
    # Include end guards even when rows have zero padding.
    buf = torch.full((m * stride + 32,), float("nan"), device="npu", dtype=x.dtype)
    out = buf[16:-16].view(m, stride)
    grid = (m, 1, 1) if grid_for is None else grid_for(m, n)
    ck[grid](out, *dev, stride, n)
    torch.npu.synchronize()
    assert buf[:16].cpu().isnan().all() and buf[-16:].cpu().isnan().all()
    actual = out.cpu()
    assert actual[:, n:].isnan().all()
    for orig, device in zip(inputs, dev):
        assert torch.equal(orig, device.cpu())
    max_abs = native_abs = err2 = ref2 = 0.0
    for off in range(0, m, 64):
        rows = slice(off, off + 64)
        xx, dd = xv[rows].double(), dyv[rows].double()
        xhat = (xx - mu[rows, None]) * inv[rows, None]
        wd = w.double() * dd
        ref = (
            wd - xhat * (xhat * wd).mean(1, keepdim=True) - wd.mean(1, keepdim=True)
        ) * inv[rows, None]
        got = actual[rows, :n].double()
        torch.testing.assert_close(got, ref, rtol=0.01, atol=0.01)
        native_ref = torch.ops.aten.native_layer_norm_backward(
            dd,
            xx,
            [n],
            mu[rows, None].double(),
            inv[rows, None].double(),
            w.double(),
            None,
            [True, False, False],
        )[0]
        torch.testing.assert_close(got, native_ref, rtol=0.01, atol=0.01)
        max_abs = max(max_abs, (got - ref).abs().max().item())
        native_abs = max(native_abs, (got - native_ref).abs().max().item())
        err2 += (got - ref).square().sum().item()
        ref2 += ref.square().sum().item()
    rms = (err2 / max(ref2, m * n)) ** 0.5
    assert rms <= 0.003
    if m * n <= 4096:
        leaf = xv.double().requires_grad_()
        y = torch.nn.functional.layer_norm(leaf, (n,), w.double(), None, 1e-5)
        (auto,) = torch.autograd.grad(y, leaf, dyv.double())
        torch.testing.assert_close(actual[:, :n].double(), auto, rtol=0.01, atol=0.01)
    return dict(
        **(
            {"output_sha256": digest(actual[:, :n].contiguous().numpy().tobytes())}
            if hash_output
            else {}
        ),
        ttir=sha,
        fp64_max_abs=max_abs,
        native_max_abs=native_abs,
        normalized_rms=rms,
        guards=True,
        immutable_inputs=True,
        passed=True,
    )


def stress(root=ROOT, load_kernel=None, grid_for=None):
    cases = definitions(OP, {"cases"})["cases"]
    specs = list(dict.fromkeys(cases("full") + cases("round2-boundaries")))
    extended = [
        (17, n, 16, dist, offset)
        for n in [1024, 1536, 3072, 8192, 8704, 15872]
        for offset in (32.0, 256.0, 4096.0)
        for dist in ("noise", "outlier", "correlated", "alternating")
    ]
    for i, spec in enumerate(specs + extended):
        dst = root / "stress" / OP / f"{i:03}.json"
        if dst.exists():
            continue
        seed = (42 if i < len(specs) else 47) + i
        try:
            result = check(spec, seed, load_kernel=load_kernel, grid_for=grid_for)
        except Exception:
            result = dict(passed=False, error=traceback.format_exc())
        write(
            dst,
            dict(
                spec=spec,
                seed=seed,
                device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                **result,
            ),
        )
        if i % 10 == 0 or not result["passed"]:
            print(i, spec, result["passed"], flush=True)


def sanitizer(control=False):
    out = ROOT / ("memcheck_controls" if control else "sanitizer") / OP
    out.mkdir(parents=True, exist_ok=True)
    widths = [1008, 15872] if control else [1008, 15872, 1536, 3072, 4608]
    runs = (
        [("memcheck", "parent"), ("memcheck", "candidate")]
        if control
        else [("memcheck", "candidate"), ("racecheck", "candidate")]
    )
    for n in widths:
        for mode, variant in runs:
            stem = f"n{n}-{mode}" + ("-" + variant if control else "")
            dst = out / (stem + ".json")
            if dst.exists():
                continue
            report = out / (stem + ".report")
            with tempfile.TemporaryDirectory() as wd:
                cmd = [
                    "mssanitizer",
                    "-t",
                    mode,
                    "--kernel-name=" + NAME,
                    "--log-file=" + str(report),
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "one",
                    str(n),
                ]
                if control:
                    cmd.append(variant)
                proc = subprocess.run(
                    cmd,
                    cwd=wd,
                    env=dict(
                        os.environ,
                        TRITON_ENABLE_SANITIZER=str(mode == "racecheck").lower(),
                        TRITON_CACHE_DIR=str(Path(wd) / "cache"),
                    ),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            (out / (stem + ".log")).write_text(proc.stdout)
            log = report.read_text() if report.exists() else ""
            started = f"Start {mode} sanitizer on kernel {NAME}" in log
            done = [
                line
                for line in log.splitlines()
                if f"Sanitizer finished on kernel {NAME}." in line
            ]
            warnings = log.lower().count("warning:")
            passed = (
                started
                and bool(done)
                and all("No error detected." in line for line in done)
                and "No active sanitizer" not in log
                and not warnings
                and "error:" not in log.lower()
                and proc.returncode == 0
                and '"passed": true' in proc.stdout
            )
            write(
                dst,
                dict(
                    target_checked=started,
                    passed=passed,
                    warnings=warnings,
                    exit_code=proc.returncode,
                    device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                    command=cmd,
                ),
            )
            print(stem, passed, flush=True)
        if control:
            entries, warning_lines = {}, {}
            for variant in ("parent", "candidate"):
                stem = f"n{n}-memcheck-{variant}"
                report = (out / (stem + ".report")).read_text()
                diagnostics = (out / (stem + ".log")).read_text()
                (result,) = [
                    json.loads(line)
                    for line in diagnostics.splitlines()
                    if line.startswith('{"output_sha256"')
                ]
                entries[variant] = result
                warning_lines[variant] = sorted(
                    line for line in report.splitlines() if "Warning:" in line
                )
            comparison = dict(
                spec=[3, n, 16, "normal"],
                seed=42,
                device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                results=entries,
                output_bitwise_equal=entries["candidate"]["output_sha256"]
                == entries["parent"]["output_sha256"],
                warning_lines_identical=warning_lines["candidate"]
                == warning_lines["parent"],
                warning_count={key: len(value) for key, value in warning_lines.items()},
            )
            write(out / f"n{n}-comparison.json", comparison)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["stress", "sanitizer", "control", "one"])
    p.add_argument("width", nargs="?", type=int)
    p.add_argument(
        "variant", nargs="?", choices=["candidate", "parent"], default="candidate"
    )
    a = p.parse_args()
    if a.task in ("sanitizer", "control"):
        sanitizer(control=a.task == "control")
    else:
        torch.set_num_threads(4)
        native.init()
        if a.task == "one":
            print(
                json.dumps(
                    check((3, a.width, 16, "normal"), 42, a.variant, hash_output=True)
                )
            )
        else:
            stress()
