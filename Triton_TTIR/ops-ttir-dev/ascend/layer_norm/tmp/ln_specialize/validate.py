"""Run from ascend/experiments with PYTHONPATH=. against the frozen exact-width files."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import cases
import native
import stress
import torch
from accuracy import verify
from baselines import write
from freeze import HERE, digest

OP = "layer_norm"
TARGET = "_layer_norm_fwd_fused"
ROOT = HERE / "ln_specialize"
WIDTHS = [n for m, n in cases.MATRIX[OP]["shapes"]]


def compile_for(step, variant, index):
    record = json.loads((HERE / "h100_port/main" / OP / f"{index:02}.json").read_text())
    source = record["stages"]["candidate"]
    if variant == "parent":
        path = HERE / source["file"]
        assert digest(path.read_bytes()) == source["ttir"]
    else:
        path = ROOT / "ir" / variant / f"{WIDTHS[index]}.ttir"
    kernel = native.from_file(path, record["options"], record["abi"])
    binary = digest(kernel.kernel)
    if variant == "parent":
        assert binary == source["npubin"]
    assert record["options"] == step[3]
    indices = [i for i in range(len(step[2])) if i not in step[0].constexprs]
    assert len(indices) == len(record["abi"])
    info = dict(
        file=str(path.relative_to(HERE)), ttir=digest(path.read_bytes()), npubin=binary
    )
    return native.launcher(kernel, step, dict(runtime_indices=indices)), info


def kernels(op, case, variant, index):
    (step,) = case.steps
    n = step[2][7]
    if index is None:
        index = min(range(len(WIDTHS)), key=lambda i: abs(WIDTHS[i] - n))
    parent, old = compile_for(step, "parent", index)
    changed, new = compile_for(step, variant, index)
    path = "exact" if n == WIDTHS[index] else "fallback"
    return [
        dict(specialized_width=WIDTHS[index], path=path, baseline=old, candidate=new)
    ], [[parent], [changed]]


def run_stress(variant):
    helper = stress.definitions(OP, {"cases"})
    specs = [
        ([m, n], mode, pad, eps)
        for suite in ("full", "round2-boundaries")
        for m, n, pad, mode, eps in helper["cases"](suite)
    ]
    assert len(specs) == 262
    specs.append(([17, 2064], "normal", 16, 1e-5))
    for i, spec in enumerate(specs):
        dst = ROOT / "stress" / variant / f"{i:03}.json"
        if dst.exists():
            continue
        index = 0 if i == 262 else None
        seed = 42 + i
        torch.manual_seed(seed)
        try:
            result = stress.check(
                OP, spec, variant, helper, index, kernel_provider=kernels
            )
        except Exception:
            result = dict(error=traceback.format_exc())
        passed = all(
            result.get("checks", {}).get(k) == "PASS" for k in ("baseline", "candidate")
        )
        write(
            dst,
            dict(
                spec=spec,
                seed=seed,
                passed=passed,
                device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                **result,
            ),
        )
        if i % 40 == 0 or not passed:
            print(i, passed, flush=True)


def launch_one(variant, index):
    shape = [4, WIDTHS[index]]
    case = cases.make(OP, shape, cases.load(OP))
    (step,) = case.steps
    launch, stage = compile_for(step, variant, index)
    case.clear()
    launch()
    print(
        json.dumps(dict(stage=stage, accuracy=verify(OP, shape, case), shape=shape)),
        flush=True,
    )


def run_sanitizer(variant):
    for index in (0, 11, 29):
        for mode in ("memcheck", "racecheck"):
            out = ROOT / "sanitizer" / variant / str(WIDTHS[index])
            out.mkdir(parents=True, exist_ok=True)
            if (out / f"{mode}.json").exists():
                continue
            report = out / f"{mode}.report"
            command = [
                "mssanitizer",
                "-t",
                mode,
                "--kernel-name=" + TARGET,
                "--log-file=" + str(report),
                sys.executable,
                str(Path(__file__).resolve()),
                "one",
                variant,
                str(index),
            ]
            with tempfile.TemporaryDirectory() as work:
                env = dict(
                    os.environ,
                    PYTHONPATH=str(HERE),
                    TRITON_CACHE_DIR=str(Path(work) / "cache"),
                    TRITON_ENABLE_SANITIZER=str(mode == "racecheck").lower(),
                )
                proc = subprocess.run(
                    command,
                    cwd=work,
                    env=env,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                )
            (out / f"{mode}.log").write_text(proc.stdout)
            log = report.read_text() if report.exists() else ""
            checked = f"Start {mode} sanitizer on kernel {TARGET}" in log
            finish = [
                line
                for line in log.splitlines()
                if f"Sanitizer finished on kernel {TARGET}." in line
            ]
            warnings = [line for line in log.splitlines() if "warning:" in line.lower()]
            errors = [line for line in log.splitlines() if "error:" in line.lower()]
            records = [
                json.loads(s)
                for s in proc.stdout.splitlines()
                if s.startswith('{"stage":')
            ]
            numeric = len(records) == 1 and records[0]["accuracy"]["guards"]
            clean = (
                checked
                and bool(finish)
                and all("No error detected." in s for s in finish)
            )
            passed = (
                proc.returncode == 0
                and clean
                and numeric
                and not warnings
                and not errors
                and "No active sanitizer" not in log
            )
            write(
                out / f"{mode}.json",
                dict(
                    passed=bool(passed),
                    target_checked=checked,
                    numeric=bool(numeric),
                    command=command,
                    exit_code=proc.returncode,
                    finish=finish,
                    warning_count=len(warnings),
                    error_count=len(errors),
                    device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                    checks=records,
                ),
            )
            print(index, mode, passed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["stress", "sanitize", "one"])
    parser.add_argument("variant", choices=["exact", "reuse"])
    parser.add_argument("index", nargs="?", type=int, choices=range(len(WIDTHS)))
    a = parser.parse_args()
    if a.action == "sanitize":
        run_sanitizer(a.variant)
    else:
        torch.set_num_threads(4)
        torch.manual_seed(42)
        native.init()
        if a.action == "one":
            if a.index is None:
                parser.error("one requires --index")
            launch_one(a.variant, a.index)
        else:
            run_stress(a.variant)
