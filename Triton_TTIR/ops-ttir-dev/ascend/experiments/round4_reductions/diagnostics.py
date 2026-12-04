"""Run target-checked MindStudio and synchronized profiler on the measured candidates."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

import cases
import native
from accuracy import verify
from baselines import write
from freeze import HERE
from round4_reductions.sum import prepare

ROOT = HERE / "round4_reductions"


def sources(op, index):
    shape = cases.MATRIX[op]["shapes"][index]
    if op == "sum":
        case, calls, execs = prepare(
            index,
            shape[0],
            instrumented=os.environ.get("TRITON_ENABLE_SANITIZER") == "true",
        )
        return case, calls, execs
    var = "rows_group_v2"
    case = cases.make(op, shape, cases.load(op))
    rec = json.loads(
        (HERE / "round4/results" / var / "main" / op / f"{index:02}.json").read_text()
    )["stages"][0]
    c = {}
    for label in ("parent", "candidate"):
        ck = native.from_file(HERE / rec[label]["file"], rec["options"], rec["abi"])
        grid = tuple(rec[label]["grid"])
        args = case.steps[0][2][:6]
        runner = ck[grid]
        c[label] = [lambda f=runner: f(*args)]
    return case, c, {label: [rec[label]] for label in c}


def check(op, index, label, profiling):
    case, calls, execs = sources(op, index)
    case.clear()
    for fn in calls[label]:
        fn()
    acc = verify(op, cases.MATRIX[op]["shapes"][index], case)
    if profiling:
        from torch_npu import profiler

        dest = ROOT / "profiles" / op / f"{index:02}" / label
        with profiler.profile(
            activities=[profiler.ProfilerActivity.NPU],
            on_trace_ready=profiler.tensorboard_trace_handler(str(dest)),
            experimental_config=profiler._ExperimentalConfig(
                profiler_level=profiler.ProfilerLevel.Level1,
                aic_metrics=profiler.AiCMetrics.PipeUtilization,
            ),
        ) as p:
            for _ in range(5):
                for fn in calls[label]:
                    fn()
            torch.npu.synchronize()
            p.step()
    print(json.dumps(dict(accuracy=acc, stages=execs[label])), flush=True)


def sani(op, index):
    stem = ROOT / "sanitizer" / op / f"{index:02}"
    stem.mkdir(parents=True, exist_ok=True)
    name = "sum_partials_and_total" if op == "sum" else "var_mean_rows"
    for mode in ("memcheck", "racecheck"):
        dest = stem / (mode + ".json")
        if dest.exists():
            continue
        report = stem / (mode + ".report")
        with tempfile.TemporaryDirectory() as work:
            env = dict(
                os.environ,
                TRITON_ENABLE_SANITIZER=str(mode == "racecheck").lower(),
                TRITON_CACHE_DIR=work + "/cache",
            )
            cmd = [
                "mssanitizer",
                "-t",
                mode,
                "--kernel-name=" + name,
                "--log-file=" + str(report),
                sys.executable,
                str(Path(__file__).resolve()),
                "replay",
                op,
                str(index),
                "candidate",
            ]
            r = subprocess.run(
                cmd,
                cwd=work,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        (stem / (mode + ".log")).write_text(r.stdout)
        log = report.read_text() if report.exists() else ""
        active = (
            f"Start {mode} sanitizer on kernel {name}" in log
            and f"Sanitizer finished on kernel {name}." in log
        )
        numeric = '"accuracy":' in r.stdout
        clean = (
            active
            and "No error detected" in log
            and all(
                s not in log.lower()
                for s in ("warning:", "error:", "no active sanitizer")
            )
        )
        write(
            dest,
            dict(
                command=cmd,
                kernel=name,
                exit_code=r.returncode,
                device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                target_checked=active,
                numerical=numeric,
                clean=clean,
                passed=clean and numeric and r.returncode == 0,
            ),
        )
        print(op, index, mode, clean, numeric, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["profile", "sanitizer", "replay"])
    p.add_argument("op")
    p.add_argument("index", type=int)
    p.add_argument("label", nargs="?", default="candidate")
    a = p.parse_args()
    if a.action == "sanitizer":
        sani(a.op, a.index)
    else:
        torch.set_num_threads(4)
        native.init()
        torch.manual_seed(42 + a.index)
        check(a.op, a.index, a.label, a.action == "profile")
