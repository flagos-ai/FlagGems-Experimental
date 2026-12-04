"""Check the local and merge kernels independently, even when the symbol matches."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from baselines import write
from freeze import HERE
from topk_r5.checks.validate import DISTS, PREFIX_DISTS, load_stages


def run(records, output, index, stage, mode, distribution):
    shape, metas = load_stages(records, index)
    name = metas[stage]["name"]
    root = output / f"{index:02}" / ("local" if stage == 0 else "merge")
    root.mkdir(parents=True, exist_ok=True, mode=0o750)
    destination = root / (mode + ".json")
    if destination.exists():
        saved = json.loads(destination.read_text())
        assert saved["ttir"] == metas[stage]["ttir"]
        return
    report = root / (mode + ".report")
    cmd = [
        "mssanitizer",
        "-t",
        mode,
        "--kernel-name=" + name,
        "--log-file=" + str(report.resolve()),
        sys.executable,
        str(HERE / "topk_r5/checks/tool_replay.py"),
        str(records.resolve()),
        str(index),
        str(stage),
        distribution,
    ]
    with tempfile.TemporaryDirectory() as temp:
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join((str(HERE), os.environ.get("PYTHONPATH", ""))),
            TRITON_CACHE_DIR=temp + "/cache",
            TRITON_ENABLE_SANITIZER=str(mode == "racecheck").lower(),
        )
        proc = subprocess.run(
            cmd,
            cwd=temp,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    (root / (mode + ".log")).write_text(proc.stdout)
    log = report.read_text() if report.exists() else ""
    active = f"Start {mode} sanitizer on kernel {name}" in log
    finishes = [
        s for s in log.splitlines() if f"Sanitizer finished on kernel {name}." in s
    ]
    clean = (
        active and bool(finishes) and all("No error detected." in s for s in finishes)
    )
    clean = clean and all(
        s not in log.lower() for s in ["warning:", "error:", "no active sanitizer"]
    )
    checks = [
        json.loads(s) for s in proc.stdout.splitlines() if s.startswith('{"index":')
    ]
    numeric = (
        len(checks) == 1
        and checks[0]["passed"]
        and checks[0]["selected_stage"] == stage
        and checks[0]["stages"][stage]["ttir"] == metas[stage]["ttir"]
    )
    result = dict(
        index=index,
        shape=shape,
        stage=stage,
        name=name,
        mode=mode,
        ttir=metas[stage]["ttir"],
        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        command=cmd,
        exit_code=proc.returncode,
        target_checked=active,
        clean=clean,
        numerical_output=numeric,
        checks=checks,
        passed=proc.returncode == 0 and numeric and clean,
    )
    write(destination, result)
    print(
        index,
        stage,
        mode,
        result["passed"],
        result["clean"],
        result["numerical_output"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--indices", nargs="+", type=int, default=[0])
    p.add_argument(
        "--distribution", choices=(*DISTS, *PREFIX_DISTS), default="mixed_zero"
    )
    a = p.parse_args()
    for index in a.indices:
        for stage in range(2):
            for mode in ("memcheck", "racecheck"):
                run(a.records, a.output, index, stage, mode, a.distribution)
