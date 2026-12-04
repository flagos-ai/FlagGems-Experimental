"""Run MindStudio against the selected sha-checked candidate of each tile family."""

import argparse
import json
import os
import subprocess
import sys
import tempfile

from baselines import write
from freeze import HERE, digest

ROOT = HERE / "mm_tiles_v1"


def run(i, mode):
    output = ROOT / "results/sanitizer" / f"{i:02}"
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{mode}.json"
    if target.exists():
        raise FileExistsError(target)
    report = output / f"{mode}.report"
    cmd = [
        "mssanitizer",
        "-t",
        mode,
        "--kernel-name=matmul_kernel",
        "--log-file=" + str(report),
        sys.executable,
        str(ROOT / "validate.py"),
        str(i),
    ]
    with tempfile.TemporaryDirectory() as temp:
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join((str(HERE), os.environ.get("PYTHONPATH", ""))),
            TRITON_ENABLE_SANITIZER=str(mode == "racecheck").lower(),
            TRITON_CACHE_DIR=temp + "/cache",
        )
        proc = subprocess.run(
            cmd,
            cwd=temp,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    (output / f"{mode}.log").write_text(proc.stdout)
    log = report.read_text() if report.exists() else ""
    end = [
        line
        for line in log.splitlines()
        if "Sanitizer finished on kernel matmul_kernel." in line
    ]
    active = f"Start {mode} sanitizer on kernel matmul_kernel" in log
    clean = active and bool(end) and all("No error detected." in line for line in end)
    clean = clean and all(
        s not in log.lower() for s in ("warning:", "error:", "no active sanitizer")
    )
    checks = [
        json.loads(line)
        for line in proc.stdout.splitlines()
        if line.startswith('{"index":')
    ]
    valid = len(checks) == 1 and "candidate" in checks[0]["accuracy"]
    if valid:
        ref = checks[0]["candidate"]
        valid = digest((HERE / ref["file"]).read_bytes()) == ref["sha256"]
    passed = proc.returncode == 0 and clean and valid
    write(
        target,
        dict(
            index=i,
            mode=mode,
            device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
            command=cmd,
            exit_code=proc.returncode,
            active=active,
            clean=clean,
            checks=checks,
            passed=passed,
        ),
    )
    print(i, mode, passed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("indices", nargs="+", type=int)
    args = p.parse_args()
    for index in args.indices:
        for mode in ("memcheck", "racecheck"):
            run(index, mode)
