"""Run isolated sanitizer checks on newly exported baseline and candidate files."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
out = ROOT / "results" / "sanitizer"
out.mkdir(parents=True, exist_ok=True)
for label in ("baseline", "candidate"):
    for mode in ("memcheck", "racecheck"):
        stem = label + "-" + mode
        report = out / (stem + ".report")
        with tempfile.TemporaryDirectory() as temp:
            env = dict(
                os.environ,
                TRITON_ENABLE_SANITIZER=str(mode == "racecheck").lower(),
                TRITON_CACHE_DIR=temp + "/cache",
            )
            cmd = [
                "mssanitizer",
                "-t",
                mode,
                "--kernel-name=matmul_kernel",
                "--log-file=" + str(report),
                sys.executable,
                str(ROOT / "check.py"),
                label,
            ]
            proc = subprocess.run(
                cmd,
                cwd=temp,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        (out / (stem + ".log")).write_text(proc.stdout)
        log = report.read_text() if report.exists() else ""
        active = f"Start {mode} sanitizer on kernel matmul_kernel" in log
        finish = "Sanitizer finished on kernel matmul_kernel. No error detected."
        clean = (
            active
            and finish in log
            and all(
                finish in line
                for line in log.splitlines()
                if "Sanitizer finished on kernel" in line
            )
            and "warning:" not in log.lower()
            and "error:" not in log.lower()
        )
        numeric = "'accuracy':" in proc.stdout
        data = dict(
            label=label,
            mode=mode,
            device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
            command=cmd,
            exit_code=proc.returncode,
            target_checked=active,
            clean=clean,
            numerical_output=numeric,
            passed=proc.returncode == 0 and clean and numeric,
        )
        (out / (stem + ".json")).write_text(json.dumps(data, indent=2) + "\n")
        print(stem, data, flush=True)
