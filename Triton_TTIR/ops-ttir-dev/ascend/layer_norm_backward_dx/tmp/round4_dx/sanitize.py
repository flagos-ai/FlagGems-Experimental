"""Check representative compact-grid dX launches under MindStudio."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[3] / "experiments"
TARGET = "layer_norm_bwd_dx"
for n in [1024, 2560, 15872]:
    for mode in ["memcheck", "racecheck"]:
        root = HERE / "round4/validation/dx_batch_v3/sanitizer" / str(n)
        root.mkdir(parents=True, exist_ok=True)
        report = root / f"{mode}.report"
        with tempfile.TemporaryDirectory() as work:
            cmd = [
                "mssanitizer",
                "-t",
                mode,
                "--kernel-name=" + TARGET,
                "--log-file=" + str(report),
                sys.executable,
                str(HERE / "round4_dx_checks.py"),
                "one",
                str(n),
            ]
            proc = subprocess.run(
                cmd,
                cwd=work,
                env=dict(
                    os.environ,
                    TRITON_CACHE_DIR=str(Path(work) / "cache"),
                    TRITON_ENABLE_SANITIZER=str(mode == "racecheck").lower(),
                ),
                capture_output=True,
                text=True,
            )
        log = proc.stdout + proc.stderr
        (root / f"{mode}.log").write_text(log)
        text = report.read_text() if report.exists() else ""
        start = f"Start {mode} sanitizer on kernel {TARGET}" in text
        end = [
            line
            for line in text.splitlines()
            if f"Sanitizer finished on kernel {TARGET}." in line
        ]
        numeric = any(
            json.loads(line).get("passed")
            for line in proc.stdout.splitlines()
            if line.startswith('{"ttir"')
        )
        clean = (
            start
            and bool(end)
            and all("No error detected." in line for line in end)
            and not any(
                t in text.lower() for t in ("warning:", "error:", "no active sanitizer")
            )
        )
        data = dict(
            command=cmd,
            device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
            status=proc.returncode,
            target_checked=start,
            numerical=numeric,
            passed=bool(clean and numeric and proc.returncode == 0),
        )
        (root / f"{mode}.json").write_text(json.dumps(data, indent=2) + "\n")
        print(n, mode, data["passed"], flush=True)
