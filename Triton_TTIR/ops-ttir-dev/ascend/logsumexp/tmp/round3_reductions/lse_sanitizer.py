"""MindStudio replay of a sized tile and a long two-pass kernel."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from baselines import write
from freeze import HERE

variant = "lse_dispatch_v3"
root = HERE / "round3_reductions/sanitizer" / variant
root.mkdir(exist_ok=True, parents=True)
rows = json.loads((HERE / "shape_results.json").read_text())
for i in (4, 18):
    row = next(x for x in rows if x["op"] == "logsumexp" and x["index"] == i)
    name = json.loads((HERE / row["baseline_record"]).read_text())["stages"][0]["name"]
    for mode in ("memcheck", "racecheck"):
        stem = f"{i:02}-{mode}"
        dst = root / (stem + ".json")
        if dst.exists():
            continue
        report = root / (stem + ".report")
        with tempfile.TemporaryDirectory() as cwd:
            env = dict(
                os.environ,
                TRITON_ENABLE_SANITIZER=str(mode == "racecheck").lower(),
                TRITON_CACHE_DIR=str(Path(cwd) / "cache"),
            )
            cmd = [
                "mssanitizer",
                "-t",
                mode,
                "--kernel-name=" + name,
                "--log-file=" + str(report),
                sys.executable,
                str(HERE / "round3_reductions/checks.py"),
                "logsumexp",
                variant,
                str(i),
            ]
            r = subprocess.run(
                cmd,
                cwd=cwd,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
        (root / (stem + ".log")).write_text(r.stdout)
        log = report.read_text() if report.exists() else ""
        active = (
            f"Start {mode} sanitizer on kernel {name}" in log
            and f"Sanitizer finished on kernel {name}." in log
        )
        numeric = f"{i} accuracy True" in r.stdout
        clean = (
            active
            and "No error detected" in log
            and all(
                x not in log.lower()
                for x in ("warning:", "error:", "no active sanitizer")
            )
        )
        write(
            dst,
            dict(
                shape=row["shape"],
                index=i,
                device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                command=cmd,
                kernel=name,
                target_checked=active,
                numerical_output=numeric,
                clean=clean,
                exit_code=r.returncode,
                passed=clean and numeric and r.returncode == 0,
            ),
        )
        print(stem, clean, numeric, flush=True)
