"""Check one launch per path, retaining instrumentation errors and missed kernels."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "experiments" / "round4_vector"
TARGET = "add_kernel"
SIZES = (1025, 65537, 1048577, (65535 - 1) * 1024 + 1)


def run(n, mode):
    variant = os.environ.get("TTIR_VECTOR_VARIANT", "v4_general")
    out = (
        ROOT
        / ("sanitizer" if variant == "v4_general" else "sanitizer_" + variant)
        / str(n)
    )
    out.mkdir(parents=True, exist_ok=True)
    report = out / f"{mode}.report"
    dst = out / f"{mode}.json"
    if dst.exists():
        return
    command = [
        "mssanitizer",
        "-t",
        mode,
        f"--kernel-name={TARGET}",
        "--log-file=" + str(report),
        sys.executable,
        str(ROOT / "validate.py"),
        "one",
        str(n),
    ]
    with tempfile.TemporaryDirectory() as work:
        env = dict(
            os.environ,
            PYTHONPATH=str(ROOT.parent),
            TRITON_CACHE_DIR=str(Path(work) / "cache"),
            TRITON_ENABLE_SANITIZER=str(mode == "racecheck").lower(),
        )
        p = subprocess.run(
            command,
            cwd=work,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    (out / f"{mode}.log").write_text(p.stdout)
    text = report.read_text() if report.exists() else ""
    target = f"Start {mode} sanitizer on kernel {TARGET}" in text
    finishes = [
        s for s in text.splitlines() if f"Sanitizer finished on kernel {TARGET}." in s
    ]
    warnings = [s for s in text.splitlines() if "warning:" in s.lower()]
    errors = [s for s in text.splitlines() if "error:" in s.lower()]
    results = [
        json.loads(line) for line in p.stdout.splitlines() if line.startswith('{"n":')
    ]
    numeric = bool(
        len(results) == 1 and results[0]["accuracy"] and results[0]["n"] == n
    )
    clean = bool(
        target
        and finishes
        and all("No error detected" in s for s in finishes)
        and not (warnings or errors)
    )
    passed = bool(
        p.returncode == 0 and numeric and clean and "No active sanitizer" not in text
    )
    dst.write_text(
        json.dumps(
            dict(
                n=n,
                device=env["ASCEND_RT_VISIBLE_DEVICES"],
                mode=mode,
                exit=p.returncode,
                target=target,
                numeric=numeric,
                clean=clean,
                passed=passed,
                command=command,
                warnings=len(warnings),
                errors=len(errors),
                summary=results,
            ),
            indent=2,
        )
        + "\n"
    )
    print(n, mode, passed, flush=True)


if __name__ == "__main__":
    sizes = (
        (1024, *SIZES)
        if os.environ.get("TTIR_VECTOR_VARIANT") == "v4_aligned"
        else SIZES
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=sizes)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("racecheck", "memcheck"),
        default=("memcheck", "racecheck"),
    )
    args = parser.parse_args()
    for n in args.sizes:
        for mode in args.modes:
            run(n, mode)
