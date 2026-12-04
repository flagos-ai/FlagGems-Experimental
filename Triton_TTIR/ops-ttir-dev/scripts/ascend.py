"""Reproduce the final Ascend 910C report with its archived NPU graph benchmarks."""

import argparse
import csv
import importlib.util
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[1] / "ascend" / "experiments"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--operator", help="operator ID (default: the full matrix)")
    parser.add_argument(
        "--verify-ir",
        action="store_true",
        help="regenerate the selected final TTIR on CPU and verify its SHA-256",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O or PYTHONOPTIMIZE to enable numerical checks.")
    if not args.verify_ir:
        visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
        if not visible.isdecimal():
            parser.error(
                "Set ASCEND_RT_VISIBLE_DEVICES to one idle physical 910C device."
            )
        if importlib.util.find_spec("torch_npu") is None:
            parser.error(
                "Install the 910C environment specified in ascend/environment.json (torch_npu missing)."
            )
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(
        (out / name).exists()
        for name in ("ir", "ir.csv", "raw", "measurements.csv", "repeat.csv")
    ):
        parser.error("Choose a fresh output directory for this run.")
    cmd = [sys.executable, str(EXPERIMENTS / "final_replay.py"), str(out)]
    env = os.environ.copy()
    env.setdefault("TTIR_REPRO_RUN_ID", uuid.uuid4().hex)
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    selection = ["--operator", args.operator] if args.operator else []
    subprocess.run(
        cmd + ["--mode", "ir", *selection], cwd=EXPERIMENTS, env=env, check=True
    )
    if args.verify_ir:
        return
    operators = (
        [args.operator]
        if args.operator
        else list(json.loads((EXPERIMENTS / "matrix.json").read_text())["operators"])
    )
    # A failed worker retains each case that already passed raw-record validation.
    # Propagate its exit status after including those cases in the platform table.
    for mode, filename in (("main", "measurements.csv"), ("repeat", "repeat.csv")):
        rows = []
        try:
            for op in operators:
                worker = subprocess.run(
                    cmd + ["--mode", mode, "--operator", op],
                    cwd=EXPERIMENTS,
                    env=env,
                )
                table = out / "raw" / mode / op / "measurements.csv"
                if table.is_file():
                    with table.open(newline="") as stream:
                        rows.extend(csv.DictReader(stream))
                worker.check_returncode()
                if not table.is_file():
                    raise RuntimeError(f"{op}: worker completed without {table}")
        finally:
            if rows:
                with (out / filename).open("x", newline="") as stream:
                    writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(rows)


if __name__ == "__main__":
    main()
