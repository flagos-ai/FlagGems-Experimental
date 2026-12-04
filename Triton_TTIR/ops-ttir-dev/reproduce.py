#!/usr/bin/env python3
"""Reproduce the published TTIR tables offline or remeasure them on an isolated device."""

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def run_device_group(
    operators, platform, devices, env, variable, out, clock_plans=None
):
    """Launch each operator in one device group serially; raw files belong to the worker."""
    exits = {}
    for op in operators:
        folder = out / op
        folder.mkdir()
        log_path = out / f"{op}.log"
        print(f"[{platform}/{op}] GPU/device {devices[op]}, log {log_path}", flush=True)
        cmd = [
            sys.executable,
            str(ROOT / f"scripts/{platform}.py"),
            "--operator",
            op,
            "--output-dir",
            str(folder),
        ]
        clock_context = nullcontext()
        if clock_plans is not None:
            from scripts.h100_clocks import apply_clock_plan

            clock_context = apply_clock_plan(
                clock_plans[op],
                devices[op],
                out / "clocks" / f"{op}.json",
                folder / "raw/main.json",
            )
        with log_path.open("x") as log:
            try:
                with clock_context:
                    result = subprocess.run(
                        cmd,
                        env={**env, variable: devices[op]},
                        cwd=ROOT,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                print(f"Cannot complete replay: {exc}", file=log)
                exits[op] = 1
                continue
        if result.returncode:
            exits[op] = result.returncode
            print(
                f"[{op}] worker exited {result.returncode}; see {folder}",
                file=sys.stderr,
            )
    return exits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--platform",
        choices=["h100", "ascend"],
        help="accelerator (auto-detected by default)",
    )
    parser.add_argument(
        "--device",
        help="one idle device index, or original for the recorded H100 boards on the original node",
    )
    parser.add_argument(
        "--operator",
        help="measure one operator ID (default: all 13 on the selected platform)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="new run directory (default: runs/<timestamp>-<unique-id>)",
    )
    parser.add_argument(
        "--archive-only",
        action="store_true",
        help="rebuild the published tables and both platforms' IR on CPU",
    )
    parser.add_argument(
        "--harness-check",
        type=Path,
        metavar="CHECKOUT",
        help="evaluate the two H100 LayerNorm endpoint cases with TTIR Harness",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.05,
        metavar="FRACTION",
        help="maximum relative difference for each measured time and speedup (default: 0.05)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="with --device original, measure up to this many distinct reserved GPUs concurrently",
    )
    parser.add_argument(
        "--match-recorded-clocks",
        action="store_true",
        help="supplemental H100 replay using a stable, recorded main-run SM clock when available",
    )
    args = parser.parse_args()
    if args.match_recorded_clocks and (
        args.archive_only or args.harness_check or args.platform == "ascend"
    ):
        parser.error("--match-recorded-clocks is an H100 hardware replay option")

    if args.jobs < 1 or (args.jobs > 1 and args.device != "original"):
        parser.error(
            "use --jobs N with N >= 1; parallel runs require --device original"
        )
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("--tolerance must be a finite, nonnegative fraction")
    if args.archive_only and (
        args.platform or args.device or args.operator or args.harness_check
    ):
        parser.error(
            "--archive-only checks the full published archive; omit platform, device and operator"
        )
    if args.harness_check and (args.operator or args.platform == "ascend"):
        parser.error(
            "--harness-check uses the two published H100 LayerNorm endpoint cases"
        )
    all_cases = read_rows(REF / "cases.csv")
    if args.operator and args.operator not in {r["operator"] for r in all_cases}:
        parser.error("unknown operator: " + args.operator)
    env = os.environ.copy()
    platform = (
        "h100" if args.harness_check or args.match_recorded_clocks else args.platform
    )
    if not __debug__ or env.get("PYTHONOPTIMIZE"):
        parser.error("archive and device validation need Python assertions enabled")
    if not args.archive_only:
        if platform is None:
            detected = [
                p
                for p, command in [("h100", "nvidia-smi"), ("ascend", "npu-smi")]
                if shutil.which(command)
            ]
            if len(detected) != 1:
                parser.error("specify --platform h100 or --platform ascend")
            platform = detected[0]
        variable = (
            "CUDA_VISIBLE_DEVICES"
            if platform == "h100"
            else "ASCEND_RT_VISIBLE_DEVICES"
        )
        device = args.device if args.device is not None else env.get(variable, "")
        original = (
            device == "original" and platform == "h100" and not args.harness_check
        )
        if not device.isdecimal() and not original:
            parser.error(
                f"select one idle physical device via --device INDEX or {variable}=INDEX"
            )
        if not original:
            env[variable] = device
        env.setdefault("OMP_NUM_THREADS", "2" if platform == "h100" else "4")
    started = datetime.now(timezone.utc)
    run_id = uuid.uuid4().hex
    env["TTIR_REPRO_RUN_ID"] = run_id
    if args.output_dir:
        out = args.output_dir.resolve()
        if out.exists():
            parser.error(f"output directory already exists: {out}")
        out.mkdir(parents=True)
    else:
        runs = ROOT / "runs"
        runs.mkdir(exist_ok=True)
        out = Path(
            tempfile.mkdtemp(prefix=started.strftime("%Y%m%dT%H%M%SZ-"), dir=runs)
        )
    print(f"Output: {out}", flush=True)
    git = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    state = dict(
        run_id=run_id,
        started=started.isoformat(),
        command=sys.argv,
        python=sys.executable,
        revision=git.stdout.strip() or None,
        mode=(
            "archive"
            if args.archive_only
            else "harness" if args.harness_check else "device"
        ),
        platform=platform,
        device=None if args.archive_only else device,
        tolerance=args.tolerance,
        status="running",
    )
    status = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain"],
        capture_output=True,
        text=True,
    )
    state["uncommitted_changes"] = (
        bool(status.stdout.strip()) if status.returncode == 0 else None
    )
    save(out / "run.json", state)
    audit = subprocess.run(
        [
            sys.executable,
            str(REF / "build.py"),
            "--check",
            "--output-dir",
            str(out / "reference"),
        ],
        cwd=ROOT,
    )
    if audit.returncode == 0 and (args.archive_only or platform == "h100"):
        audit = subprocess.run(
            [
                sys.executable,
                str(REF / "h100_ir.py"),
                "--check",
                "--output-dir",
                str(out / "h100-ir"),
            ],
            cwd=ROOT,
        )
    if audit.returncode:
        state["status"] = "archive_check_failed"
    elif args.archive_only:
        ir = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/ascend.py"),
                "--verify-ir",
                "--output-dir",
                str(out / "ascend"),
            ],
            cwd=ROOT,
        )
        state["status"] = (
            "archive_verified" if ir.returncode == 0 else "ir_check_failed"
        )
    elif args.harness_check:
        check = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/harness_check.py"),
                "--checkout",
                str(args.harness_check.resolve()),
                "--output-dir",
                str(out / "harness"),
            ],
            cwd=ROOT,
            env=env,
        )
        state["status"] = (
            "harness_verified" if check.returncode == 0 else "harness_check_failed"
        )
    else:
        from scripts.compare import compare

        if platform == "h100":
            env["TTIR_REPLAY_IR_BUNDLE"] = str(out / "h100-ir")

        cases = [
            r
            for r in all_cases
            if r["platform"] == platform
            and (not args.operator or r["operator"] == args.operator)
        ]
        operators = list(dict.fromkeys(r["operator"] for r in cases))
        summaries = [
            r
            for r in read_rows(REF / "summary.csv")
            if r["platform"] == platform and r["operator"] in operators
        ]
        devices = dict.fromkeys(operators, device)
        if original:
            from scripts.h100_devices import original_devices

            try:
                devices = original_devices(cases)
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                state.update(status="device_unavailable", error=str(exc))
                save(out / "run.json", state)
                print(str(exc), file=sys.stderr)
                return 1
        clock_plans = None
        if args.match_recorded_clocks:
            from scripts.h100_clocks import clock_plan

            clock_plans = {
                op: clock_plan(op, [r for r in cases if r["operator"] == op])
                for op in operators
            }
            (out / "clocks").mkdir()
            state["clock_protocol"] = "supplemental_recorded_sm"
        state["jobs"] = args.jobs
        state["operator_devices"] = devices
        save(out / "run.json", state)
        measured = []
        errors = {}
        groups = [operators]
        if args.jobs > 1:
            groups = [
                [op for op in operators if devices[op] == device_id]
                for device_id in dict.fromkeys(devices.values())
            ]
        with ThreadPoolExecutor(max_workers=min(args.jobs, len(groups))) as pool:
            workers = [
                pool.submit(
                    run_device_group,
                    group,
                    platform,
                    devices,
                    env,
                    variable,
                    out,
                    clock_plans,
                )
                for group in groups
            ]
            for worker in workers:
                errors.update(worker.result())
        for operator in operators:
            folder = out / operator
            if (folder / "measurements.csv").is_file():
                rows = read_rows(folder / "measurements.csv")
                if any(
                    r.get("operator") != operator or r.get("run_id") != run_id
                    for r in rows
                ):
                    errors[operator] = "worker result has incorrect operator or run ID"
                else:
                    measured.extend(rows)
        comparison = compare(platform, cases, summaries, measured, args.tolerance, out)
        print(
            f"Per-shape agreement within {args.tolerance:.1%}: "
            f"{comparison['passed_cases']}/{comparison['expected_cases']}."
        )
        for row in read_rows(out / "summary.csv"):
            print(
                f"  {row['operator']}: geometric mean {row['measured_geometric_speedup'] or 'missing'} "
                f"(paper {row['report_geometric_speedup']}), shapes {row['passed_cases']}/{row['total_cases']}"
            )
        state["comparison"] = comparison
        state["worker_errors"] = errors
        state["status"] = (
            "matched" if comparison["passed"] and not errors else "did_not_match"
        )
    state["finished"] = datetime.now(timezone.utc).isoformat()
    save(out / "run.json", state)
    print(f"{state['status']}  {out / 'run.json'}")
    return (
        0
        if state["status"] in ("archive_verified", "harness_verified", "matched")
        else 1
    )


if __name__ == "__main__":
    sys.exit(main())
