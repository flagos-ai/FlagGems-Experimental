"""Run the pinned TTIR Harness H100 LayerNorm matrix with its published proposer."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
COMMIT = "857b0b9f418a024074e0c9973fb8057944f74779"
CANDIDATE = "6516d6ee0fce3d559cb288ab700f3000e9448f4756ef895a904ae434c166d9db"
EXAMPLES = (
    "h100_layer_norm_matrix.json",
    "h100_layer_norm_case.py",
    "replay_h100_layer_norm.py",
)


def snapshot(checkout, dest):
    git = ["git", "-C", str(checkout)]
    names = subprocess.check_output(
        git
        + [
            "ls-tree",
            "-r",
            "--name-only",
            COMMIT,
            "ttir_harness",
            *(f"examples/{f}" for f in EXAMPLES),
        ],
        text=True,
    ).splitlines()
    if not names:
        raise ValueError(f"Missing TTIR Harness revision {COMMIT}")
    for name in names:
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(subprocess.check_output(git + ["show", f"{COMMIT}:{name}"]))


def execute(out, src, env, *args, filename=None):
    cmd = [sys.executable, "-m", "ttir_harness", *map(str, args)]
    print(f"Harness {args[0]} {' '.join(str(v) for v in args[1:3])}", flush=True)
    with (out / "harness.log").open("a") as log:
        log.write(f"$ {cmd!r}\n")
        log.flush()
        if filename:
            with filename.open("xb") as summary:
                subprocess.run(
                    cmd, env=env, cwd=src, check=True, stdout=summary, stderr=log
                )
        else:
            subprocess.run(
                cmd, env=env, cwd=src, check=True, stdout=log, stderr=subprocess.STDOUT
            )


def compare_to_paper(summary, out):
    with (REPOSITORY / "reference/cases.csv").open(newline="") as file:
        reference = {
            tuple(json.loads(r["shape"])): r
            for r in csv.DictReader(file)
            if r["platform"] == "h100" and r["operator"] == "layer_norm"
        }
    report = []
    for case in summary["cases"]:
        if "record" not in case or "speedup" not in case:
            continue
        measured = json.loads((out / case["run"] / case["record"]).read_text())
        times = measured["timing"]["median_us"]
        original = reference[tuple(case["shape"])]
        point = dict(
            shape=json.dumps(case["shape"]),
            selection=case["status"],
            selected_sha256=case["selected_sha256"],
            source=(Path(case["run"]) / case["record"]).as_posix(),
            report_line=original["report_line"],
        )
        for name, observed in (
            ("baseline_us", times["baseline"]),
            ("optimized_us", times["candidate"]),
            ("speedup", case["speedup"]),
        ):
            historical = float(original[name])
            point.update(
                {
                    f"paper_{name}": historical,
                    f"harness_{name}": observed,
                    f"signed_relative_difference_{name}": (observed - historical)
                    / historical,
                }
            )
        report.append(point)
    if report:
        with (out / "paper_comparison.csv").open("x", newline="") as stream:
            w = csv.DictWriter(stream, report[0], lineterminator="\n")
            w.writeheader()
            w.writerows(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdecimal() or not __debug__:
        parser.error(
            "Set CUDA_VISIBLE_DEVICES to one idle H100 and enable Python assertions."
        )
    try:
        import torch
        import triton
    except ImportError as exc:
        parser.error(f"Install the H100 PyTorch/Triton environment: {exc}")

    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
        or "H100" not in torch.cuda.get_device_name(0)
        or triton.__version__ != "3.7.0"
    ):
        parser.error("The matrix requires one visible NVIDIA H100 and Triton 3.7.0.")
    checkout = args.checkout.resolve(strict=True)
    out = args.output_dir.resolve()
    if out.is_relative_to(checkout):
        parser.error("Choose an output directory outside the harness checkout.")
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        parser.error("The output directory must be empty.")
    src = out / "harness-src"
    snapshot(checkout, src)
    env = dict(
        os.environ,
        PYTHONPATH=str(src),
        PYTHONDONTWRITEBYTECODE="1",
        TTIR_HARNESS_HOME=str(out / "state"),
    )
    env.setdefault("OMP_NUM_THREADS", "4")
    manifest = out / "matrix.json"
    shutil.copyfile(src / "examples/h100_layer_norm_matrix.json", manifest)
    spec = json.loads(manifest.read_text())
    (out / "revision.txt").write_text(COMMIT + "\n")
    failures = []
    for case in spec["cases"]:
        run = out / case["run"]
        try:
            execute(
                out,
                src,
                env,
                "optimize",
                "--run",
                run,
                "--device",
                "cuda",
                "--source",
                REPOSITORY / "H100/layer_norm/original_triton.py",
                "--case",
                src / "examples/h100_layer_norm_case.py",
                "--shape",
                *case["shape"],
                "--knowledge-mode",
                "off",
                "--knowledge-dir",
                out / f"kb-{case['run']}",
                "--max-rounds",
                "1",
                "--agent",
                sys.executable,
                src / "examples/replay_h100_layer_norm.py",
                REPOSITORY,
            )
            execute(
                out, src, env, "replay", "--run", run, "--seed", spec["replay_seed"]
            )
        except subprocess.CalledProcessError:
            failures.append(case["run"])
    path = out / "summary.json"
    execute(out, src, env, "summarize", "--manifest", manifest, filename=path)
    summary = json.loads(path.read_text())
    if summary["complete"]:
        compare_to_paper(summary, out)
    if (
        failures
        or not summary["complete"]
        or summary["counts"] != {"selected": 2}
        or summary["metric_source"] != "post_selection_replay"
        or summary["replay_seed"] != 1091
        or len(summary["cases"]) != 2
        or any(
            c.get("selected_sha256") != CANDIDATE
            or hashlib.sha256(
                (out / c["run"] / "optimized.ttir").read_bytes()
            ).hexdigest()
            != CANDIDATE
            for c in summary["cases"]
        )
    ):
        raise SystemExit(
            f"Harness did not verify both published candidates; inspect {path} and {out / 'harness.log'}."
        )
    print(
        f"Both published candidates selected; replay geometric mean {summary['geometric_mean_speedup']:.6f}x. {path}"
    )


if __name__ == "__main__":
    main()
