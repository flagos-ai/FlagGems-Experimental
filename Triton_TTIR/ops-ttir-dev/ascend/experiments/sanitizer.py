"""Check representative kernels with MindStudio on a separately isolated device."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from freeze import HERE

CANDIDATES = {
    "attention_dkdv": "flat_heads",
    "int4_gemm": "int4_single",
    "layer_norm": "round1",
    "layer_norm_backward_dx": "round1",
    "logsumexp": "round2",
    "mean": "round1",
    "mm": "mm_even_k_single",
    "moe_routing": "round2",
    "norm_quant": "round2",
    "partial_topk": "topk_local",
    "sum": "round1",
    "var_mean": "round1",
    "vector_add": "round1",
}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ops", nargs="+", choices=CANDIDATES)
    p.add_argument("--h100-index", type=int, help="check one measured H100-port shape")
    p.add_argument(
        "--h100-parent",
        action="store_true",
        help="check the prior Ascend candidate at the selected shape",
    )
    p.add_argument("--round3", help="variant recorded under round3/results")
    p.add_argument("--index", type=int, help="round3 point index")
    p.add_argument("--round4", help="round4 variant with unchanged runtime ABI")
    args = p.parse_args()
    variant = args.round4 or args.round3
    if args.round4 and args.round3:
        p.error("specify a single round")
    if args.index is not None and not variant:
        p.error("--index requires --round3")
    if args.h100_parent and args.h100_index is None:
        p.error("--h100-parent requires --h100-index")
    for op in args.ops:
        seed_index = 1 if op == "sum" else 0
        if variant and args.index is not None:
            seed_index = args.index
        i = seed_index if args.h100_index is None else args.h100_index
        if args.h100_index is not None and op not in (
            "layer_norm",
            "layer_norm_backward_dx",
            "norm_quant",
        ):
            p.error("--h100-index requires a measured normalization candidate")
        base = "baseline_v3" if op == "logsumexp" else "baseline_v2"
        if variant:
            rows = json.loads((HERE / "shape_results.json").read_text())
            row = next(r for r in rows if r["op"] == op and r["index"] == i)
            base = Path(row["baseline_record"]).parts[1]
        source = HERE / "results" / base / op / f"{seed_index:02}.json"
        names = dict.fromkeys(
            s["name"] for s in json.loads(source.read_text())["stages"]
        )
        for name in names:
            for mode in ("memcheck", "racecheck"):
                root = HERE / "results/sanitizer_v2"
                candidate = CANDIDATES[op]
                if args.h100_index is not None:
                    target_dir = "parent_sanitizer" if args.h100_parent else "sanitizer"
                    root = HERE / "h100_port" / target_dir / op / f"{i:02}"
                    candidate = "h100_port_parent" if args.h100_parent else "h100_port"
                if variant:
                    root = (
                        HERE
                        / ("round4" if args.round4 else "round3")
                        / "sanitizer"
                        / variant
                        / op
                        / f"{i:02}"
                    )
                    candidate = ("r4-" if args.round4 else "r3-") + variant
                root.mkdir(parents=True, exist_ok=True)
                stem = f"{op}-{name}-{mode}"
                dst = root / (stem + ".json")
                if dst.exists():
                    continue
                with tempfile.TemporaryDirectory() as work:
                    report = root / (stem + ".report")
                    env = dict(
                        os.environ,
                        TRITON_ENABLE_SANITIZER=str(mode == "racecheck").lower(),
                        TRITON_CACHE_DIR=str(Path(work) / "cache"),
                    )
                    cmd = [
                        "mssanitizer",
                        "-t",
                        mode,
                        "--kernel-name=" + name,
                        "--log-file=" + str(report),
                        sys.executable,
                        str(HERE / "replay_case.py"),
                        op,
                        str(i),
                        candidate,
                    ]
                    env["TTIR_REPLAY_BASE"] = base
                    if op.startswith("layer_norm") or args.h100_index is not None:
                        env["TTIR_REPLAY_ROWS"] = "4"
                    proc = subprocess.run(
                        cmd,
                        cwd=work,
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
                    (root / (stem + ".log")).write_text(proc.stdout)
                    log = report.read_text() if report.exists() else ""
                    finish = f"Sanitizer finished on kernel {name}."
                    active = log.count(
                        f"Start {mode} sanitizer on kernel {name}"
                    ) >= list(
                        s["name"] for s in json.loads(source.read_text())["stages"]
                    ).count(
                        name
                    )
                    clean = (
                        active
                        and finish in log
                        and "No active sanitizer" not in log
                        and all(
                            f"Sanitizer finished on kernel {name}. No error detected."
                            in line
                            for line in log.splitlines()
                            if finish in line
                        )
                        and "warning:" not in log.lower()
                        and "error:" not in log.lower()
                    )
                    data = dict(
                        command=cmd,
                        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                        exit_code=proc.returncode,
                        target_checked=active,
                        clean=clean,
                        numerical_output='"accuracy":' in proc.stdout,
                        passed=proc.returncode == 0
                        and clean
                        and '"accuracy":' in proc.stdout,
                    )
                    dst.write_text(json.dumps(data, indent=2) + "\n")
                    print(stem, data["passed"], flush=True)
