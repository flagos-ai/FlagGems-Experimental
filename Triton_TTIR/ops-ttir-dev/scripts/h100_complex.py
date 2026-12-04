"""Run the five H100 fused operators with their published ablation programs."""

import csv
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from h100_workspace import environment, prepare

OPERATORS = ("attention_dkdv", "int4_gemm", "moe_routing", "norm_quant", "partial_topk")
ARCHIVE = Path(__file__).resolve().parents[1] / "H100"


def run_programs(operator, view, out, env):
    """Keep the artifact generators, numerical gates, launch order and graph timers."""

    def run(script, *args):
        command = [sys.executable, str(view / operator / script), *map(str, args)]
        print(f"[{operator}] {Path(script).name}", flush=True)
        with (out / "worker.log").open("a") as log:
            log.write(f"$ {command!r}\n")
            log.flush()
            subprocess.run(
                command,
                env=env,
                cwd=view,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    if operator == "int4_gemm":
        run("ablation/generate.py")
        run(
            "ablation/run.py",
            "--run",
            out / "raw",
            "--rounds",
            7,
            "--rep",
            20,
            "--seed",
            42,
        )
        return out / "raw/results.json"
    run("make_ablation.py")
    if operator == "moe_routing":
        run(
            "ablation_benchmark.py",
            "--output",
            out / "raw",
            "--rounds",
            5,
            "--rep",
            10,
            "--seed",
            42,
        )
        return out / "raw/performance.json"
    if operator == "attention_dkdv":
        gpu = env["CUDA_VISIBLE_DEVICES"]
        # The published attention benchmark locks its exclusively reserved card to 1200 MHz.
        subprocess.run(["nvidia-smi", "-i", gpu, "-lgc", "1200,1200"], check=True)
        try:
            env["ATTENTION_R2_LOCK_SM_MHZ"] = "1200"
            run("round2/verify_pipeline.py", "--output", out / "pipeline")
            run(
                "ablation_benchmark.py",
                "--output",
                out / "raw",
                "--rounds",
                7,
                "--seed",
                20,
                "--pipeline",
                out / "pipeline/pipeline.json",
            )
        finally:
            subprocess.run(["nvidia-smi", "-i", gpu, "-rgc"], check=True)
        return out / "raw/benchmark.json"
    run(
        "ablation_benchmark.py",
        "--run",
        out / "raw",
        "--rounds",
        7,
        "--rep",
        20,
        "--seed",
        42,
    )
    return out / "raw/results.json"


def kernel_hashes(operator, raw_path, data):
    """Read hashes recorded by the compiler path for every measured file on both routes."""
    hashes = {}
    if operator == "attention_dkdv":
        groups = json.loads(raw_path.with_name("resources.json").read_text())
        for group, variants in groups.items():
            for name in ("baseline", "final"):
                kernel = variants[name]
                hashes[group, name] = (kernel["ttir_sha256"], kernel["elf_text"])
    elif operator == "moe_routing":
        groups = json.loads(raw_path.with_name("compile.json").read_text())
        for key, stages in groups.items():
            if key.split("/")[1] in ("baseline", "final"):
                hashes[key] = [(k["ir_sha256"], k["text_sha256"]) for k in stages]
    else:
        for record in data["records"]:
            for name in ("baseline", "final"):
                bundle = record["kernels"][name]
                key = tuple(record["shape"]), name
                if operator == "int4_gemm":
                    hashes[key] = (bundle["ttir_sha256"], bundle["elf_text"])
                else:
                    hashes[key] = {
                        stage: (k["ir_sha256"], k["elf_text_sha256"])
                        for stage, k in bundle.items()
                    }
    return hashes


def measurements(operator, raw_path, *, partial=False):
    data = json.loads(raw_path.read_text())
    if data.get("failures") or (
        not partial and not data.get("passed", operator == "moe_routing")
    ):
        raise ValueError(f"Incomplete numerical or timing checks in {raw_path}")
    records = data["points"] if operator == "attention_dkdv" else data["records"]
    by_shape = {tuple(record["shape"]): record for record in records}
    index = json.loads(
        (ARCHIVE / operator / "tmp/manifests/report_details.json").read_text()
    )
    historical_paths = list(index["sources"])
    if len(historical_paths) != 1:
        raise ValueError(f"Ambiguous main measurement for {operator}")
    published = (
        ARCHIVE / operator / "tmp" / Path(historical_paths[0]).relative_to(operator)
    )
    actual = kernel_hashes(operator, raw_path, data)
    historical = json.loads(published.read_text())
    if any(data.get(k) != historical[k] for k in ("rounds", "rep_ms", "seed")):
        raise ValueError(f"Timing protocol differs from the paper for {operator}")
    expected = kernel_hashes(operator, published, historical)
    if (
        not actual
        or any(expected.get(k) != v for k, v in actual.items())
        or (not partial and actual != expected)
    ):
        raise ValueError(
            f"TTIR or executable machine code differs from the published measurement for {operator}"
        )
    shapes = [tuple(row["shape"]) for row in index["rows"]]
    if (
        len(by_shape) != len(records)
        or not by_shape.keys() <= set(shapes)
        or (not partial and set(shapes) != set(by_shape))
    ):
        raise ValueError(f"Different shape matrix in {raw_path}")
    for case_index, shape in enumerate(shapes):
        if shape not in by_shape:
            continue
        record = by_shape[shape]
        timing = record.get("timing", record)
        if partial and "samples" not in timing:
            continue
        pairs = [s.get("us", s.get("times_us")) for s in timing["samples"]]
        if len(pairs) != data["rounds"]:
            raise ValueError(f"Missing paired timing rounds for {shape}")
        aa = timing["aa_median"] if "aa_median" in timing else timing["aa"]
        yield dict(
            operator=operator,
            case_index=case_index,
            shape=json.dumps(shape),
            baseline_us=statistics.median(p["baseline"] for p in pairs),
            optimized_us=statistics.median(p["final"] for p in pairs),
            speedup=statistics.median(p["baseline"] / p["final"] for p in pairs),
            correctness="pass",
            aa_valid=int(0.97 <= aa <= 1.03),
            aa_ratio=aa,
        )


def run_complex(operator, out, run_id):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Choose a fresh output directory: {out}")
    with tempfile.TemporaryDirectory(prefix="ttir-h100-") as tmp:
        view = Path(tmp) / "workspace"
        prepare(view, [operator])
        env = environment(view)
        env["TRITON_CACHE_DIR"] = str(view / ".triton")
        try:
            raw = run_programs(operator, view, out, env)
        except subprocess.CalledProcessError:
            # These drivers persist each complete timing block after their numerical gates.
            # Keep fully measured rows on failure; the parent still receives a nonzero exit.
            name = {
                "attention_dkdv": "benchmark.json",
                "moe_routing": "performance.json",
            }.get(operator, "results.json")
            raw = out / "raw" / name
            if raw.is_file():
                finished = [
                    dict(run_id=run_id, **r)
                    for r in measurements(operator, raw, partial=True)
                ]
                if finished:
                    with (out / "measurements.csv").open("x", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(finished[0]))
                        writer.writeheader()
                        writer.writerows(finished)
            raise
        return [dict(run_id=run_id, **row) for row in measurements(operator, raw)]
