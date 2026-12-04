"""Replay published H100 TTIR baselines and final candidates with their original drivers."""

import argparse
import csv
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from h100_cubin import index_binaries
from h100_identities import confirm
from h100_workspace import OP_PATHS, ROOT, environment, prepare

BASIC = {
    "vector_add": "optimized",
    "layer_norm": "abl_final",
    "layer_norm_backward_dx": "optimized",
    "mean": "r2_final",
    "logsumexp": "r4_focus",
    "sum": "baseline->single",
    "mm": "host_pid",
    "var_mean": "optimized",
}
COMPLEX = ("attention_dkdv", "int4_gemm", "moe_routing", "norm_quant", "partial_topk")
FIELDS = [
    "run_id",
    "operator",
    "case_index",
    "shape",
    "baseline_us",
    "optimized_us",
    "speedup",
    "correctness",
    "aa_valid",
    "aa_ratio",
]
LN_ABLATIONS = """
abl_recip_only abl_rsqrt_only abl_arithmetic abl_grouped abl_unroll abl_ca
abl_cs abl_final abl_no_ca abl_no_cs abl_no_unroll abl_source_formatted
""".split()


def commands(op, view, raw):
    prefix = OP_PATHS.get(op, op)
    accuracy, pipeline, main = [
        str(raw / (s + ".json")) for s in ("accuracy", "pipeline", "main")
    ]
    gate = ["--validation", accuracy, "--pipeline", pipeline]
    verify = ["verify_pipeline.py"]
    if op == "vector_add":
        steps = [
            (verify + ["--names", "optimized"], pipeline),
            (["validate.py", "baseline", "optimized", "--seed", "142"], accuracy),
            (["benchmark.py", "optimized", "--seed", "142", *gate], main),
        ]
    elif op == "layer_norm":
        steps = [
            (verify, pipeline),
            (["validate.py", "baseline", *LN_ABLATIONS], accuracy),
            (
                [
                    "ablation_benchmark.py",
                    *LN_ABLATIONS,
                    "--full",
                    "--rounds",
                    "5",
                    "--rep",
                    "10",
                    "--stabilize-ms",
                    "100",
                    "--validation",
                    accuracy,
                ],
                main,
            ),
        ]
    elif op == "layer_norm_backward_dx":
        steps = [
            (["export_baseline.py", "--check-selected"], pipeline),
            (["validate.py", "baseline", "optimized"], accuracy),
            (
                [
                    "benchmark.py",
                    "optimized",
                    "--full",
                    "--rounds",
                    "3",
                    "--rep",
                    "10",
                    "--validation",
                    accuracy,
                ],
                main,
            ),
        ]
    elif op in ("mean", "logsumexp"):
        names = ["optimized", "r2_final"] if op == "mean" else ["r3_mix", "r4_focus"]
        bench = (
            ["benchmark_round2.py", "r2_final", "--parent", "optimized"]
            if op == "mean"
            else [
                "benchmark.py",
                *names,
                "--round-protocol",
                "logsumexp/optimization_plan_round4.md",
            ]
        )
        steps = [
            (verify + names, pipeline),
            (["validate.py", *names], accuracy),
            (bench + gate, main),
        ]
    elif op == "sum":
        base_pipeline = view / op / "ablation/results/baseline_pipeline_gpu3.json"
        base_pipeline.unlink(missing_ok=True)
        steps = [
            (verify, str(base_pipeline)),
            (["ablation_run.py", "pipeline"], pipeline),
            (["ablation_run.py", "validate"], accuracy),
            (["ablation_run.py", "bench", *gate], main),
        ]
    elif op == "mm":
        pipeline = view / op / "host_allshape_v1/results/pipeline.json"
        pipeline.unlink(missing_ok=True)
        expt = "host_allshape_v1/experiment.py"
        sizes = json.loads(
            (view / op / "host_allshape_v1/results/repair_plan.json").read_text()
        )["sizes"]
        steps = [
            (verify, str(pipeline)),
            ([expt, "check"], accuracy),
            ([expt, "bench", "--validation", accuracy], main),
            (
                [
                    expt,
                    "bench",
                    "--validation",
                    accuracy,
                    "--sizes",
                    *map(str, sizes),
                    "--no-wall",
                ],
                str(raw / "repair_main.json"),
            ),
        ]
    else:
        steps = [
            (verify + ["--candidate", "optimized"], pipeline),
            (["validate.py", "--names", "baseline", "optimized"], accuracy),
            (
                [
                    "benchmark.py",
                    "--names",
                    "aa",
                    "double",
                    "--suite",
                    "controls",
                    "--rounds",
                    "5",
                    "--accuracy",
                    accuracy,
                    "--pipeline",
                    pipeline,
                ],
                str(raw / "controls.json"),
            ),
            (
                [
                    "benchmark.py",
                    "--names",
                    "optimized",
                    "--accuracy",
                    accuracy,
                    "--pipeline",
                    pipeline,
                ],
                main,
            ),
        ]
    for (program, *args), output in steps:
        yield [
            sys.executable,
            str(Path(prefix) / program),
            *args,
            "--output",
            output,
        ], Path(output)


def shape(record):
    if "shape" in record:
        return tuple(record["shape"])
    if "N" in record:
        return (record.get("M", 4096), record["N"])
    return (record["n"],)


def indexed_records(records):
    indexed = {}
    for record in records:
        key = record.get("name", record.get("kernel")), shape(record)
        if key in indexed:
            raise ValueError(f"Duplicate benchmark record for {key}")
        indexed[key] = record
    return indexed


def pair_times(record, rounds):
    samples = record.get("pairs", record.get("samples", []))
    if [s["round"] for s in samples] != list(range(rounds)) or rounds < 1:
        raise ValueError(f"Missing or duplicated paired rounds for {shape(record)}")
    base, final = [], []
    for sample in samples:
        if "times_us" in sample:
            b, f = sample["times_us"]
        else:
            b, f = sample["baseline_us"], sample["candidate_us"]
        if not all(math.isfinite(t) and t > 0 for t in (b, f)):
            raise ValueError(f"Invalid raw device times for {shape(record)}")
        base.append(b)
        final.append(f)
    return base, final


def control_ratio(record, rounds):
    base, final = pair_times(record, rounds)
    return statistics.median(b / f for b, f in zip(base, final))


def timing_controls(op, data, raw, shapes):
    if op == "var_mean":
        checks = json.loads((raw / "controls.json").read_text())
        probes = indexed_records(checks["records"])
        expected = {(name, shapes[i]) for name in ("aa", "double") for i in (0, 17, 29)}
        if set(probes) != expected or checks["suite"] != "controls":
            raise ValueError("Incomplete VarMean representative control suite")
        ratios = {
            name: statistics.geometric_mean(
                control_ratio(probes[name, shapes[i]], checks["rounds"])
                for i in (0, 17, 29)
            )
            for name in ("aa", "double")
        }
        aa = ratios["aa"]
        # These are session controls. The original report presents their ratios;
        # the reproduction checks a 3% band around the expectations 1 and 0.5.
        valid = (
            checks["valid"] is True
            and 0.97 <= aa <= 1.03
            and 0.485 <= ratios["double"] <= 0.515
        )
        return dict.fromkeys(shapes, (aa, valid))
    controls = indexed_records(data.get("controls", data.get("aa", [])))
    if set(controls) != {(None, key) for key in shapes}:
        raise ValueError(f"{op}: missing or unexpected per-shape A/A controls")
    result = {}
    for (_, key), rec in controls.items():
        aa = control_ratio(rec, data["rounds"])
        result[key] = (aa, rec["passed"] is True and 0.97 <= aa <= 1.03)
    return result


def rows(op, raw, run_id, fresh_code):
    data = json.loads((raw / "main.json").read_text())
    records = indexed_records(data["records"])
    measured_by_shape = {}
    if op == "mm":
        patch = json.loads((raw / "repair_main.json").read_text())
        records.update(indexed_records(patch["records"]))
        measured_by_shape = {shape(r): patch for r in patch["records"]}
    session_valid = data.get("valid", True) and data.get("uncontended", True)
    with (ROOT / "reference/cases.csv").open() as stream:
        reference = [
            r
            for r in csv.DictReader(stream)
            if r["operator"] == op and r["platform"] == "h100"
        ]
    keys = [tuple(json.loads(r["shape"])) for r in reference]
    controls = {} if op == "mm" else timing_controls(op, data, raw, keys)
    identities = []
    actual = {s for (name, s) in records if name == BASIC[op]}
    if set(keys) != actual:
        raise ValueError(
            f"{op}: expected {len(keys)} shapes, missing {set(keys)-actual}, extra {actual-set(keys)}"
        )
    for index, key in enumerate(keys):
        r = records[BASIC[op], key]
        rounds = measured_by_shape.get(key, data)["rounds"]
        base, final = pair_times(r, rounds)
        identities.append(
            confirm(
                op,
                measured_by_shape.get(key, data),
                r,
                reference[index],
                BASIC[op],
                fresh_code,
            )
        )
        if op == "mm":
            control = records["control", key]
            cb, cf = pair_times(control, rounds)
            aa = statistics.median(b / f for b, f in zip(cb, cf))
            valid = (
                r["valid"] is True
                and control["valid"] is True
                and abs(aa - 1) <= 0.02
                and max(base) / min(base) <= 1.10
                and max(cb) / min(cb) <= 1.10
            )
        else:
            aa, valid = controls[key]
        yield dict(
            run_id=run_id,
            operator=op,
            case_index=index,
            shape=json.dumps(key),
            baseline_us=statistics.median(base),
            optimized_us=statistics.median(final),
            speedup=statistics.median(b / f for b, f in zip(base, final)),
            correctness="pass",
            aa_valid=int(valid and session_valid),
            aa_ratio=aa,
        )
    (raw / "kernel-identities.json").write_text(json.dumps(identities, indent=2) + "\n")


def run(op, raw, run_id):
    raw.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="ttir-h100-") as work:
        view = Path(work)
        prepare(view, [op])
        env = environment(view)
        env["TRITON_CACHE_DIR"] = str(view / ".triton")
        for cmd, output in commands(op, view, raw):
            name = output.stem
            print(f"{op}  {name}", flush=True)
            with (raw / f"{name}.log").open("x") as log:
                log.write(json.dumps(cmd, ensure_ascii=False) + "\n")
                log.flush()
                result = subprocess.run(
                    cmd, cwd=view, env=env, stdout=log, stderr=subprocess.STDOUT
                )
            if result.returncode:
                raise RuntimeError(
                    f"{op}: {name} exited {result.returncode}. See {raw / (name + '.log')}"
                )
            if not output.is_relative_to(raw):
                shutil.copy2(output, raw / output.name)
            doc = json.loads(output.read_text())
            if doc.get("passed") is False:
                raise RuntimeError(f"{op}: failed verification in {output.name}")
            if op == "mm" and name == "accuracy":
                for family in doc["families"].values():
                    if not family["validation"]["host_pid"]["passed"]:
                        raise RuntimeError("MM host_pid failed numerical validation")
        return list(rows(op, raw, run_id, index_binaries(view / ".triton")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=[*BASIC, *COMPLEX])
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdecimal():
        parser.error("Set CUDA_VISIBLE_DEVICES to the index of one free NVIDIA H100.")
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error(
            "Device replay requires Python assertions to verify frozen inputs and correctness."
        )
    import triton

    device = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            os.environ["CUDA_VISIBLE_DEVICES"],
            "--query-gpu=name",
            "--format=csv,noheader",
        ],
        text=True,
    )
    if device.strip() != "NVIDIA H100 80GB HBM3" or triton.__version__ != "3.7.0":
        parser.error(
            "NVIDIA H100 80GB HBM3 (SXM) and the official Triton 3.7.0 wheel are required."
        )
    processes = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            os.environ["CUDA_VISIBLE_DEVICES"],
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    if processes:
        parser.error(f"Selected H100 already has compute processes: {processes}")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error(f"Choose a new or empty output directory: {out}")
    run_id = os.environ.setdefault("TTIR_REPRO_RUN_ID", uuid.uuid4().hex)
    all_rows = []
    for op in [args.operator] if args.operator else [*BASIC, *COMPLEX]:
        if op in BASIC:
            all_rows.extend(run(op, out / ("raw" if args.operator else op), run_id))
        else:
            from h100_complex import run_complex

            all_rows.extend(run_complex(op, out if args.operator else out / op, run_id))
    with (out / "measurements.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)


if __name__ == "__main__":
    main()
