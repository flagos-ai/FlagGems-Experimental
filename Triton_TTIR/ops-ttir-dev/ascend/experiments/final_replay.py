"""Execute the final published 910C variants with the original launch contracts."""

import argparse
import csv
import importlib
import json
import math
import os
import platform
import statistics
import tempfile
from pathlib import Path

from build_operator_catalog import samples, sequences
from freeze import HERE, digest

# These are the edit implementations which generated the published candidates.
EDITORS = {
    "attention_dkdv": "round3_selection.edits",
    "int4_gemm": "round3_selection.edits",
    "layer_norm": "ln_specialize.edits",
    "layer_norm_backward_dx": "round4_dx.edits",
    "logsumexp": "round3_reductions.edits",
    "mean": "round3_reductions.edits",
    "mm": "mm_tiles_v1.edits",
    "moe_routing": "round3_selection.edits",
    "norm_quant": "round3_linear.edits",
    "partial_topk": "topk_r5_local.ties",
    "sum": "round4_reductions.kernels",
    "var_mean": "round4_reductions.kernels",
    "vector_add": "round4_vector.edits",
}


def read(path):
    return json.loads(path.read_text())


def checked_text(stage):
    path = HERE / stage["file"]
    data = path.read_bytes()
    if digest(data) != (stage.get("ttir") or stage["sha256"]):
        raise ValueError(f"TTIR hash mismatch for {path}")
    return data.decode()


def regenerate(row, summary, archive, out):
    op, i, shape = row["op"], row["index"], row["shape"]
    seq = sequences(op, archive)
    sources = seq.get("parent") or seq["original"]
    parent = [checked_text(s) for s in sources]
    if "original" in seq:
        for s in seq["original"]:
            checked_text(s)
    editor = importlib.import_module(EDITORS[op])
    variant = summary["variant"]
    if op == "mm":
        regenerated = [editor.candidate(parent[0], archive["config"], variant)]
    elif op == "sum":
        regenerated = (
            [editor.sum_fused(parent[0], shape[0])] if shape[0] <= 16384 else parent
        )
    else:
        regenerated = [
            editor.rewrite(op, i, shape, j, ir, variant) for j, ir in enumerate(parent)
        ]
    rows = []
    for stage, (text, saved) in enumerate(
        zip(regenerated, seq["candidate"], strict=True)
    ):
        expected = checked_text(saved)
        if text != expected:
            raise ValueError(
                f"{op}[{i}] stage {stage}: regenerated IR differs from {saved['file']}"
            )
        sha = digest(text)
        path = out / "ir" / op / (sha + ".ttir")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode())
        rows.append(
            dict(
                operator=op,
                case_index=i,
                shape=json.dumps(shape),
                stage=stage,
                variant=variant,
                sha256=sha,
                archive=saved["file"],
                generated=path.relative_to(out).as_posix(),
            )
        )
    return rows


def measure(row, summary, mode):
    """Call the same experiment functions that generated the report's raw samples."""
    op, i = row["op"], row["index"]
    editor = importlib.import_module(EDITORS[op])
    variant = summary["variant"]
    if op == "mm":
        from mm_tiles_v1.measure import run

        return run(i, variant, mode)
    if op == "sum":
        from round4_reductions.sum import run

        result = run(i, row["shape"][0], mode)
    elif op == "partial_topk":
        from topk_r5.measure import measure as measure_topk
        from topk_r5.measure import prepare

        return measure_topk(prepare(i, editor, variant), mode)
    else:
        from round3_run import run

        result = run(
            row,
            mode,
            variant,
            editor.rewrite,
            None,
            round4=summary["round"] == 4,
            candidate_grid=getattr(editor, "candidate_grid", None),
        )
    return dict(
        index=i,
        shape=row["shape"],
        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        **result,
    )


def collect(row, record, archive):
    op, i = row["op"], row["index"]
    if record["index"] != i or record["shape"] != row["shape"]:
        raise ValueError(f"Incorrect measured shape for {op}[{i}]")
    # Include the candidate machine code and per-stage options, grid and ABI.
    for key in (
        "artifacts",
        "executions",
        "stages",
        "config",
        "grid",
        "abi",
        "options",
        "seed",
        "launches_per_graph",
        "rounds",
        "rep_ms",
    ):
        if record.get(key) != archive.get(key):
            raise ValueError(
                f"{op}[{i}]: live {key} differs from the reported configuration"
            )
    raw = record["raw"]
    if len(raw) != len(archive["raw"]) or [r["order"] for r in raw] != [
        r["order"] for r in archive["raw"]
    ]:
        raise ValueError(f"Unexpected timing protocol for {op}[{i}]")
    for sample in raw:
        if set(sample["us"]) != set(sample["order"]) or not all(
            math.isfinite(t) and t > 0 for t in sample["us"].values()
        ):
            raise ValueError(f"Invalid device times for {op}[{i}]")
    if set(record["accuracy"]) != set(archive["accuracy"]) or not all(
        check["guards"] is True for check in record["accuracy"].values()
    ):
        raise ValueError(f"Missing accuracy results for {op}[{i}]")
    if op == "mm":
        stem, kind = "baseline", "matched"
    elif row["status"] == "paired":
        stem, kind = "original", "original"
    else:
        stem, kind = "parent", "previous"
    return dict(
        operator=op,
        case_index=i,
        shape=json.dumps(row["shape"]),
        baseline_us=statistics.median(r["us"][stem] for r in raw),
        optimized_us=statistics.median(r["us"]["candidate"] for r in raw),
        speedup=statistics.median(r["us"][stem] / r["us"]["candidate"] for r in raw),
        correctness="pass",
        aa_ratio=record["aa"],
        aa_valid=int(0.97 <= record["aa"] <= 1.03),
        run_id=os.environ.get("TTIR_REPRO_RUN_ID", ""),
        baseline_kind=kind,
        in_summary=int(kind != "previous"),
    )


def publish_rows(path, rows):
    """Atomically publish all completed rows, including the last successful case."""
    with tempfile.NamedTemporaryFile(
        mode="w",
        newline="",
        encoding="utf-8",
        dir=path.parent,
        prefix=path.name + ".",
        delete=False,
    ) as file:
        tmp = Path(file.name)
        try:
            writer = csv.DictWriter(file, rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output_dir", type=Path)
    p.add_argument("--mode", choices=("ir", "main", "repeat"), required=True)
    p.add_argument("--operator", choices=EDITORS)
    args = p.parse_args()
    out = args.output_dir
    if not __debug__:
        p.error("The experiment requires Python runtime assertions.")
    if args.mode != "ir" and not args.operator:
        p.error("Specify --operator when measuring a matrix.")
    table = (
        out / "ir.csv"
        if args.mode == "ir"
        else out / "raw" / args.mode / args.operator / "measurements.csv"
    )
    if table.exists():
        p.error(
            f"Choose a fresh output directory; measurement table already exists at {table}"
        )
    if args.mode != "ir":
        import native
        import torch
        import torch_npu
        import triton

        torch.set_num_threads(4)
        native.init()
        if args.mode == "main" and not (out / "environment.json").exists():
            metadata = dict(
                python=platform.python_version(),
                torch=torch.__version__,
                torch_npu=torch_npu.__version__,
                triton=triton.__version__,
                physical_device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                target=native.driver.active.get_current_target().arch,
                run_id=os.environ.get("TTIR_REPRO_RUN_ID", ""),
            )
            (out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    summaries = read(HERE / "audit_results/all_report_v1/summary.json")
    cases = read(HERE / "shape_results.json")
    results = []
    for row in cases:
        op, i = row["op"], row["index"]
        if args.operator and op != args.operator:
            continue
        spec = summaries[op]
        mode = "main" if args.mode == "ir" else args.mode
        archive = read(samples(op, spec, mode) / f"{i:02}.json")
        if archive["index"] != i or archive["shape"] != row["shape"]:
            raise ValueError(f"Archived case mismatch for {op}[{i}]")
        if args.mode == "ir":
            results.extend(regenerate(row, spec, archive, out))
            continue
        result = measure(row, spec, mode)
        file = out / "raw" / mode / op / f"{i:02}.json"
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("x") as stream:
            stream.write(json.dumps(result, indent=2) + "\n")
        results.append(collect(row, result, archive))
        publish_rows(table, results)
        print(f"{mode} {op}[{i}] {results[-1]['speedup']:.6f}x", flush=True)
    if args.mode == "ir":
        publish_rows(table, results)
    print(f"Wrote {len(results)} rows to {table}", flush=True)


if __name__ == "__main__":
    main()
