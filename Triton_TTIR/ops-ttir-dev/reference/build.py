"""Verify both published performance tables against archived paired timing samples."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
H100 = ROOT / "H100"
sys.path.insert(0, str(H100))
from complex_suite.report_basic_details import SPECS, load  # noqa: E402
from complex_suite.report_layout import evidence_path  # noqa: E402
from complex_suite.report_operator_details import CONFIG, load_runs  # noqa: E402

REPORTS = {
    "h100": Path("H100/all_report_h100.md"),
    "ascend": Path("ascend/all_report_910c.md"),
}
# Titles in the Ascend overview use different names from the operator directories.
ASCEND_LABEL = {
    "layer_norm": "LayerNorm前向",
    "mean": "Mean",
    "var_mean": "VarMean",
    "mm": "MM（K 分块 256）",
    "sum": "Sum",
    "logsumexp": "LogSumExp",
    "vector_add": "VectorAdd",
    "layer_norm_backward_dx": "LayerNorm dX",
    "int4_gemm": "INT4 GEMM",
    "moe_routing": "MoE Routing",
    "norm_quant": "Residual RMSNorm + INT8",
    "attention_dkdv": "Attention dK/dV",
    "partial_topk": "Partial Top-K",
}
# Relative to <operator>/tmp; two fusion drivers store validation in the timing file.
H100_ACCURACY = {
    "layer_norm": "results/ablation/accuracy_combined.json",
    "mean": "results/runs/round2/final/accuracy.json",
    "var_mean": "results/runs/promotion_ac_v1/accuracy.json",
    "mm": "host_allshape_v1/results/check_v4.json",
    "sum": "ablation/results/accuracy.json",
    "logsumexp": "results/runs/r4_final/accuracy.json",
    "vector_add": "results/runs/promote_cs_20261119/accuracy_main.json",
    "layer_norm_backward_dx": "results/round4/accuracy_selected.json",
    "int4_gemm": "ablation/results/v2_main/accuracy.json",
    "moe_routing": "ablation_v1/results/main/measurement/accuracy.json",
    "attention_dkdv": "results/ablation_v2/main/measurement/accuracy.json",
}
CASE_FIELDS = (
    "platform",
    "operator",
    "case_index",
    "shape",
    "baseline_us",
    "optimized_us",
    "speedup",
    "baseline_kind",
    "in_summary",
    "report_marker",
    "timer_valid",
    "report",
    "report_line",
    "timing_record",
    "accuracy_record",
)
SUMMARY_FIELDS = (
    "platform",
    "operator",
    "speedup",
    "arithmetic_speedup",
    "included_cases",
    "total_cases",
    "report",
    "report_line",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metrics(samples, base, final):
    times = [(sample[base], sample[final]) for sample in samples]
    require(
        times and all(math.isfinite(v) and v > 0 for pair in times for v in pair),
        "Missing or nonpositive paired samples",
    )
    return (
        statistics.median(b for b, _ in times),
        statistics.median(c for _, c in times),
        statistics.median(b / c for b, c in times),
    )


def check_machine_code_index():
    # Every archived ELF is addressed by the full SHA originally logged by the driver.
    sys.path.insert(0, str(ROOT / "scripts"))
    from h100_cubin import cubin_text

    sections = read_json(H100 / "executable-sections.json")
    with zipfile.ZipFile(ROOT / "reference/h100-basic-cubins.zip") as archive:
        names = sorted(archive.namelist())
        require(
            names == sorted(h + ".cubin" for h in sections),
            "Unexpected H100 binary inventory",
        )
        for name in names:
            binary = archive.read(name)
            digest = hashlib.sha256(binary).hexdigest()
            require(
                name == digest + ".cubin" and cubin_text(binary) == sections[digest],
                f"H100 executable evidence differs: {name}",
            )


def h100_rows():
    """Use the same audited file selection (including MM repair rows) as the report."""
    out = {}
    evidence = read_json(H100 / "complex_suite/final_ablation_summary.json")
    expected = {e["operator"]: e for e in evidence["operators"]}
    for original_name, spec in {**SPECS, **CONFIG}.items():
        op = original_name.replace("/", "_")
        kind = "matched" if op == "mm" else "original"
        if original_name in SPECS:
            raw = evidence_path(spec["path"])
            rows, _ = load(spec)  # Recomputes medians from archived pairs.
            points = {
                tuple(row["shape"]): (
                    (row["baseline_us"], row["optimized_us"], row["speedup"]),
                    "" if row["valid"] else "‡",
                )
                for row in rows
            }
        else:
            raw = evidence_path(spec["paths"][0])
            main, _ = load_runs(op, spec, expected[op])
            points = {
                shape: (metrics(samples, "baseline", "final"), "")
                for shape, samples in main.items()
            }
        raw_by_shape = dict.fromkeys(points, raw)
        if op == "mm":
            repair = raw.with_name("repair_main.json")
            for row in read_json(repair)["records"]:
                if row["name"] == spec["candidate"]:
                    raw_by_shape[tuple(row["shape"])] = repair
        accuracy = H100 / op / "tmp" / H100_ACCURACY[op] if op in H100_ACCURACY else raw
        require(accuracy.is_file(), f"Missing H100 accuracy evidence for {op}")
        for source in set(raw_by_shape.values()):
            data = read_json(source)
            digest = data.get("validation_sha256") or data.get("accuracy_sha256")
            if digest:
                require(
                    hashlib.sha256(accuracy.read_bytes()).hexdigest() == digest,
                    f"Accuracy record hash mismatch for {source}",
                )
        out[op] = {
            shape: (values, kind, marker, marker != "‡", raw_by_shape[shape], accuracy)
            for shape, (values, marker) in points.items()
        }
    return out


def ascend_rows(op, shapes):
    index = ROOT / "ascend" / op / "ttir/README.md"
    links = re.findall(
        r"^\| (\d+) \| .*?\[主测\]\(([^)]+)\)", index.read_text(encoding="utf-8"), re.M
    )
    out = {}
    for i, (index_text, link) in enumerate(links):
        path = (index.parent / link).resolve()
        record = read_json(path)
        require(
            i == int(index_text) == record["index"], f"Case index mismatch at {path}"
        )
        shape = tuple(record["shape"])
        require(
            shape not in out and shape == shapes[i] and record.get("op", op) == op,
            f"Unexpected shape or operator at {path}",
        )
        if op == "mm":
            base, kind = "baseline", "matched"
        elif "original" in record["accuracy"]:
            base, kind = "original", "original"
        else:
            base, kind = "parent", "previous"
        require(
            record["accuracy"][base]["guards"]
            and record["accuracy"]["candidate"]["guards"],
            f"Failed numeric guard check at {path}",
        )
        samples = [row["us"] for row in record["raw"]]
        values = metrics(samples, base, "candidate")
        out[shape] = (
            values,
            kind,
            "†" if kind == "previous" else "",
            0.97 <= record["aa"] <= 1.03,
            path,
            path,
        )
    return out


def find_table(lines, heading):
    starts = [i for i, line in enumerate(lines) if line.startswith(heading)]
    require(len(starts) == 1, f"Expected one table with header {heading!r}")
    rows = []
    for idx in range(starts[0] + 2, len(lines)):
        line = lines[idx]
        if not line.startswith("|"):
            break
        rows.append((idx, [v.strip() for v in line.strip("|").split("|")]))
    return rows


def build():
    frozen = read_json(ROOT / "ascend/experiments/matrix.json")["operators"]
    require(set(frozen) == set(ASCEND_LABEL), "Unexpected operators in shared matrix")
    h100 = h100_rows()
    cases, summaries = [], []
    for platform, report in REPORTS.items():
        lines = (ROOT / report).read_text(encoding="utf-8").splitlines()
        overview = find_table(lines, "| 算子 | 算术平均加速比 ")
        require(len(overview) == len(frozen), f"Overview coverage changed in {report}")
        total = 0
        for op, label in ASCEND_LABEL.items():
            folder = report.parent / op
            local = (
                (ROOT / folder / "report.md").read_text(encoding="utf-8").splitlines()
            )
            title = local[0]
            start = lines.index(title)
            end = next(
                (i for i in range(start + 1, len(lines)) if lines[i].startswith("# ")),
                len(lines),
            )
            heading = next(
                line
                for line in local
                if line.startswith("| Shape ") and "基线时间" in line
            )
            table = find_table(lines[start:end], heading)
            local_table = find_table(local, heading)
            require(
                [v for _, v in table] == [v for _, v in local_table],
                f"{folder}/report.md disagrees with {report}",
            )
            shapes = [tuple(s) for s in frozen[op]["shapes"]]
            points = h100[op] if platform == "h100" else ascend_rows(op, shapes)
            require(
                len(shapes) == len(table) == len(points)
                and set(shapes) == points.keys(),
                f"Shape coverage mismatch for {platform}/{op}",
            )
            speeds = []
            for i, ((line_index, printed), shape) in enumerate(zip(table, shapes)):
                values, kind, mark, timer_valid, timing, accuracy = points[shape]
                b, c, speed = values
                ratio = f"{speed:.6f}"
                shown = [
                    str(shape) + ("†" if kind == "previous" else ""),
                    f"{b:.4f}",
                    f"{c:.4f}",
                    ratio + "×" + ("‡" if mark == "‡" else ""),
                ]
                lineno = start + line_index + 1
                require(
                    shown == printed,
                    f"{report}:{lineno} expected {shown}, read {printed}",
                )
                if kind != "previous":
                    speeds.append(speed)
                cases.append(
                    dict(
                        platform=platform,
                        operator=op,
                        case_index=i,
                        shape=json.dumps(shape, separators=(",", ":")),
                        baseline_us=shown[1],
                        optimized_us=shown[2],
                        speedup=ratio,
                        baseline_kind=kind,
                        in_summary=int(kind != "previous"),
                        report_marker=mark,
                        timer_valid=int(timer_valid),
                        report=report,
                        report_line=lineno,
                        timing_record=timing.relative_to(ROOT),
                        accuracy_record=accuracy.relative_to(ROOT),
                    )
                )
            arithmetic = f"{statistics.mean(speeds):.6f}"
            geometric = f"{statistics.geometric_mean(speeds):.6f}"
            if platform == "h100":
                match = [
                    (line, cells)
                    for line, cells in overview
                    if cells[0].endswith(f"]({op}/report.md)")
                ]
            else:
                match = [(line, cells) for line, cells in overview if cells[0] == label]
            require(len(match) == 1, f"Missing overview row for {platform}/{op}")
            line, cells = match[0]
            require(
                cells[1:3] == [arithmetic + "×", geometric + "×"],
                f"Mean mismatch at {report}:{line + 1}",
            )
            if platform == "ascend":
                require(
                    cells[-1] == f"{len(speeds)}/{len(shapes)}",
                    f"Denominator mismatch at {report}:{line+1}",
                )
            summaries.append(
                dict(
                    platform=platform,
                    operator=op,
                    speedup=geometric,
                    arithmetic_speedup=arithmetic,
                    included_cases=len(speeds),
                    total_cases=len(shapes),
                    report=report,
                    report_line=line + 1,
                )
            )
            total += len(shapes)
        require(total == 379, f"Expected 379 {platform} cases, found {total}")
    return cases, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--check",
        action="store_true",
        help="compare against committed CSV files (default)",
    )
    group.add_argument(
        "--write",
        action="store_true",
        help="regenerate CSV files after verifying the reports",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="also export the rebuilt paper tables to a fresh directory",
    )
    args = parser.parse_args()
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    check_machine_code_index()
    cases, summaries = build()
    for name, fields, rows in (
        ("cases", CASE_FIELDS, cases),
        ("summary", SUMMARY_FIELDS, summaries),
    ):
        path = Path(__file__).resolve().with_name(name + ".csv")
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        content = buf.getvalue().encode("utf-8")
        if args.write:
            path.write_bytes(content)
        elif path.read_bytes() != content:
            raise SystemExit(
                f"Reference differs from archived samples or reports: {path}"
            )
        if args.output_dir:
            (args.output_dir / path.name).write_bytes(content)
    print(
        f"Verified {len(cases)} historical rows and {len(summaries)} operator summaries against both reports."
    )


if __name__ == "__main__":
    main()
