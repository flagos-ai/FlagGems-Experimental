"""Compare fresh per-shape measurements to the published performance tables."""

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

METRICS = ("baseline_us", "optimized_us", "speedup")
CASE_FIELDS = (
    "platform",
    "operator",
    "case_index",
    "shape",
    "measured_shape",
    "baseline_kind",
    "in_summary",
    "report_marker",
    "report_timer_valid",
    "correctness",
    "timing_valid",
    "aa_ratio",
    "run_id",
    *(
        f"{prefix}_{metric}"
        for metric in METRICS
        for prefix in ("report", "measured", "relative_error")
    ),
    "passed",
    "reason",
)
SUMMARY_FIELDS = (
    "platform",
    "operator",
    "included_cases",
    "total_cases",
    "measured_included_cases",
    "passed_cases",
    *(
        f"{prefix}_{metric}"
        for metric in ("arithmetic_speedup", "geometric_speedup")
        for prefix in ("report", "measured", "relative_error")
    ),
    "passed",
    "reason",
)


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def positive(value):
    try:
        n = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return n if n > 0 and math.isfinite(n) else None


def shape_key(value):
    # JSON preserves the distinction between the causal flag true and the dimension 1.
    shape = json.loads(value) if isinstance(value, str) else value
    if not isinstance(shape, list) or not shape:
        raise ValueError("expected a nonempty JSON array")
    return json.dumps(shape, allow_nan=False, separators=(",", ":"))


def index_key(row):
    op = row.get("operator", "")
    index = str(row.get("case_index", ""))
    if not op or not index.isascii() or not index.isdecimal():
        raise ValueError("missing or invalid operator/case_index")
    return op, int(index)


def compare_value(result, field, reference, actual, tolerance, issues):
    result[f"report_{field}"] = reference
    result[f"measured_{field}"] = actual
    ref, observed = positive(reference), positive(actual)
    if ref is None:
        raise ValueError(f"Invalid reference {field} {reference!r}")
    if observed is None:
        issues.append(f"missing or invalid {field}")
        return
    delta = abs(observed - ref) / ref
    result[f"relative_error_{field}"] = delta
    if delta > tolerance and not math.isclose(delta, tolerance, rel_tol=1e-12):
        issues.append(f"{field} outside tolerance")


def check_case(platform, ref, matches, tolerance, mixed):
    issues = []
    result = {key: ref.get(key, "") for key in CASE_FIELDS if key in ref}
    result.update(platform=platform, report_timer_valid=ref.get("timer_valid", ""))
    for metric in METRICS:
        result[f"report_{metric}"] = ref[metric]
    speed = None
    if len(matches) != 1:
        issues.append(
            f"duplicate measurements ({len(matches)})"
            if matches
            else "missing measurement"
        )
    else:
        live = matches[0]
        live_shape = live.get("shape", "")
        result["measured_shape"] = live_shape
        try:
            same = shape_key(ref["shape"]) == shape_key(live_shape)
        except (ValueError, TypeError):
            same = False
        if not same:
            issues.append("shape mismatch")
        for key in ("in_summary", "baseline_kind"):
            if key in live and str(live[key]) != str(ref[key]):
                issues.append(f"{key} mismatch")
        if mixed:
            issues.append("measurements from different run IDs")
        if live.get("platform", platform) != platform:
            issues.append("platform mismatch")
        run_id = live.get("run_id")
        identified = isinstance(run_id, str) and bool(run_id.strip())
        if not identified:
            issues.append("missing run ID")
        result["run_id"] = run_id or ""
        result["correctness"] = live.get("correctness", "")
        if result["correctness"] != "pass":
            issues.append("numerical verification did not pass")
        flags = [
            str(live[k]).lower() for k in ("timing_valid", "aa_valid") if k in live
        ]
        result["timing_valid"] = int(
            bool(flags) and all(f in ("1", "true") for f in flags)
        )
        result["aa_ratio"] = live.get("aa_ratio", "")
        if not result["timing_valid"]:
            issues.append(
                "invalid timing control" if flags else "missing timing validity"
            )
        if result["aa_ratio"] not in ("", None):
            aa = positive(result["aa_ratio"])
            if aa is None:
                result["timing_valid"] = 0
                issues.append("invalid A/A ratio")
            else:
                low, high = (
                    (0.98, 1.02)
                    if (platform, ref["operator"]) == ("h100", "mm")
                    else (0.97, 1.03)
                )
                if not low <= aa <= high:
                    result["timing_valid"] = 0
                    issues.append("A/A ratio outside timing control band")
        for metric in METRICS:
            compare_value(
                result, metric, ref[metric], live.get(metric), tolerance, issues
            )
        if (
            identified
            and same
            and live.get("platform", platform) == platform
            and not mixed
        ):
            speed = positive(live.get("speedup"))
    result.update(passed=int(not issues), reason=", ".join(issues))
    return result, speed


def compare(platform, case_rows, summary_rows, measured_rows, tolerance, output_dir):
    """Write per-point and per-operator results. Tolerance is a relative fraction.

    Pass the reference cases and summaries for the requested operators. Validate all
    submitted measurements, including rows outside that set.
    """
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be a finite nonnegative fraction")
    refs = [r for r in case_rows if r["platform"] == platform]
    summaries = [r for r in summary_rows if r["platform"] == platform]
    keys = {index_key(r) for r in refs}
    ops = {op for op, _ in keys}
    if not refs or len(keys) != len(refs):
        raise ValueError("Input reference must have unique cases and nonzero coverage")
    if set(s["operator"] for s in summaries) != ops or len(ops) != len(summaries):
        raise ValueError("Reference summaries and expected operators differ")

    measured = defaultdict(list)
    extras = []
    mixed = len({r["run_id"] for r in measured_rows if r.get("run_id")}) > 1
    for live in measured_rows:
        try:
            key = index_key(live)
        except ValueError:
            key = None
        if key not in keys:
            extras.append(
                dict(
                    platform=platform,
                    operator=live.get("operator", ""),
                    case_index=live.get("case_index", ""),
                    measured_shape=live.get("shape", ""),
                    run_id=live.get("run_id", ""),
                    passed=0,
                    reason="unexpected measurement",
                )
            )
        else:
            measured[key].append(live)
    points = []
    by_op = defaultdict(list)
    for ref in refs:
        point, speed = check_case(
            platform, ref, measured[index_key(ref)], tolerance, mixed
        )
        by_op[ref["operator"]].append((point, speed))
        points.append(point)

    aggregates = []
    for ref in summaries:
        op = ref["operator"]
        records = by_op[op]
        included = [value for row, value in records if str(row["in_summary"]) == "1"]
        n = int(ref["included_cases"])
        if n != len(included) or not n or int(ref["total_cases"]) != len(records):
            raise ValueError(f"Invalid report denominator for {op}")
        speeds = [v for v in included if v is not None]
        passed = sum(row["passed"] for row, _ in records)
        result = dict(
            platform=platform,
            operator=op,
            included_cases=n,
            total_cases=len(records),
            measured_included_cases=len(speeds),
            passed_cases=passed,
        )
        issues = []
        if passed < len(records):
            issues.append("one or more expected cases failed")
        if any(e["operator"] == op for e in extras):
            issues.append("unexpected measurements")
        # Keep the paper denominator, including historically flagged rows. A full
        # average can be reported diagnostically even when a timing control fails.
        complete = len(speeds) == n
        for field, source, average in (
            ("arithmetic_speedup", "arithmetic_speedup", statistics.mean),
            ("geometric_speedup", "speedup", statistics.geometric_mean),
        ):
            compare_value(
                result,
                field,
                ref[source],
                average(speeds) if complete else None,
                tolerance,
                issues,
            )
        result.update(passed=int(not issues), reason=", ".join(issues))
        aggregates.append(result)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "comparison.csv", CASE_FIELDS, points + extras)
    write_csv(out / "summary.csv", SUMMARY_FIELDS, aggregates)
    passed_cases = sum(p["passed"] for p in points)
    passed_ops = sum(a["passed"] for a in aggregates)

    def within(row, metric):
        delta = row.get("relative_error_" + metric)
        return delta is not None and delta <= tolerance + 1e-12

    return dict(
        speedups_in_tolerance=sum(within(row, "speedup") for row in points),
        operator_means_in_tolerance=sum(
            within(row, "arithmetic_speedup") and within(row, "geometric_speedup")
            for row in aggregates
        ),
        passed=passed_ops == len(aggregates) and not extras,
        expected_cases=len(refs),
        measured_cases=len(measured_rows),
        passed_cases=passed_cases,
        failed_cases=len(refs) - passed_cases,
        unexpected_cases=len(extras),
        missing_cases=sum(not rows for rows in measured.values()),
        duplicate_cases=sum(len(rows) > 1 for rows in measured.values()),
        passed_operators=passed_ops,
        failed_operators=len(aggregates) - passed_ops,
    )
