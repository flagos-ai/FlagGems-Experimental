"""Export a completed, full H100 device run as reviewable publication evidence."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics
import tempfile
import zipfile
from pathlib import Path

from compare import compare
from h100 import BASIC, COMPLEX, shape

OPS = set(BASIC) | set(COMPLEX)
ACCURACY_FILES = (
    "accuracy.json",
    "validation.json",
    "controls.json",
    "kernel-identities.json",
)
SUMMARY_KEYS = """run_id started finished platform mode revision uncommitted_changes device operator_devices jobs
tolerance status comparison worker_errors clock_protocol""".split()
ROOT_FIELDS = set(
    """passed valid aa_passed uncontended seed rounds rep_ms families records checks cases controls aa
summary failed failures valid_names tolerances refusals_passed kernel_checks""".split()
)
SKIP = set(
    """environment metadata artifacts resources provenance gpu_snapshot telemetry processes command env
inputs options fingerprints paths warning_context source git_status error exception traceback""".split()
)
LABEL_FIELDS = set(
    """name variant mode pattern distribution status case group kernel reference candidate stage
order family valid_names dtype version""".split()
)
TOKEN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+>:-]{0,100}\Z")
HEX = re.compile(r"[0-9a-f]{64}\Z")
METRICS = ("baseline_us", "optimized_us", "speedup")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    ).encode()


def rows(data):
    return list(csv.DictReader(io.StringIO(data.decode())))


def project(value, field=""):
    """Preserve numerical or boolean validation evidence and typed labels/hashes."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            # Dynamic keys here are operator names, parameter families, stages and shape IDs.
            if (
                not (TOKEN.fullmatch(k) or re.fullmatch(r"\.text\.[A-Za-z0-9_]+", k))
                or k in SKIP
                or k in {"pid", "ppid", "process_id"}
                or (
                    k.lower().endswith(("path", "command", "username", "hostname"))
                    or k.isupper()
                    and "_" in k
                )
            ):
                continue
            x = project(v, k)
            if x is not None:
                out[k] = x
        return out
    if isinstance(value, list):
        return [project(item, field) for item in value]
    if isinstance(value, str):
        if HEX.fullmatch(value) or field in LABEL_FIELDS and TOKEN.fullmatch(value):
            return value
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def timing_evidence(op, doc, *, partial=False):
    recorded = {}
    selected = []
    seen = set()
    controls = list(doc.get("controls", doc.get("aa", [])))
    source_key = "points" if op == "attention_dkdv" else "records"
    for pos, r in enumerate(doc[source_key]):
        if op == "mm" and r["name"] == "control":
            controls.append(r)
        if op in BASIC and r.get("name", r.get("kernel")) != BASIC[op]:
            continue
        key = shape(r)
        if key in seen:
            raise ValueError(f"{op}: duplicate timing shape {key}")
        seen.add(key)
        timing = r.get("timing", r)
        pairs = timing.get("pairs", timing.get("samples"))
        # These two drivers first validate the entire matrix, then checkpoint
        # a timing block per shape. An interrupted run has some pending records.
        if partial and op in ("norm_quant", "partial_topk") and pairs is None:
            selected.append(
                dict(
                    shape=key,
                    source_pointer=f"/{source_key}/{pos}",
                    status="unmeasured",
                )
            )
            continue
        if pairs is None:
            raise ValueError(f"{op}: missing raw timing pairs for {key}")
        times = []
        for pair in pairs:
            if "baseline_us" in pair:
                b, c = pair["baseline_us"], pair["candidate_us"]
            else:
                arms = pair.get("us", pair.get("times_us"))
                b, c = arms["baseline"], arms["final"]
            times.append([b, c])
        selected.append(
            dict(
                shape=key,
                source_pointer=f"/{source_key}/{pos}",
                pairs_us=times,
                aa=project(timing.get("aa", []), "aa"),
                valid=r.get("valid"),
                seed=doc.get("seed"),
                rounds=doc.get("rounds"),
            )
        )
        if len(times) != doc["rounds"] or not all(
            math.isfinite(v) and v > 0 for pair in times for v in pair
        ):
            raise ValueError(f"{op}: invalid raw timing pairs for {key}")
        recorded[key] = (
            statistics.median(b for b, c in times),
            statistics.median(c for b, c in times),
            statistics.median(b / c for b, c in times),
        )
    public = encode(
        dict(
            records=selected,
            controls=project(controls),
            rounds=doc["rounds"],
            seed=doc.get("seed"),
            rep_ms=doc.get("rep_ms"),
        )
    )
    return public, recorded


def export(run, output):
    if output.exists():
        raise ValueError("Choose a new publication directory")
    if output.is_relative_to(run):
        raise ValueError("The publication directory must be outside the input run")
    index = []

    def read(path):
        if path.resolve() != path or not path.is_relative_to(run):
            raise ValueError(f"Expected a regular in-run path: {path.name}")
        return path.read_bytes()

    state_raw = read(run / "run.json")
    state = json.loads(state_raw)
    if (
        (state.get("platform"), state.get("mode")) != ("h100", "device")
        or state.get("status") not in ("matched", "did_not_match")
        or not state.get("finished")
        or state.get("comparison", {}).get("expected_cases") != 379
    ):
        raise ValueError("Expected a finished full 379-case H100 device run")
    if not re.fullmatch(r"[a-f0-9]{32}", state["run_id"]):
        raise ValueError("Invalid run ID")
    errors = state.get("worker_errors", {})
    # The root driver assigns only exit codes or a fixed provenance error here.
    state["worker_errors"] = {
        op: (code if isinstance(code, int) else "worker result rejected")
        for op, code in errors.items()
        if op in OPS
    }
    summary_blob = read(run / "summary.csv")
    comparison_blob = read(run / "comparison.csv")
    reference = {}
    for filename in ("cases.csv", "summary.csv"):
        path = run / "reference" / filename
        blob = read(path)
        published = Path(__file__).resolve().parents[1] / "reference" / filename
        if blob != published.read_bytes():
            raise ValueError(f"Run reference {filename} differs from published tables")
        reference[filename] = rows(blob)
    measured_rows = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        dest = Path(temp) / "publication"
        dest.mkdir()

        def track(path, original, published=None, member=None, notes=""):
            index.append(
                dict(
                    source=path.relative_to(run).as_posix(),
                    source_sha256=sha(original),
                    published=member,
                    published_sha256=sha(published) if published is not None else None,
                    notes=notes,
                )
            )

        for name, data in (
            ("run.json", state_raw),
            ("comparison.csv", comparison_blob),
            ("summary.csv", summary_blob),
        ):
            public = (
                encode({k: state[k] for k in SUMMARY_KEYS if k in state})
                if name == "run.json"
                else data
            )
            (dest / name).write_bytes(public)
            track(
                run / name,
                data,
                public,
                name,
                "selected run metadata" if name == "run.json" else "original table",
            )
        with zipfile.ZipFile(
            dest / "evidence.zip",
            "w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=9,
        ) as archive:

            def add(path, data, public, notes):
                member = path.relative_to(run).as_posix()
                entry = zipfile.ZipInfo(member)
                archive.writestr(
                    entry, public, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
                )
                track(path, data, public, "evidence.zip!/" + member, notes)

            for op in sorted(OPS):
                folder = run / op
                table = folder / "measurements.csv"
                measurements = []
                if table.exists():
                    blob = read(table)
                    measurements = rows(blob)
                    if any(
                        r["run_id"] != state["run_id"] or r["operator"] != op
                        for r in measurements
                    ):
                        raise ValueError(f"{op}: measurement/run ID mismatch")
                    if any(
                        re.search(r"[/\\@\n\r`$=]", (v or "").replace("A/A", "AA"))
                        for r in measurements
                        for v in r.values()
                    ):
                        raise ValueError(
                            f"{op}: unexpected free text in measurement table"
                        )
                    measured_rows.extend(measurements)
                    add(table, blob, blob, "original measurement table")
                elif op not in errors:
                    raise ValueError(
                        f"{op}: missing table without a corresponding worker failure"
                    )
                raw = folder / "raw"
                recorded = {}
                # MM uses the repair rows for the declared subset, after the primary measurements.
                names = (
                    (
                        ("main.json", "repair_main.json")
                        if op == "mm"
                        else ("main.json",)
                    )
                    if op in BASIC
                    else (
                        {
                            "attention_dkdv": "benchmark.json",
                            "moe_routing": "performance.json",
                        }.get(op, "results.json"),
                    )
                )
                for name in names:
                    path = raw / name
                    if not path.exists():
                        if measurements:
                            raise ValueError(
                                f"{op}: missing fresh timing source {name}"
                            )
                        continue
                    blob = read(path)
                    try:
                        public, timings = timing_evidence(
                            op, json.loads(blob), partial=op in errors
                        )
                    except (ValueError, KeyError, TypeError):
                        if measurements or op not in errors:
                            raise
                        track(
                            path,
                            blob,
                            notes="incomplete timing output from failed worker; fingerprint only",
                        )
                        continue
                    recorded.update(timings)
                    add(
                        path,
                        blob,
                        public,
                        "selected paired microsecond samples [baseline, optimized]; JSON pointers refer to source",
                    )
                for r in measurements:
                    point = tuple(json.loads(r["shape"]))
                    if recorded.get(point) != tuple(
                        float(r[k]) for k in ("baseline_us", "optimized_us", "speedup")
                    ):
                        raise ValueError(
                            f"{op}: fresh raw timings do not reproduce {point}"
                        )
                accuracy_seen = False
                for name in ACCURACY_FILES:
                    path = raw / name
                    if not path.exists():
                        continue
                    blob = read(path)
                    try:
                        doc = json.loads(blob)
                    except ValueError:
                        if measurements or op not in errors:
                            raise
                        track(
                            path,
                            blob,
                            notes="incomplete JSON from failed worker; fingerprint only",
                        )
                        continue
                    if isinstance(doc, dict):
                        doc = {k: v for k, v in doc.items() if k in ROOT_FIELDS}
                    public = encode(project(doc))
                    add(
                        path,
                        blob,
                        public,
                        "numeric checks, flags, public labels and hashes (metadata omitted)",
                    )
                    accuracy_seen |= name in ("accuracy.json", "validation.json")
                if measurements and not accuracy_seen:
                    raise ValueError(f"{op}: no fresh numerical validation source")
                for path in [
                    run / (op + ".log"),
                    folder / "worker.log",
                    *sorted(raw.glob("*.log")),
                ]:
                    if path.is_file():
                        track(path, read(path), notes="log fingerprint only")
            if state.get("clock_protocol") == "supplemental_recorded_sm":
                for op in sorted(OPS):
                    path = run / "clocks" / (op + ".json")
                    raw = read(path)
                    plan = json.loads(raw)
                    # Keep the policy, actual frequencies and provenance. Device utility
                    # stdout and exception text may contain installation-specific paths.
                    for key in list(plan):
                        if key.endswith("_response") or key == "error":
                            del plan[key]
                    add(
                        path,
                        raw,
                        encode(plan),
                        "recorded clock protocol and measured frequency distribution",
                    )
        # Rebuild both paper comparisons from this run's measured rows. This
        # verifies the report values, denominators, pass flags and missing points.
        check_dir = Path(temp) / "check"
        result = compare(
            "h100",
            reference["cases.csv"],
            reference["summary.csv"],
            measured_rows,
            state["tolerance"],
            check_dir,
        )
        for filename, original in (
            ("comparison.csv", comparison_blob),
            ("summary.csv", summary_blob),
        ):
            if (check_dir / filename).read_bytes() != original:
                raise ValueError(f"{filename} differs from the recomputed comparison")
        if state["comparison"] != result:
            raise ValueError("run.json comparison counts differ from measured rows")
        expected_status = (
            "matched" if result["passed"] and not errors else "did_not_match"
        )
        if state["status"] != expected_status:
            raise ValueError(
                "run.json status differs from measured rows and worker exits"
            )
        (dest / "index.json").write_bytes(
            encode(
                dict(
                    run_id=state["run_id"],
                    archive="evidence.zip",
                    archive_sha256=sha((dest / "evidence.zip").read_bytes()),
                    files=index,
                )
            )
        )
        (dest / "README.md").write_text(
            "# H100 verification evidence\n\n"
            "This export covers one completed 379-case device run. See comparison.csv for every shape, "
            "including missing measurements and failed timing controls. summary.csv keeps the paper denominators.\n\n"
            "Unzip evidence.zip to read the operator measurement tables and numerical and timing excerpts. "
            "Each timing pair lists the baseline then the optimized time in microseconds. Compute a median for each "
            "arm and the median of the paired ratios. For MM, repair_main.json overrides repeated shapes in main.json. "
            "The exporter checks all three values against the operator measurement table, then "
            "recomputes both CSV comparisons, counts and the exit status using this run's published references.\n\n"
            "index.json identifies each source file and its SHA-256, and the corresponding public member and SHA-256. "
            "Accuracy and timing JSONs are excerpts. Log contents, commands, absolute paths and environment snapshots "
            "are omitted. The worker exit codes and per-shape failures remain in run.json and comparison.csv. "
            "Some worker JSONs omit the run ID. The exporter checks the run directory, source fingerprints, "
            "measurement run IDs and independent recomputation of the paired medians.\n"
        )
        dest.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    p.add_argument("output_dir", type=Path)
    args = p.parse_args()
    export(args.run_dir.resolve(strict=True), args.output_dir.resolve())
    print(f"Published evidence in {args.output_dir}")
