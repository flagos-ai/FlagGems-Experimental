"""Filesystem-backed experiment sessions, with isolated compiler and timing workers."""

from contextlib import contextmanager
import difflib
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from statistics import median
import tempfile
from time import monotonic

from .common import digest, implementation_sha256, read, save, write
from .storage import library_path, output_path

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def locked(run):
    run = output_path(run)
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def worker(run, mode, out, seed, **paths):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = [
        sys.executable,
        "-m",
        "ttir_harness.worker",
        str(run.resolve()),
        mode,
        str(out.resolve()),
        str(seed),
        json.dumps({k: str(Path(v).resolve()) for k, v in paths.items()}),
    ]
    log = out.with_suffix(".log")
    started = monotonic()
    with log.open("w") as f:
        result = subprocess.run(cmd, cwd=out.parent, stdout=f, stderr=subprocess.STDOUT, env=env)
    elapsed = monotonic() - started
    if result.returncode:
        error = out.with_suffix(".error.json")
        details = read(error) if error.exists() else dict(arm="unclassified")
        details.update(returncode=result.returncode, worker_elapsed_s=elapsed)
        save(error, details)
        raise RuntimeError(f"{mode} exited {result.returncode}; see {log}\n" + log.read_text()[-2400:])
    data = read(out)
    data["worker_elapsed_s"] = elapsed
    save(out, data)
    return data


def initialize(
    run,
    source,
    kernel,
    case,
    shape,
    device,
    policy,
    knowledge_dir=None,
    case_assumptions=None,
    *,
    knowledge_mode="adaptive",
):
    if knowledge_mode not in ("adaptive", "always", "off"):
        raise ValueError("unknown knowledge mode")
    if (
        policy["pairs"] < 3
        or policy["sample_ms"] <= 0
        or policy["min_gain"] <= 0
        or not all(math.isfinite(policy[k]) for k in ("sample_ms", "min_gain"))
    ):
        raise ValueError("use >=3 pairs, positive sample duration and gain floor")
    run = output_path(run)
    library = output_path(knowledge_dir) if knowledge_dir is not None else library_path({})
    run.mkdir(parents=True, exist_ok=True)
    with locked(run):
        task = dict(
            source=str(source.absolute()),
            kernel=kernel,
            shape=shape,
            device=device,
            knowledge_dir=str(library),
            knowledge_mode=knowledge_mode,
            case_file=str(
                (run / "case_snapshot.py") if case_assumptions is not None else case.absolute()
            ),
            case_assumptions=case_assumptions,
            policy=policy,
            source_hash=digest(source),
            case_hash=digest(case),
            implementation_sha256=implementation_sha256(),
        )
        if (run / "state.json").exists():
            raise ValueError("session already initialized; use drive, context or replay")
        if (run / "task.json").exists():
            previous = read(run / "task.json")
            previous.pop("baseline_hash", None)
            previous.setdefault("knowledge_mode", "adaptive")
            # A repaired installation can retry an incomplete initialization.
            previous["implementation_sha256"] = task["implementation_sha256"]
            if previous != task:
                raise ValueError("incomplete session belongs to a different task")
            history = Path(tempfile.mkdtemp(prefix="init-retry-", dir=run))
            write(history / "task.json", (run / "task.json").read_bytes())
            for name in (
                "init.log",
                "init.json",
                "init.error.json",
                "baseline.ttir",
                "source_baseline.json",
            ):
                path = run / name
                if path.exists():
                    path.replace(history / name)
        elif any(p.name != ".lock" for p in run.iterdir()):
            raise ValueError("choose an empty run directory")
        save(run / "task.json", task)
        write(run / "original_triton.py", source.read_bytes())
        write(run / "case_snapshot.py", case.read_bytes())
        try:
            worker(run, "init", run / "init.json", 41)
        except (RuntimeError, OSError) as exc:
            error = run / "init.error.json"
            details = read(error) if error.exists() else {}
            details.setdefault("exception", type(exc).__name__)
            details.setdefault("reason", str(exc))
            save(error, details)
            raise
        task["baseline_hash"] = digest(run / "baseline.ttir")
        save(run / "task.json", task)
        save(
            run / "state.json",
            dict(
                current="baseline.ttir",
                current_hash=task["baseline_hash"],
                task_hash=digest(run / "task.json"),
                init_hash=digest(run / "init.json"),
                source_baseline_hash=digest(run / "source_baseline.json"),
                attempts=[],
                phase="knowledge" if knowledge_mode == "always" else "independent",
                misses=0,
                events=[],
                final=None,
            ),
        )
        write(run / "optimized.ttir", (run / "baseline.ttir").read_bytes())


def check_digest(path, expected):
    if expected is not None and (not path.is_file() or digest(path) != expected):
        raise ValueError(f"frozen artifact digest changed: {path}")


def implementation_status(expected, observed):
    observed = list(observed)
    if expected and any(stamp is not None and stamp != expected for stamp in observed):
        return "changed"
    if not expected or any(stamp is None for stamp in observed):
        return "unrecorded"
    return "consistent"


def frozen(run, *, repair=True):
    task, state = read(run / "task.json"), read(run / "state.json")
    for key, name in (
        ("task_hash", "task.json"),
        ("init_hash", "init.json"),
        ("source_baseline_hash", "source_baseline.json"),
    ):
        check_digest(run / name, state.get(key))
    check_digest(run / "original_triton.py", task.get("source_hash"))
    check_digest(run / "case_snapshot.py", task.get("case_hash"))
    check_digest(run / "baseline.ttir", task["baseline_hash"])
    check_digest(run / state["current"], state["current_hash"])
    for attempt in state["attempts"]:
        directory = run / attempt["path"]
        check_digest(directory / "candidate.ttir", attempt["child_hash"])
        for citation in attempt.get("knowledge", []):
            if "snapshot" in citation:
                check_digest(run / citation["snapshot"], citation["sha256"])
        for name, expected in attempt.get("artifacts", {}).items():
            check_digest(directory / name, expected)
    if state["final"]:
        for name, expected in state["final"].get("artifacts", {}).items():
            check_digest(run / name, expected)
    # Restore the published view after an interruption between the state and file commits.
    parent = run / state["current"]
    if not (run / "optimized.ttir").exists() or digest(run / "optimized.ttir") != state["current_hash"]:
        if not repair:
            raise ValueError("published optimized.ttir digest differs from the selection")
        write(run / "optimized.ttir", parent.read_bytes())
    return task, state


def ratio(block, left, right):
    return median(row["us"][left] / row["us"][right] for row in block["timing"]["rows"])


def assess(block, floor, pairs=None, comparison="parent"):
    rows = block["timing"]["rows"]
    if len(rows) < 3 or (pairs is not None and len(rows) != pairs):
        raise ValueError("incomplete paired timing block")
    arms = ("baseline", "control", "parent", "candidate")
    if any(
        not isinstance(row["us"].get(arm), (float, int))
        or not math.isfinite(row["us"][arm])
        or row["us"][arm] <= 0
        for row in rows
        for arm in arms
    ):
        raise ValueError("paired timings must be positive finite measurements for every arm")
    ratios = [r["us"]["parent"] / r["us"]["candidate"] for r in rows]
    cumulative = [r["us"]["baseline"] / r["us"]["candidate"] for r in rows]
    control = [r["us"]["baseline"] / r["us"]["control"] for r in rows]
    noise = median(abs(v - 1) for v in control)
    gain = median(ratios)
    wins = sum(v > 1 for v in ratios) / len(rows)
    total = median(cumulative)
    total_wins = sum(v > 1 for v in cumulative) / len(rows)
    required = 1 + max(floor, 2 * noise)
    passed = noise <= 0.05 and gain >= required and wins >= 0.75 and total > 1
    if comparison == "parent_and_baseline":
        passed = passed and total >= required and total_wins >= 0.75
    elif comparison == "baseline_control":
        passed = None
    elif comparison != "parent":
        raise ValueError(f"unknown timing comparison: {comparison}")
    return dict(
        passed=passed,
        marginal=gain,
        cumulative=total,
        aa_noise=noise,
        win_fraction=wins,
        cumulative_win_fraction=total_wins,
        required_ratio=required,
        pairs=len(rows),
        comparison=comparison,
    )


def selected_attempt(state):
    if state["current"] == "baseline.ttir":
        return None
    for attempt in reversed(state["attempts"]):
        if str(Path(attempt["path"]) / "candidate.ttir") == state["current"]:
            if attempt["status"] != "accepted" or attempt["child_hash"] != state["current_hash"]:
                raise ValueError("selected TTIR does not match the accepted lineage")
            return attempt
    raise ValueError("selected TTIR is absent from the accepted lineage")


def selection_binaries(run, selected):
    if selected is None:
        baseline = read(run / "init.json").get("baseline", {}).get("binary")
        return baseline, baseline
    programs = read(run / selected["path"] / "screen.json")["programs"]
    return programs["parent"]["binary"], programs["candidate"]["binary"]


def edit_stats(path):
    import re

    s = path.read_text()
    return {
        op: len(re.findall(r"(?<![\w.])" + re.escape(op) + r"\b", s))
        for op in ("scf.for", "tt.load", "tt.store", "arith.divf", "math.sqrt", "math.rsqrt")
    } | {"lane_widths": sorted(set(int(n) for n in re.findall(r"tensor<(\d+)x", s)))}


def diff(old, new, before, after):
    return "".join(
        difflib.unified_diff(old.splitlines(True), new.splitlines(True), fromfile=before, tofile=after)
    )


def stall(run, reason):
    task, state = frozen(run)
    if task.get("knowledge_mode") == "off":
        raise ValueError("knowledge is disabled for this run")
    if not reason.strip() or state["final"]:
        raise ValueError("an active run and a concrete stall reason are required")
    state["phase"] = "knowledge"
    state["events"].append(dict(after=len(state["attempts"]), event="stalled", reason=reason))
    save(run / "state.json", state)


def submit(run, ir, method_file, *, submission="manual", planner_record=None):
    task, state = frozen(run)
    if state["final"]:
        raise ValueError("run is finalized")
    m = read(method_file)
    for k in ("name", "hypothesis", "mechanism", "source_explanation", "parent_sha256"):
        if not isinstance(m.get(k), str) or not m[k].strip():
            raise ValueError(f"method requires {k}")
    if m["parent_sha256"] != state["current_hash"]:
        raise ValueError("stale parent; rebase the edit on the selected TTIR")
    if m.get("source_support") not in ("yes", "no"):
        raise ValueError("source_support must be yes or no, with an explanation")
    src = (method_file.parent / m["source_file"]).resolve() if m["source_support"] == "yes" else None
    if src and not src.is_file():
        raise ValueError("a source-expressible change requires the complete Triton port")
    refs = m.get("knowledge_refs", [])
    if (state["phase"] == "knowledge") != bool(refs):
        raise ValueError("cite knowledge only in the knowledge phase; mark a stall first")
    if not isinstance(refs, list) or any(not isinstance(p, str) for p in refs):
        raise ValueError("knowledge_refs must be a list of file paths")
    evidence = [(Path(p).resolve(), Path(p).read_bytes()) for p in refs]
    if "knowledge_sha256" in m and m["knowledge_sha256"] != [digest(data) for _, data in evidence]:
        raise ValueError("cited knowledge changed after planning; request fresh context")
    (run / "rounds").mkdir(exist_ok=True)
    index = len(state["attempts"]) + 1
    dest = Path(tempfile.mkdtemp(prefix=f"{index:02d}-", dir=run / "rounds"))
    citations = []
    for i, (path, data) in enumerate(evidence):
        local = dest / f"ref-{i}.md"
        write(local, data)
        citations.append(
            dict(path=str(path), sha256=digest(data), snapshot=str(local.relative_to(run)))
        )
    parent = run / state["current"]
    child = dest / "candidate.ttir"
    write(child, ir.read_bytes())
    save(dest / "method.json", {**m, "source_file": "source_port.py"} if src else m)
    write(
        dest / "change.diff",
        diff(parent.read_text(), child.read_text(), "parent.ttir", "candidate.ttir"),
    )
    selected = selected_attempt(state)
    if src:
        write(dest / "source_port.py", src.read_bytes())
        previous = run / "original_triton.py"
        if selected and selected.get("source_port", {}).get("status") == "verified":
            previous = parent.parent / "source_port.py"
        write(
            dest / "source.diff",
            diff(
                previous.read_text(),
                (dest / "source_port.py").read_text(),
                str(previous.relative_to(run)),
                "source_port.py",
            ),
        )
    a = dict(
        index=index,
        path=str(dest.relative_to(run)),
        name=m["name"],
        phase=state["phase"],
        submission=submission,
        parent=state["current"],
        parent_hash=digest(parent),
        child_hash=digest(child),
        knowledge=citations,
        ir_before=edit_stats(parent),
        ir_after=edit_stats(child),
        blocks=[],
        implementation_sha256=implementation_sha256(),
    )
    if planner_record is not None:
        a["planner_record"] = planner_record
    _, parent_binary = selection_binaries(run, selected)
    baseline_binary = read(run / "init.json").get("baseline", {}).get("binary")
    child_binary = None
    try:
        if a["child_hash"] == a["parent_hash"]:
            a.update(status="unchanged", reason="identical TTIR bytes")
        else:
            for j, label in enumerate(("screen", "confirm")):
                out = dest / (label + ".json")
                data = worker(
                    run,
                    "trial",
                    out,
                    101 + index * 11 + j,
                    parent=parent,
                    candidate=child,
                )
                programs = data["programs"]
                if parent_binary is not None and programs["parent"]["binary"] != parent_binary:
                    raise ValueError("selected parent binary differs from its earlier measurement")
                binary = programs["candidate"]["binary"]
                if child_binary is not None and binary != child_binary:
                    a.update(
                        status="unstable_binary", reason="same candidate compiled to different binaries"
                    )
                    break
                child_binary = binary
                metric = assess(data, task["policy"]["min_gain"], task["policy"].get("pairs"))
                a["blocks"].append(metric)
                if binary in (programs["parent"]["binary"], baseline_binary):
                    a.update(
                        status="identical_binary",
                        reason="candidate reproduced the parent or baseline machine code",
                    )
                    break
                if not metric["passed"]:
                    a.update(
                        status="no_stable_gain",
                        reason=label + " failed the predeclared stability policy",
                    )
                    break
            else:
                a.update(status="accepted", reason="both independent paired blocks passed")
    except RuntimeError as exc:
        error = out.with_suffix(".error.json")
        if not error.is_file() or read(error).get("arm") != "candidate":
            raise  # Preserve the worker log and leave the proposal budget available for retry.
        a.update(status="failed", reason=str(exc))
    if src and (dest / "screen.json").exists():
        try:
            data = worker(
                run, "port", dest / "port.json", 103 + index * 11, parent=parent, candidate=child
            )
            if data["programs"]["candidate"]["binary"] != child_binary:
                a.update(status="unstable_binary", reason="candidate binary changed during port check")
                raise RuntimeError(a["reason"])
            if parent_binary is not None and data["programs"]["parent"]["binary"] != parent_binary:
                raise RuntimeError("parent binary changed during port check")
            a["source_port"] = dict(
                status="verified",
                binary_identical=(
                    data["programs"]["candidate"]["binary"] == data["programs"]["port"]["binary"]
                ),
                gain_vs_parent=ratio(data, "parent", "port"),
                gain_vs_baseline=ratio(data, "baseline", "port"),
                child_vs_port=ratio(data, "candidate", "port"),
            )
        except RuntimeError as exc:
            a["source_port"] = dict(status="failed", reason=str(exc))
    a["artifacts"] = {
        p.name: digest(p)
        for p in sorted(dest.iterdir())
        if p.is_file() and p.suffix in (".json", ".diff", ".py")
    }
    fingerprints = [a["implementation_sha256"]]
    for name in a["artifacts"]:
        if name.endswith(".json") and name != "method.json":
            fingerprints.append(read(dest / name).get("implementation_sha256"))
    a["implementation_status"] = implementation_status(task.get("implementation_sha256"), fingerprints)
    if a["status"] == "accepted":
        state.update(
            current=str(child.relative_to(run)),
            current_hash=a["child_hash"],
            phase="knowledge" if task.get("knowledge_mode") == "always" else "independent",
            misses=0,
        )
    else:
        state["misses"] += 1
        if (state["misses"] >= 2 and state["phase"] == "independent"
                and task.get("knowledge_mode", "adaptive") == "adaptive"):
            state["phase"] = "knowledge"
            state["events"].append(
                dict(after=index, event="stalled", reason="two consecutive attempts without promotion")
            )
    state["attempts"].append(a)
    save(run / "state.json", state)
    frozen(run)
    from .report import knowledge_review

    knowledge_review(run, state)
    return a
