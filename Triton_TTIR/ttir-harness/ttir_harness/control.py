import json
from pathlib import Path
import subprocess
import tempfile
from time import monotonic

from .common import digest, implementation_sha256, read, save, write
from .report import knowledge_review, render
from .session import (
    assess,
    check_digest,
    frozen,
    implementation_status,
    locked,
    selected_attempt,
    selection_binaries,
    stall,
    submit,
    worker,
)
from .storage import RULES_DIR, library_path


def context(run):
    task, state = frozen(run)
    current = run / state["current"]
    card = dict(
        run=str(run),
        task=task,
        phase=state["phase"],
        selected_ttir=str(current),
        parent_sha256=state["current_hash"],
        original_source=str(run / "original_triton.py"),
        original_timing=read(run / "init.json")["timing"]["median_us"],
        rounds=state["attempts"],
        events=state["events"],
        final=state["final"],
    )
    if state["phase"] == "knowledge":
        library = library_path(task)
        cards = list(RULES_DIR.glob("*.md"))
        cards.extend(library.rglob("*.md"))
        cards.extend((run / "rounds").glob("*/knowledge.md"))
        index = library / "sources.json"
        if index.exists():
            cards.extend(library / p for p in read(index))
        card["knowledge"] = [str(p) for p in sorted(set(cards)) if p.is_file()]
    return card


def finalize(run, stop_reason):
    task, state = frozen(run)
    if not state["final"]:
        final_dir = run / "final"
        final_dir.mkdir(exist_ok=True)
        # A retry keeps diagnostics from interrupted confirmations and cannot reuse a stale error.
        confirmation = Path(tempfile.mkdtemp(prefix="check-", dir=final_dir))
        # Reserve a seed above all screen, confirm and port seeds in this session, including
        # the port sequence used by older releases. Test fallback ancestors on the same input.
        attempts = len(state["attempts"])
        seed = max(103 + attempts * 11, 173 + attempts) + 1
        fallbacks = []
        artifacts = {}
        while True:
            current = run / state["current"]
            selected = selected_attempt(state)
            index = selected["index"] if selected else 0
            out = confirmation / f"round-{index}.json"
            if digest(current) != state["current_hash"]:
                raise ValueError("selected lineage digest changed")
            parent_binary, candidate_binary = selection_binaries(run, selected)
            if selected:
                parent = run / selected["parent"]
                check_digest(parent, selected["parent_hash"])
            else:
                parent = current
            try:
                block = worker(run, "final", out, seed, parent=parent, candidate=current)
                metric = assess(
                    block,
                    task["policy"]["min_gain"],
                    task["policy"].get("pairs"),
                    comparison="parent_and_baseline" if selected else "baseline_control",
                )
                programs = block["programs"]
                if parent_binary is not None and programs["parent"]["binary"] != parent_binary:
                    if not selected or parent == run / "baseline.ttir":
                        raise ValueError("final baseline control did not reproduce its binary")
                    metric.update(passed=False, reason="final parent binary changed")
                if candidate_binary is not None and programs["candidate"]["binary"] != candidate_binary:
                    if selected is None:
                        raise ValueError("baseline control did not reproduce its binary")
                    metric.update(passed=False, reason="final candidate binary changed")
                if selected and programs["candidate"]["binary"] == programs["parent"]["binary"]:
                    metric.update(passed=False, reason="final candidate reproduced its parent binary")
                reason = metric
                record = out
            except RuntimeError:
                record = out.with_suffix(".error.json")
                if selected is None or not record.exists():
                    raise
                reason = read(record)
                if reason["arm"] != "candidate" and not (
                    reason["arm"] == "parent" and parent != run / "baseline.ttir"
                ):
                    raise
            artifacts[str(record.relative_to(run))] = digest(record)
            if record == out and (selected is None or metric["passed"]):
                break
            fallbacks.append(dict(round=index, decision=reason, record=str(record.relative_to(run))))
            state.update(current=selected["parent"], current_hash=selected["parent_hash"])
        fingerprint = implementation_sha256()
        fingerprints = [fingerprint, read(run / "init.json").get("implementation_sha256")]
        fingerprints.extend(read(run / name).get("implementation_sha256") for name in artifacts)
        status = implementation_status(task.get("implementation_sha256"), fingerprints)
        statuses = {status, *(a.get("implementation_status", "unrecorded") for a in state["attempts"])}
        state["final"] = dict(
            selected_round=index,
            record=str(out.relative_to(run)),
            fallbacks=fallbacks,
            stop_reason=stop_reason,
            decision=metric,
            seed=seed,
            artifacts=artifacts,
            implementation_sha256=fingerprint,
            implementation_status=next(
                s for s in ("changed", "unrecorded", "consistent") if s in statuses
            ),
        )
        save(run / "state.json", state)
        frozen(run)
    render(run, task, state)
    knowledge_review(run, state)
    return state["final"]


def replay(run, seed):
    """Rebuild only the frozen file paths and test the selected program on fresh data."""
    task, state = frozen(run)
    (run / "replays").mkdir(exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix=f"seed-{seed}-", dir=run / "replays"))
    # Persist the selection before the worker can reveal accuracy or timing for this seed.
    final = state["final"]
    save(
        dest / "request.json",
        dict(
            seed=seed,
            selected_sha256=state["current_hash"],
            final_record_sha256=digest(run / final["record"]) if final else None,
        ),
    )
    selected = selected_attempt(state)
    parent = run / selected["parent"] if selected else run / "baseline.ttir"
    if selected:
        check_digest(parent, selected["parent_hash"])
    result = worker(
        run, "replay", dest / "result.json", seed, parent=parent, candidate=run / "optimized.ttir"
    )
    programs = result["programs"]
    parent_binary, candidate_binary = selection_binaries(run, selected)
    if (
        candidate_binary is not None
        and programs["candidate"]["binary"] != candidate_binary
        or parent_binary is not None
        and programs["parent"]["binary"] != parent_binary
    ):
        raise ValueError("replay did not reproduce the selected lineage binaries")
    decision = assess(
        result,
        task["policy"]["min_gain"],
        task["policy"].get("pairs"),
        comparison="parent_and_baseline" if selected else "baseline_control",
    )
    frozen(run)  # integrity check: verify nothing changed during the replay worker
    summary = dict(
        path=str(dest / "result.json"),
        result_sha256=digest(dest / "result.json"),
        sha256=state["current_hash"],
        median_us=result["timing"]["median_us"],
        speedup=decision["cumulative"] if selected else 1.0,
        observed_ratio=decision["cumulative"],
        decision=decision,
        implementation_status=implementation_status(
            task.get("implementation_sha256"),
            [implementation_sha256(), result.get("implementation_sha256")],
        ),
    )
    save(dest / "summary.json", summary)
    return summary


def drive(run, command, limit):
    """Invoke a real external proposer, one decision per turn. Do not hold the device lock during thinking."""
    if limit < 1:
        raise ValueError("max-rounds must be positive")
    for _ in range(2 * limit + 1):
        with locked(run):
            payload = context(run)
            if payload["final"] or len(payload["rounds"]) >= limit:
                return finalize(run, "round budget reached")
            planner = run / "planner"
            planner.mkdir(exist_ok=True)
            turn = Path(tempfile.mkdtemp(prefix="turn-", dir=planner))
            save(turn / "context.json", payload)
        started = monotonic()
        try:
            proc = subprocess.run(
                command,
                input=json.dumps(payload, ensure_ascii=False),
                text=True,
                stdout=subprocess.PIPE,
            )
        except OSError as error:
            save(turn / "error.json", dict(reason=str(error), elapsed_s=monotonic() - started))
            raise RuntimeError(f"proposer command failed to start: {' '.join(command)}: {error}")
        write(turn / "stdout.txt", proc.stdout)
        save(turn / "invocation.json", dict(
            executable=Path(command[0]).name, argv_sha256=digest(json.dumps(command)),
            max_rounds=limit, elapsed_s=monotonic() - started, returncode=proc.returncode,
        ))
        if proc.returncode:
            raise RuntimeError(
                f"proposer exited {proc.returncode}: {' '.join(command)}\n{proc.stdout[-2000:]}"
            )
        try:
            answer = json.loads(proc.stdout)
        except json.JSONDecodeError as error:
            raise RuntimeError(
                f"proposer printed invalid JSON: {error}\n{proc.stdout[-2000:]}"
            )
        with locked(run):
            _, state = frozen(run)
            if state["final"]:
                return finalize(run, answer.get("reason", "session finalized"))
            if (
                state["current_hash"] != payload["parent_sha256"]
                or state["phase"] != payload["phase"]
                or len(state["attempts"]) != len(payload["rounds"])
            ):
                raise ValueError(
                    "session advanced while the proposer was running; request fresh context"
                )
            if answer["action"] in ("finish", "stalled"):
                if (state["phase"] == "independent"
                        and payload["task"].get("knowledge_mode", "adaptive") == "adaptive"):
                    stall(run, answer["reason"])
                else:
                    return finalize(run, answer["reason"])
            elif answer["action"] == "submit":
                submit(run, Path(answer["ttir"]), Path(answer["method"]),
                       submission="external_proposer", planner_record=str(turn.relative_to(run)))
            else:
                raise ValueError("agent must return submit, stalled or finish")
    raise ValueError("agent exceeded its decision budget")
