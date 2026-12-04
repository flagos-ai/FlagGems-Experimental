"""Summarize a declared matrix of finished runs without executing their kernels."""

import json
import math
from collections import Counter
from pathlib import Path
from statistics import geometric_mean

from .common import digest, read
from .session import assess, frozen, selected_attempt, selection_binaries


def _cases(manifest, spec):
    cases = spec.get("cases") if isinstance(spec, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ValueError("manifest must declare a nonempty cases list")
    seen_runs, seen_cases = set(), {}
    for index, case in enumerate(cases, 1):
        if not isinstance(case, dict) or set(case) - {
            "kernel",
            "shape",
            "device",
            "run",
            "task_sha256",
            "contract_sha256",
        }:
            raise ValueError(f"invalid fields for manifest case {index}")
        if any(
            not isinstance(case.get(k), str) or not case[k].strip()
            for k in ("kernel", "run")
        ):
            raise ValueError(f"declare a kernel and run for case {index}")
        if case.get("device") not in ("cuda", "npu"):
            raise ValueError(f"declare a supported device for case {index}")
        shape = case.get("shape")
        if (
            not isinstance(shape, list)
            or not shape
            or any(type(n) is not int for n in shape)
        ):
            raise ValueError(f"declare an integer shape list for case {index}")
        identity = case["kernel"], tuple(shape), case["device"]
        run = (manifest.parent / case["run"]).resolve()
        for key in ("task_sha256", "contract_sha256"):
            if key in case and (
                not isinstance(case[key], str)
                or len(case[key]) != 64
                or any(c not in "0123456789abcdef" for c in case[key])
            ):
                raise ValueError(f"invalid {key} for manifest case {index}")
        pin = case.get("contract_sha256")
        previous = seen_cases.setdefault(identity, set())
        if run in seen_runs or (
            previous and (not pin or None in previous or pin in previous)
        ):
            raise ValueError(
                f"duplicate run or case {index}; repeated kernel/shape/device needs distinct contract_sha256 pins"
            )
        seen_runs.add(run)
        previous.add(pin)
        yield case, run


def _search_conditions(run, task, state):
    channels = {a.get("submission", "unrecorded") for a in state["attempts"]}
    invocations = set()
    for path in (run / "planner").glob("*/invocation.json"):
        invocation = read(path)
        invocations.add((invocation["argv_sha256"], invocation["max_rounds"]))
        channels.add("external_proposer")
    if not channels:
        # A direct finish may retain baseline without any submissions.
        channels.add("manual" if "knowledge_mode" in task else "unrecorded")
    models = {
        read(path)["requested_model"] or "(CLI default)"
        for path in (run / "proposals").glob("*/model.json")
    }
    return dict(
        channels=sorted(channels),
        requested_models=sorted(models),
        proposers=[
            dict(argv_sha256=command, max_rounds=budget)
            for command, budget in sorted(invocations)
        ],
    )


def _score_final(run, task, state, init):
    final = state["final"]
    implementation_status = final.get("implementation_status", "unrecorded")
    if implementation_status == "changed":
        raise ValueError("harness implementation changed during this run")
    block = read(run / final["record"])
    selected = final["selected_round"]
    baseline = task["baseline_hash"]
    policy = task["policy"]
    # Finals from early releases used baseline as both the control and parent arm.
    decision_rule = final["decision"].get("comparison", "parent")
    checked = assess(block, policy["min_gain"], policy["pairs"], decision_rule)
    attempt = selected_attempt(state)
    if selected != (attempt["index"] if attempt else 0):
        raise ValueError("final round does not match the selected lineage")
    if attempt:
        if not checked["passed"] or not final["decision"]["passed"]:
            raise ValueError("final selection fails its recorded policy")
        parent = (
            attempt["parent_hash"]
            if decision_rule == "parent_and_baseline"
            else baseline
        )
        if block["programs"]["candidate"]["binary"] == init["baseline"]["binary"]:
            raise ValueError("claimed speedup compares the same machine code")
        expected_inputs = dict(
            baseline=baseline,
            parent=attempt["parent_hash"],
            candidate=attempt["child_hash"],
        )
        for label in ("screen", "confirm"):
            trial = read(run / attempt["path"] / (label + ".json"))
            if (
                trial["ttir_inputs"] != expected_inputs
                or not assess(trial, policy["min_gain"], policy["pairs"])["passed"]
            ):
                raise ValueError(f"{label} does not support the promoted TTIR")
            if (
                trial["programs"]["candidate"]["binary"]
                != block["programs"]["candidate"]["binary"]
            ):
                raise ValueError(
                    f"{label} candidate binary differs from the final binary"
                )
            if (
                decision_rule == "parent_and_baseline"
                and trial["programs"]["parent"]["binary"]
                != block["programs"]["parent"]["binary"]
            ):
                raise ValueError(f"{label} parent binary differs from the final binary")
    else:
        if state["current"] != "baseline.ttir" or state["current_hash"] != baseline:
            raise ValueError("round zero must retain the frozen baseline")
        parent = baseline
        if any(
            block["programs"][arm]["binary"] != init["baseline"]["binary"]
            for arm in ("parent", "candidate")
        ):
            raise ValueError(
                "round-zero controls did not reproduce the initialized binary"
            )
    if block["ttir_inputs"] != dict(
        baseline=baseline, parent=parent, candidate=state["current_hash"]
    ):
        raise ValueError("final TTIR identities differ from selection")
    if block["programs"]["baseline"]["binary"] != init["baseline"]["binary"]:
        raise ValueError("final baseline differs from the initialized binary")
    if not math.isfinite(checked["cumulative"]) or checked["cumulative"] <= 0:
        raise ValueError("invalid final timing ratio")
    declared_outputs = set(init["signature"]["contract"]["outputs"])
    if not declared_outputs or any(
        set(block["outputs"][arm]) != declared_outputs
        for arm in ("baseline", "parent", "candidate")
    ):
        raise ValueError("incomplete final output checks")
    environment = init["environment"]
    cohort = dict(
        device=task["device"],
        device_name=environment["device_name"],
        target=environment["target"],
        triton=environment["triton"],
        compiler_distribution=environment["compiler_distribution"],
        libtriton=environment["libtriton"],
        torch=environment["torch"],
        policy=policy,
        knowledge_mode=task.get("knowledge_mode", "adaptive"),
        search=_search_conditions(run, task, state),
        implementation_status=implementation_status,
        implementation_sha256=final.get("implementation_sha256"),
        timing_protocol=block["timing"].get("protocol", "per_arm_v1"),
        timing_mode=(
            "graph"
            if init["signature"]["contract"]["repeat_safe"]
            else "reset_per_launch"
        ),
        final_policy=(
            "holdout_parent_and_baseline"
            if "comparison" in final["decision"]
            else "legacy_holdout_baseline"
        ),
    )
    if "torch_npu" in environment:
        cohort["torch_npu"] = environment["torch_npu"]
    return dict(
        status="selected" if selected else "baseline",
        selected_round=selected,
        speedup=checked["cumulative"] if selected else 1.0,
        observed_ratio=checked["cumulative"],
        attempts=len(state["attempts"]),
        fallback_rounds=[f["round"] for f in final["fallbacks"]],
        selected_sha256=state["current_hash"],
        record=final["record"],
        record_sha256=digest(run / final["record"]),
        cohort=cohort,
    )


def _check_unused_seed(run, init, final, seed):
    if not all(type(value) is int for value in (init["seed"], final["seed"])):
        raise ValueError("initialization or final seed is unknown")
    if seed in (init["seed"], final["seed"]):
        raise ValueError("replay seed was already used for initialization or selection")
    # Consider failed and interrupted search attempts, including finalization retries.
    patterns = (
        "rounds/*/screen*.json",
        "rounds/*/confirm*.json",
        "rounds/*/port*.json",
        "final/**/round-*.json",
        "verifies/*/result*.json",
        "init-retry-*/init*.json",
    )
    for pattern in patterns:
        for path in run.glob(pattern):
            block = read(path)
            if type(block.get("seed")) is not int:
                raise ValueError(
                    f"cannot verify seed of prior measurement {path.relative_to(run)}"
                )
            if block["seed"] == seed:
                raise ValueError(f"replay seed already used in {path.relative_to(run)}")


def _replay_score(run, task, state, init, seed, score):
    final = state["final"]
    _check_unused_seed(run, init, final, seed)
    dirs = list((run / "replays").glob(f"seed-{seed}-*"))
    if not dirs:
        return dict(
            status="replay_missing", reason="declared post-selection replay is absent"
        )
    if len(dirs) != 1:
        raise ValueError("multiple replay attempts used the declared seed")
    dest = dirs[0]
    request = read(dest / "request.json")
    expected_request = dict(
        seed=seed,
        selected_sha256=state["current_hash"],
        final_record_sha256=score["record_sha256"],
    )
    if any(request[key] != value for key, value in expected_request.items()):
        raise ValueError(
            "replay request does not bind this seed and finalized selection"
        )
    if (dest / "result.error.json").is_file():
        return dict(
            status="replay_failed",
            record=str((dest / "result.error.json").relative_to(run)),
            reason=read(dest / "result.error.json").get("reason", "worker failed"),
        )
    if not (dest / "summary.json").is_file():
        return dict(
            status="replay_unfinished",
            reason="post-selection replay has no completed receipt",
        )
    result = dest / "result.json"
    block = read(result)
    summary = read(dest / "summary.json")
    result_hash = digest(result)
    if (
        summary["result_sha256"] != result_hash
        or summary["sha256"] != state["current_hash"]
        or block["seed"] != seed
        or block["timing"]["seed"] != seed
    ):
        raise ValueError(
            "replay result digest, seed or selected TTIR differs from its receipt"
        )
    fingerprint = final.get("implementation_sha256")
    if (
        not fingerprint
        or final.get("implementation_status") != "consistent"
        or summary.get("implementation_status") != "consistent"
        or block.get("implementation_sha256") != fingerprint
    ):
        raise ValueError(
            "replay needs the same identified implementation used for selection"
        )
    if (
        block["timing"].get("protocol", "per_arm_v1")
        != score["cohort"]["timing_protocol"]
    ):
        raise ValueError("replay timing protocol differs from selection")
    baseline = task["baseline_hash"]
    selected = selected_attempt(state)
    parent_binary, child_binary = selection_binaries(run, selected)
    inputs = dict(
        baseline=baseline,
        parent=selected["parent_hash"] if selected else baseline,
        candidate=state["current_hash"],
    )
    binaries = dict(
        baseline=init["baseline"]["binary"],
        parent=parent_binary,
        candidate=child_binary,
    )
    outputs = set(init["signature"]["contract"]["outputs"])
    if block["ttir_inputs"] != inputs or any(
        block["programs"][k]["binary"] != binaries[k]
        or set(block["outputs"][k]) != outputs
        for k in inputs
    ):
        raise ValueError("replay TTIR, binaries or output checks differ from selection")
    decision = assess(
        block,
        task["policy"]["min_gain"],
        task["policy"]["pairs"],
        "parent_and_baseline" if selected else "baseline_control",
    )
    if decision["aa_noise"] > 0.05:
        raise ValueError("post-selection replay exceeds the 5% A/A noise limit")
    observed = decision["cumulative"]
    if not math.isfinite(observed) or observed <= 0:
        raise ValueError("invalid post-selection replay ratio")
    return dict(
        score,
        speedup=observed if selected else 1.0,
        observed_ratio=observed,
        passed_gain_policy=decision["passed"],
        aa_noise=decision["aa_noise"],
        final_record=score["record"],
        final_record_sha256=score["record_sha256"],
        record=str(result.relative_to(run)),
        record_sha256=result_hash,
    )


def _result(case, run, replay_seed):
    if not run.exists():
        return dict(status="missing", reason="run directory is absent")
    if not (run / "task.json").exists():
        return dict(status="invalid", reason="missing task.json")
    task = read(run / "task.json")
    if any(task[k] != case[k] for k in ("kernel", "shape", "device")):
        raise ValueError("manifest kernel/shape/device differ from task.json")
    if "task_sha256" in case and digest(run / "task.json") != case["task_sha256"]:
        raise ValueError("pinned task SHA-256 differs from task.json")
    if not (run / "state.json").exists():
        if (run / "init.error.json").is_file():
            return dict(
                status="init_failed",
                record="init.error.json",
                reason=read(run / "init.error.json")["reason"],
            )
        return dict(status="unfinished", reason="initialization has no completed state")
    task, state = frozen(run, repair=False)
    init = read(run / "init.json")
    contract_hash = digest(
        json.dumps(
            init["signature"], sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    )
    if "contract_sha256" in case and contract_hash != case["contract_sha256"]:
        raise ValueError("pinned contract SHA-256 differs from the frozen signature")
    if not state["final"]:
        return dict(
            contract_sha256=contract_hash,
            status="unfinished",
            attempts=len(state["attempts"]),
            reason="run has not been finalized",
        )
    score = _score_final(run, task, state, init)
    if replay_seed is not None:
        score = _replay_score(run, task, state, init, replay_seed, score)
    return dict(contract_sha256=contract_hash, **score)


def summarize(manifest: Path) -> dict:
    """Give equal weight to each declared case; publish a mean only for a full comparable matrix."""
    manifest = Path(manifest)
    raw = manifest.read_bytes()
    spec = json.loads(raw)
    if not isinstance(spec, dict) or set(spec) - {"cases", "replay_seed"}:
        raise ValueError("manifest supports cases and optional replay_seed")
    replay_seed = spec.get("replay_seed")
    if "replay_seed" in spec and type(replay_seed) is not int:
        raise ValueError("replay_seed must be an integer")
    rows, cohorts = [], []
    for case, run in _cases(manifest, spec):
        try:
            result = _result(case, run, replay_seed)
        except (
            ValueError,
            OSError,
            KeyError,
            TypeError,
            AttributeError,
            OverflowError,
        ) as exc:
            result = dict(status="invalid", reason=str(exc))
        if "cohort" in result:
            cohort = result.pop("cohort")
            if cohort not in cohorts:
                cohorts.append(cohort)
            result["cohort"] = cohorts.index(cohort) + 1
        rows.append({**case, **result})
    counts = dict(Counter(row["status"] for row in rows))
    scored = [row["speedup"] for row in rows if "speedup" in row]
    if len(scored) != len(rows):
        aggregation = "incomplete_cases"
    elif len(cohorts) != 1:
        aggregation = "incomparable_cohorts"
    elif len(rows) > 1 and (
        cohorts[0]["implementation_status"] != "consistent"
        or not cohorts[0]["implementation_sha256"]
    ):
        aggregation = "unrecorded_implementation"
    else:
        aggregation = "complete"
    complete = aggregation == "complete"
    return dict(
        manifest_sha256=digest(raw),
        metric_source=(
            "post_selection_replay" if replay_seed is not None else "final_selection"
        ),
        replay_seed=replay_seed,
        declared_cases=len(rows),
        scored_cases=len(scored),
        counts=counts,
        complete=complete,
        aggregation_status=aggregation,
        cohorts=[dict(id=i, **c) for i, c in enumerate(cohorts, 1)],
        cases=rows,
        geometric_mean_speedup=geometric_mean(scored) if complete else None,
    )
