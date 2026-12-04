"""Supplemental H100 replay at frequencies observed throughout a published main run."""

import csv
import hashlib
import json
import os
import subprocess
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TELEMETRY = {
    "mean": "telemetry_csv",
    "logsumexp": "telemetry_csv",
    "var_mean": "load_samples",
    "sum": "telemetry",
}


def sample_summary(data_path, data, field, uuid):
    samples = []
    extra = {}
    if field == "telemetry_csv":
        telemetry = data_path.with_suffix(".telemetry.csv")
        blob = telemetry.read_bytes()
        digest = hashlib.sha256(blob).hexdigest()
        if digest != data["telemetry_sha256"]:
            raise ValueError("continuous telemetry hash differs from main measurement")
        extra = dict(telemetry_file=telemetry.name, telemetry_sha256=digest)
        for row in csv.DictReader(blob.decode().splitlines(), skipinitialspace=True):
            if row["uuid"] != uuid:
                raise ValueError("wrong device in continuous telemetry")
            samples.append(
                [
                    row[k]
                    for k in (
                        "clocks.current.sm [MHz]",
                        "clocks.current.memory [MHz]",
                        "utilization.gpu [%]",
                    )
                ]
            )
    else:
        for sample in data[field]:
            state = sample["state" if field == "load_samples" else "gpu_state"]
            rows = list(csv.reader(state.splitlines(), skipinitialspace=True))
            if len(rows) != 1 or rows[0][1] != uuid:
                raise ValueError("wrong device in telemetry record")
            samples.append([rows[0][i] for i in (2, 3, 6)])
    samples = [tuple(int(v.split()[0]) for v in s) for s in samples]
    return dict(
        **extra,
        samples=len(samples),
        active_samples=sum(u > 0 for _, _, u in samples),
        sm_mhz_counts=dict(Counter(sm for sm, _, _ in samples)),
        memory_mhz_counts=dict(Counter(mem for _, mem, _ in samples)),
        active_sm_mhz_counts=dict(Counter(sm for sm, _, u in samples if u > 0)),
        active_memory_mhz_counts=dict(Counter(mem for _, mem, u in samples if u > 0)),
        idle_sm_mhz_counts=dict(Counter(sm for sm, _, u in samples if u == 0)),
    )


def clock_plan(op, rows):
    plan = {"policy": "published_driver", "lock_sm_mhz": None}
    if op not in TELEMETRY:
        plan["reason"] = (
            "published attention driver already locks 1200 MHz"
            if op == "attention_dkdv"
            else "no supplemental clock protocol for this operator"
        )
        return plan
    sources = {r["timing_record"] for r in rows}
    if len(sources) != 1:
        plan["reason"] = "no unique archived main timing file"
        return plan
    source = sources.pop()
    raw = (ROOT / source).read_bytes()
    data = json.loads(raw)
    uuid = data.get("physical_uuid") or data.get("gpu_uuid") or ""
    uuid = "GPU-" + uuid.removeprefix("GPU-")
    field = TELEMETRY[op]
    plan.update(
        source=source,
        source_sha256=hashlib.sha256(raw).hexdigest(),
        telemetry_field=field,
        archived_uuid=uuid,
        archived_lock=data.get("clocks_locked", "unknown"),
    )
    try:
        stats = sample_summary(ROOT / source, data, field, uuid)
    except (OSError, IndexError, KeyError, TypeError, ValueError) as exc:
        plan["reason"] = f"unusable in-run telemetry: {exc}"
        return plan
    plan.update(stats)
    sm = stats["active_sm_mhz_counts"]
    memory = stats["active_memory_mhz_counts"]
    if stats["active_samples"] < max(2, len(rows)) or len(sm) != 1 or len(memory) != 1:
        plan["reason"] = (
            "insufficient or variable clocks across archived active samples"
        )
    else:
        plan.update(
            policy="supplemental_sm_lock",
            lock_sm_mhz=next(iter(sm)),
            observed_memory_mhz=next(iter(memory)),
            reason="all archived samples with nonzero utilization agree",
        )
    return plan


def smi(device, *options):
    return subprocess.check_output(
        ["nvidia-smi", "-i", str(device), *options], text=True
    ).strip()


def snapshot(device):
    output = smi(
        device,
        "--query-gpu=uuid,name,clocks.current.sm,clocks.current.memory",
        "--format=csv,noheader,nounits",
    )
    uid, name, sm, mem = next(csv.reader([output], skipinitialspace=True))
    return dict(uuid=uid, name=name, sm_mhz=int(sm), memory_mhz=int(mem))


@contextmanager
def apply_clock_plan(plan, device, record, measured_file=None):
    """Record preflight, change only SM frequency, and reset on exit."""
    state = dict(**plan, device=device, status="driver_policy")

    def persist():
        record.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    persist()
    lock = plan["lock_sm_mhz"]
    if lock is None:
        yield
        return
    changed = False
    try:
        state["before"] = snapshot(device)
        if state["before"]["name"] != "NVIDIA H100 80GB HBM3":
            raise ValueError(
                "recorded-clock replay requires an allocated H100 80GB HBM3"
            )
        if state["before"]["memory_mhz"] != plan["observed_memory_mhz"]:
            raise ValueError(
                "physical GPU memory clock differs from archived telemetry"
            )
        if smi(device, "--query-compute-apps=pid", "--format=csv,noheader"):
            raise ValueError("allocated GPU has active compute processes")
        preserve = os.environ.get("TTIR_H100_PRESERVE_SM_LOCK") == "1"
        if preserve or state["before"]["sm_mhz"] == lock:
            state["status"] = "observe_existing_clock"
            state["external_lock_preserved"] = preserve
        else:
            state["lock_response"] = smi(device, "-lgc", f"{lock},{lock}")
            changed = True
            state["after_lock"] = snapshot(device)
            state["status"] = "lock_applied"
        persist()
        yield
        if measured_file is not None and measured_file.is_file():
            measured = json.loads(measured_file.read_text())
            fresh = sample_summary(
                measured_file,
                measured,
                plan["telemetry_field"],
                state["before"]["uuid"],
            )
            state["measured"] = fresh
            if (
                not fresh["active_samples"]
                or set(fresh["active_sm_mhz_counts"]) != {lock}
                or set(fresh["active_memory_mhz_counts"])
                != {plan["observed_memory_mhz"]}
            ):
                raise ValueError(
                    "Fresh telemetry differs from requested active SM or observed memory clock"
                )
    except BaseException as exc:
        state["error"] = str(exc)
        state["status"] = "failed"
        raise
    finally:
        if changed:
            try:
                state["reset_response"] = smi(device, "-rgc")
                state["reset"] = True
            except (OSError, subprocess.SubprocessError) as exc:
                state.update(reset=False, status="reset_failed", reset_error=str(exc))
                raise
            finally:
                persist()
        else:
            persist()
