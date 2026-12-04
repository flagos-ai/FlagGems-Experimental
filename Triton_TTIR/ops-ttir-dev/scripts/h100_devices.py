"""Resolve the physical H100 used for each archived main measurement."""

import csv
import json
import os
import subprocess
from pathlib import Path
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]


def _archived_uuid(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    env = data.get("environment", data)
    value = env.get("physical_uuid") or env.get("gpu_uuid")
    if not value:
        index = env.get(
            "visible_devices", env.get("cuda_visible_devices", env.get("device"))
        )
        snapshot = env.get("gpu_snapshot") or env.get("gpu")
        if not snapshot:
            raise ValueError(f"No archived GPU identity in {path}")
        rows = list(csv.DictReader(snapshot.splitlines(), skipinitialspace=True))
        if rows and "index" in rows[0]:
            rows = [r for r in rows if r["index"] == str(index)]
        # Attention recorded one already-filtered device with a UUID-only header.
        if len(rows) != 1:
            raise ValueError(f"Ambiguous archived GPU for index {index} in {path}")
        value = rows[0]["uuid"]
    return "GPU-" + str(UUID(value.removeprefix("GPU-")))


def original_devices(cases):
    """Return operator -> current physical index, constrained by CUDA_VISIBLE_DEVICES."""
    try:
        inventory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"Cannot read H100 UUIDs from nvidia-smi: {exc}") from exc
    by_uuid = {}
    for index, value in csv.reader(inventory.splitlines(), skipinitialspace=True):
        uuid = "GPU-" + str(UUID(value.strip().removeprefix("GPU-")))
        index = index.strip()
        if not index.isdecimal() or uuid in by_uuid or index in by_uuid.values():
            raise ValueError(f"Invalid nvidia-smi device inventory: {index}, {value}")
        by_uuid[uuid] = index

    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed = set(by_uuid.values())
    if mask is not None:
        allowed = set()
        for token in mask.split(","):
            token = token.strip()
            if not token or token == "-1":
                break
            if token.startswith("GPU-"):
                matches = [
                    idx for uuid, idx in by_uuid.items() if uuid.startswith(token)
                ]
            else:
                matches = [token] if token in by_uuid.values() else []
            if len(matches) != 1:
                raise ValueError(
                    f"Unknown or ambiguous CUDA_VISIBLE_DEVICES entry {token!r}"
                )
            if matches[0] in allowed:
                raise ValueError(f"Duplicate GPU in CUDA_VISIBLE_DEVICES={mask!r}")
            allowed.add(matches[0])

    selected = {}
    for operator, filename in dict.fromkeys(
        (c["operator"], c["timing_record"]) for c in cases
    ):
        uuid = _archived_uuid(ROOT / filename)
        if uuid not in by_uuid:
            raise ValueError(
                f"{operator}: original H100 {uuid} is missing from the current host"
            )
        index = by_uuid[uuid]
        if index not in allowed:
            raise ValueError(
                f"{operator}: original H100 {uuid} ({index}) is outside CUDA_VISIBLE_DEVICES={mask!r}"
            )
        if operator in selected and selected[operator] != index:
            raise ValueError(
                f"{operator}: archived main records used multiple physical GPUs"
            )
        selected[operator] = index
    return selected
