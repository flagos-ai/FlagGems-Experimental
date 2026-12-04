"""Replay H100 dX pressure inputs against the corresponding guarded specialization."""

# A direct CLI launch can resolve this operator-local script outside the engine.
if __name__ == "__main__" and __package__ is None:
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments"))

import functools
import json

import native
import torch
from freeze import HERE, digest
from h100_dx_checks import OP, stress

ROOT = HERE / "round3"
RECORDS = [
    json.loads(p.read_text())
    for p in sorted((ROOT / "results/dx_exact/main" / OP).glob("*.json"))
]
assert len(RECORDS) == 30


@functools.cache
def load(n):
    # The next larger compiled row also admits the short tail on its fallback.
    row = next((r for r in RECORDS if r["shape"][1] >= n), RECORDS[-1])
    s = row["stages"][0]
    info = s["candidate"]
    p = HERE / info["file"]
    assert digest(p.read_bytes()) == info["ttir"]
    ck = native.from_file(p, s["options"], s["abi"])
    assert digest(ck.kernel) == info["npubin"]
    return ck, info["ttir"]


if __name__ == "__main__":
    torch.set_num_threads(4)
    native.init()
    stress(ROOT, load)
