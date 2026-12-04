"""Check exact batched launches and the scalar-row fallback with the archived oracles."""

# A direct CLI launch can resolve this operator-local script outside the engine.
if __name__ == "__main__" and __package__ is None:
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments"))

import argparse
import functools
import json
import os
import traceback

import native
import torch
from baselines import write
from freeze import HERE, digest
from h100_dx_checks import OP, check, stress
from round4_dx.edits import candidate_grid

VARIANT = "dx_batch_v3"
ROOT = HERE / "round4"
STRESS = ROOT / "validation" / VARIANT


@functools.cache
def record(n):
    widths = list(range(1024, 15873, 512))
    width = next((w for w in widths if w >= n), widths[-1])
    idx = widths.index(width)
    return json.loads(
        (ROOT / "results" / VARIANT / "main" / OP / f"{idx:02}.json").read_text()
    )


def grid(m, n):
    row = record(n)
    return (
        candidate_grid(OP, row["index"], [m, n], 0, (m, 1, 1), VARIANT)
        if n == row["shape"][1]
        else (m, 1, 1)
    )


@functools.cache
def load(n):
    stage = record(n)["stages"][0]
    info = stage["candidate"]
    p = HERE / info["file"]
    assert digest(p.read_bytes()) == info["ttir"]
    ck = native.from_file(p, stage["options"], stage["abi"])
    if os.getenv("TRITON_ENABLE_SANITIZER", "false").lower() != "true":
        assert digest(ck.kernel) == info["npubin"]
    return ck, info["ttir"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["stress", "one"])
    p.add_argument("n", nargs="?", type=int)
    a = p.parse_args()
    torch.set_num_threads(4)
    native.init()
    if a.task == "one":
        result = check((16, a.n, 16, "normal"), 42, load_kernel=load, grid_for=grid)
        print(json.dumps(result))
    else:
        stress(STRESS, load, grid)
        for n in range(1024, 15873, 512):
            for j, mode in enumerate(
                [
                    "normal",
                    "offset",
                    "constant",
                    "lowvar",
                    "zero_dy",
                    "noise",
                    "correlated",
                    "alternating",
                ]
            ):
                spec = (16, n, 16, mode, 1024.0)
                try:
                    result = check(spec, 42 + n + j, load_kernel=load, grid_for=grid)
                except Exception:
                    result = dict(passed=False, error=traceback.format_exc())
                write(
                    STRESS / "batched" / f"{n}_{mode}.json",
                    dict(spec=spec, grid=grid(16, n), **result),
                )
