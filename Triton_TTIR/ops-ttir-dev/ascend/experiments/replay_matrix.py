"""Repeat archived points and write fresh records to a new directory."""

import argparse
import json
import os
from pathlib import Path

import cases
import native
import torch
from accuracy import verify
from baselines import write
from experiment import run_shape
from freeze import HERE, digest


def replay(row, mode):
    op, i, shape = row["op"], row["index"], row["shape"]
    mod = cases.load(op)
    if row["status"] == "paired":
        tag = Path(row[mode]["record"]).parts[1]
        base = Path(row["baseline_record"]).parts[1]
        return run_shape(op, i, shape, mode, tag, base, mod)
    record = json.loads((HERE / row["accuracy_record"]).read_text())
    torch.manual_seed((42 if mode == "main" else 123) + i)
    case = cases.make(op, shape, mod)
    (step,) = case.steps
    _, grid, args, _ = step
    assert list(grid) == record["grid"]
    path = HERE / row["stages"][0]["candidate"]
    assert digest(path.read_bytes()) == record["candidate_ttir"]
    abi = (
        ["*fp16"] * 4 + ["*fp32"] * 2 + ["i32"] * 2
        if op == "layer_norm_backward_dx"
        else ["*fp16"] * 3 + ["*fp32", "*i8", "*fp32"]
    )
    kernel = native.from_file(path, record["options"], abi)
    assert digest(kernel.kernel) == record["npubin"]
    case.clear()
    kernel[grid](*args[: len(abi)])
    return dict(status="CANDIDATE_ONLY", checks=verify(op, shape, case))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("main", "repeat"))
    p.add_argument("output", type=Path)
    p.add_argument("--op", choices=cases.MATRIX)
    p.add_argument("--index", type=int)
    a = p.parse_args()
    if a.index is not None and a.op is None:
        p.error("--index requires --op")
    torch.set_num_threads(4)
    native.init()
    rows = json.loads((HERE / "shape_results.json").read_text())
    selected = [
        r for r in rows if a.op in (None, r["op"]) and a.index in (None, r["index"])
    ]
    if not selected:
        p.error("no matching shape")
    a.output.mkdir(parents=True, exist_ok=False)
    for r in selected:
        data = replay(r, a.mode)
        write(
            a.output / r["op"] / f"{r['index']:02}.json",
            dict(
                shape=r["shape"], device=os.environ["ASCEND_RT_VISIBLE_DEVICES"], **data
            ),
        )
