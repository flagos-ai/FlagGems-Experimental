"""Measure a frozen H100-inspired edit against its actual Ascend parent."""

import argparse
import json
import os
import statistics
import traceback
from pathlib import Path

import cases
import native
import torch
from accuracy import verify
from baselines import write
from freeze import HERE, digest, freeze
from h100_rewrites import candidate
from timing import TimedGraph, paired

OUT = HERE / "h100_port"
OPS = ("layer_norm", "layer_norm_backward_dx", "norm_quant")


def read(path):
    return json.loads((HERE / path).read_text())


def prepare(row, small=False):
    op, shape = row["op"], row["shape"]
    tested_shape = [min(3, shape[0]), shape[1]] if small else shape
    case = cases.make(op, tested_shape, cases.load(op))
    (step,) = case.steps
    record = read(row["baseline_record"])
    (stage,) = row["stages"]
    files = {"parent": HERE / stage["candidate"]}
    if row["status"] == "paired":
        (r,) = record["stages"]
        files["original"] = HERE / stage["baseline"]
        options, abi, positions = r["options"], r["abi"], r["runtime_indices"]
        (measured,) = read(row["main"]["record"])["stages"]
        expected = {
            "original": (r["source"]["ttir"], r["baseline"]["npubin"]),
            "parent": (measured["candidate"], measured["candidate_npubin"]),
        }
        grid = r["grid"]
        assert step[3] == options
    else:
        u = read(row["accuracy_record"])
        expected = {"parent": (u["candidate_ttir"], u["npubin"])}
        options, grid = u["options"], u["grid"]
        abi = (
            ["*fp16"] * 4 + ["*fp32"] * 2 + ["i32"] * 2
            if op == "layer_norm_backward_dx"
            else ["*fp16"] * 3 + ["*fp32", "*i8", "*fp32"]
        )
        positions = list(range(len(abi)))
    assert tuple(grid) == (shape[0], 1, 1) and step[1] == (tested_shape[0], 1, 1)
    parent = files["parent"]
    ir = candidate(op, parent.read_text(), shape[1])
    dest = OUT / "ir" / op / digest(ir)[:20] / "candidate.ttir"
    freeze(dest, ir)
    files["candidate"] = dest
    kernels, stages = {}, {}
    for label, path in files.items():
        ck = native.from_file(path, options, abi)
        sha, binary = digest(path.read_bytes()), digest(ck.kernel)
        if label in expected:
            assert (sha, binary) == expected[label], (label, sha, binary)
        kernels[label] = native.launcher(ck, step, dict(runtime_indices=positions))
        stages[label] = dict(
            file=str(path.relative_to(HERE)),
            ttir=sha,
            npubin=binary,
            ub_bits=getattr(ck.metadata, "required_ub_bits", None),
        )
    return case, kernels, dict(stages=stages, grid=step[1], options=options, abi=abi)


def run(row, mode):
    op, i = row["op"], row["index"]
    seed = {"main": 42, "repeat": 123, "confirm": 2026}[mode] + i
    torch.manual_seed(seed)
    case, kernels, r = prepare(row)
    r.update(seed=seed, accuracy={})
    for label, fn in kernels.items():
        case.clear()
        fn()
        r["accuracy"][label] = verify(op, row["shape"], case)
    rounds, rep = {
        "layer_norm": (5, 10),
        "layer_norm_backward_dx": (3, 10),
        "norm_quant": (7, 20),
    }[op]
    graphs = {label: TimedGraph([fn], count=16) for label, fn in kernels.items()}
    graphs["control"] = graphs["parent"]
    raw = paired(graphs, rounds, rep, seed)

    def ratio(a, b):
        return statistics.median(x["us"][a] / x["us"][b] for x in raw)

    return dict(
        **r,
        status="MEASURED",
        rounds=rounds,
        rep_ms=rep,
        raw=raw,
        increment=ratio("parent", "candidate"),
        aa=ratio("parent", "control"),
        total=ratio("original", "candidate") if "original" in kernels else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["main", "repeat", "confirm"])
    p.add_argument("op", choices=OPS)
    p.add_argument("--indices", nargs="+", type=int)
    p.add_argument("--output", type=Path, default=OUT, help="root for timing JSONs")
    args = p.parse_args()
    torch.set_num_threads(4)
    native.init()
    for row in read("shape_results.json"):
        i, op = row["index"], row["op"]
        if op != args.op or (args.indices is not None and i not in args.indices):
            continue
        dst = args.output / args.mode / op / f"{i:02}.json"
        if dst.exists():
            continue
        try:
            data = run(row, args.mode)
        except Exception:
            data = dict(status="FAIL", error=traceback.format_exc())
        write(
            dst,
            dict(
                op=op,
                index=i,
                shape=row["shape"],
                device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                **data,
            ),
        )
        print(i, data["status"], data.get("increment"), flush=True)
