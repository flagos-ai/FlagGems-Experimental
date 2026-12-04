"""Restore the selected input bits for zero scores using public stable IDs."""

import argparse
import os
import statistics
import traceback

import cases
import native
import torch
from accuracy import verify
from baselines import write
from freeze import HERE, digest, freeze
from round3_run import read
from round4_topk.precision import DISTS, compare, test_values
from timing import TimedGraph, paired

OP = "partial_topk"
TAG = "signed_zero_epilogue_v2"
ROOT = HERE / "round4"


def repair_ir(n, k):
    chunks = (n + 1023) // 1024
    signature = ", ".join(
        f"%{name}: !tt.ptr<i32>" for name in ("X", "PV", "PI", "V", "I")
    )
    return f"""module attributes {{hacc.target = #hacc.target<"Ascend910_9382">}} {{
  tt.func public @restore_selected_zero({signature}) {{
    %row = tt.get_program_id x : i32
    %chunk = tt.get_program_id y : i32
    %n = arith.constant {n} : i32
    %chunks = arith.constant {chunks} : i32
    %k = arith.constant {k} : i32
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %mask = arith.constant 2147483647 : i32
    %idxrow = arith.muli %row, %n : i32
    %x = tt.addptr %X, %idxrow : !tt.ptr<i32>, i32
    %local = arith.cmpi slt, %chunk, %chunks : i32
    %ob = arith.muli %row, %k : i32
    %r = arith.muli %row, %chunks : i32
    %c = arith.addi %r, %chunk : i32
    %pb = arith.muli %c, %k : i32
    %outp = tt.addptr %PV, %pb : !tt.ptr<i32>, i32
    %idxp = tt.addptr %PI, %pb : !tt.ptr<i32>, i32
    %outf = tt.addptr %V, %ob : !tt.ptr<i32>, i32
    %idxf = tt.addptr %I, %ob : !tt.ptr<i32>, i32
    %out = arith.select %local, %outp, %outf : !tt.ptr<i32>
    %ids = arith.select %local, %idxp, %idxf : !tt.ptr<i32>
    scf.for %i = %zero to %k step %one : i32 {{
      %p = tt.addptr %out, %i : !tt.ptr<i32>, i32
      %v = tt.load %p : !tt.ptr<i32>
      %abs = arith.andi %v, %mask : i32
      %iszero = arith.cmpi eq, %abs, %zero : i32
      scf.if %iszero {{
        %ip = tt.addptr %ids, %i : !tt.ptr<i32>, i32
        %id = tt.load %ip : !tt.ptr<i32>
        %xp = tt.addptr %x, %id : !tt.ptr<i32>, i32
        %bits = tt.load %xp : !tt.ptr<i32>
        tt.store %p, %bits : !tt.ptr<i32>
      }}
    }}
    tt.return
  }}
}}
"""


def run(index, mode, base_variant=None):
    seed = (42 if mode == "main" else 123) + index
    torch.manual_seed(seed)
    shape = cases.MATRIX[OP]["shapes"][index]
    m, n, k = shape
    c = cases.make(OP, shape, cases.load(OP))
    rec = read(f"round3/results/h100_selection_v1/main/{OP}/{index:02}.json")
    b = read(f"results/baseline_v2/{OP}/{index:02}.json")
    calls = {label: [] for label in ["original", "parent", "candidate"]}
    exe = {label: [] for label in calls}
    variant = TAG if not base_variant else TAG + "_" + base_variant
    for j, (stage, meta, step) in enumerate(
        zip(rec["stages"], b["stages"], c.steps, strict=True)
    ):
        for label in calls:
            info = stage["original" if label == "original" else "candidate"]
            grid = meta["grid"]
            if label == "candidate" and base_variant:
                other = read(
                    f"round4/results/{base_variant}/main/{OP}/{index:02}.json"
                )["stages"][j]
                info = other["candidate"]
                grid = info["grid"]
            ck = native.from_file(HERE / info["file"], meta["options"], meta["abi"])
            assert digest(ck.kernel) == info["npubin"]
            calls[label].append(
                native.launcher(ck, (step[0], tuple(grid), step[2], step[3]), meta)
            )
            exe[label].append(
                dict(
                    **{z: info[z] for z in ("file", "npubin", "ttir")},
                    grid=grid,
                    abi=meta["abi"],
                    options=meta["options"],
                )
            )
    text = repair_ir(n, k)
    path = ROOT / "ir" / variant / OP / digest(text)[:20] / "repair.ttir"
    freeze(path, text)
    abi = ["*i32"] * 5
    opts = (
        {"enable_auto_blockify": True} if m * ((n + 1023) // 1024 + 1) >= 65535 else {}
    )
    ck = native.from_file(path, opts, abi)
    args = [c.inputs[0].view(torch.int32)] + [v.view(torch.int32) for v, _ in c.buffers]
    grid = (m, (n + 1023) // 1024 + 1, 1)
    calls["candidate"].append(lambda: ck[grid](*args))
    exe["candidate"].append(
        dict(
            file=str(path.relative_to(HERE)),
            ttir=digest(text),
            npubin=digest(ck.kernel),
            grid=grid,
            abi=abi,
            options=opts,
        )
    )
    if mode == "edge":
        for name in DISTS:
            test_values(c.inputs[0], name)
            saved = c.inputs[0].cpu().view(torch.int32)
            c.clear()
            for fn in calls["candidate"]:
                fn()
            torch.npu.synchronize()
            r = compare(c, shape)
            r["input_bits_unchanged"] = torch.equal(
                saved, c.inputs[0].cpu().view(torch.int32)
            )
            r["passed"] = (
                all(v == 0 for v in r["errors"].values())
                and r["guards"]
                and r["input_bits_unchanged"]
            )
            write(
                ROOT / "precision" / variant / f"{index:02}-{name}.json",
                dict(shape=shape, distribution=name, **r),
            )
        return
    acc = {}
    for name, seq in calls.items():
        c.clear()
        for fn in seq:
            fn()
        acc[name] = verify(OP, shape, c)
    graphs = {label: TimedGraph(seq, count=16) for label, seq in calls.items()}
    graphs["control"] = graphs["parent"]
    raw = paired(graphs, 7, 20, seed)

    def ratio(a, b):
        return statistics.median(v["us"][a] / v["us"][b] for v in raw)

    return dict(
        status="MEASURED",
        shape=shape,
        index=index,
        op=OP,
        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        seed=seed,
        executions=exe,
        raw=raw,
        rounds=7,
        rep_ms=20,
        launches_per_graph=16,
        aa=ratio("parent", "control"),
        total=ratio("original", "candidate"),
        increment=ratio("parent", "candidate"),
        accuracy=acc,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["main", "repeat", "edge"])
    p.add_argument("--indices", type=int, nargs="+")
    a = p.parse_args()
    torch.set_num_threads(4)
    native.init()
    for i in (
        a.indices if a.indices is not None else range(6 if a.mode == "edge" else 30)
    ):
        try:
            r = run(i, a.mode)
        except Exception:
            r = dict(status="FAIL", error=traceback.format_exc())
        if r is not None:
            write(ROOT / "results" / TAG / a.mode / OP / f"{i:02}.json", r)
        print(i, r["status"] if r else "CHECKED", flush=True)
