"""Paired component ablations of the archived Ascend complex kernels.

Run from the repository with ASCEND_RT_VISIBLE_DEVICES set to one free device.
"""

import argparse
import json
import os
import re
import statistics
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1]))

import cases  # noqa: E402
import native  # noqa: E402
import torch  # noqa: E402
from accuracy import verify  # noqa: E402
from baselines import write  # noqa: E402
from freeze import HERE, digest, freeze  # noqa: E402
from round3_selection.edits import moe_constants  # noqa: E402
from round3_selection.group_rank import archived_edit  # noqa: E402
from timing import TimedGraph, paired  # noqa: E402

SAMPLE = {
    "attention_dkdv": [2, 5, 10, 18, 26],
    "int4_gemm": [0, 1, 12, 16],
    "moe_routing": [0, 1, 12, 13],
    "norm_quant": [0, 7, 13, 15, 17],
}
FINAL = {
    "attention_dkdv": "h100_selection_v1",
    "int4_gemm": "h100_selection_v1",
    "moe_routing": "h100_moe_groups_v2",
    "norm_quant": "bounded_rne",
}


def read(path):
    return json.loads((HERE / path).read_text())


def intermediate(ir):
    path = OUT / "ir" / digest(ir)[:20] / "candidate.ttir"
    freeze(path, ir)
    return {"file": str(path.relative_to(HERE)), "ttir": digest(ir)}


def dot_only(ir):
    # Keep the cast at its old position and move just the independent dV dot.
    pattern = r"^(      %dv_\d+ = tt.dot [^\n]+\n)(.*?^      %dk_\d+ = tt.dot [^\n]+\n)"
    result, count = re.subn(pattern, r"\2\1", ir, flags=re.M | re.S)
    assert count == ir.count(" = scf.for ") > 0
    return result


def shared_wide_loads(ir, k):
    # Each K tile is entirely valid; its two nibbles share all quantizer metadata.
    assert k % 128 == 0 and "step %c16_i32" in ir
    start = ir.index("      %group_high =")
    stop = ir.index("      %high = ", start)
    for tag in ("scale", "zero"):
        lo = re.search(rf"(%{tag}_low_\d+) = arith.extf", ir)[1]
        hi = re.search(rf"(%{tag}_high_\d+) = arith.extf", ir)[1]
        ir = ir[:stop] + re.sub(rf"{hi}\b", lo, ir[stop:])
    return ir[:start] + ir[stop:]


def int4_steps(stage, shape):
    original, both = stage["original"], stage["parent"]
    ir = (HERE / both["file"]).read_text()
    assert shape[2] % 128 == 0 and "step %c16_i32" in ir
    # Start with shared low/high group IDs, using the original runtime division.
    orig = (HERE / original["file"]).read_text()
    div = re.search(r"^      %group_low_\d+ = arith.divsi [^\n]+", orig, re.M)[0]
    shared, count = re.subn(
        r"^      %group_shift = [^\n]+\n      %group_low_\d+ = arith.shrui [^\n]+",
        div,
        ir,
        flags=re.M,
    )
    assert count == 1
    wide = shared_wide_loads(ir, shape[2])
    # The 16-aligned tile is complete along K, but N may need a mask.
    mask = re.search(
        r"^      (%scale_low_\d+) = arith.andi (%packed_\d+), %scale_low_\d+ : tensor<8x16xi1>",
        wide,
        re.M,
    )
    unmasked, count = re.subn(
        rf"(= tt.load %(?:scale|zero)_low_\d+, ){mask[1]}(,)",
        rf"\g<1>{mask[2]}\2",
        wide,
    )
    assert count == 2
    # Represent a single group explicitly while keeping both loads 8x16-wide.
    scalar, count = re.subn(
        r"^      (%group_low_\d+) = arith.shrui %group_low, %group_shift : tensor<8x1xi32>[^\n]*",
        r"      %bits = arith.constant 7 : i32\n      %one_group = arith.shrui %k0, %bits : i32\n"
        r"      \1 = tt.splat %one_group : i32 -> tensor<8x1xi32>",
        unmasked,
        flags=re.M,
    )
    assert count == 1
    return dict(
        original=original,
        reuse_index=intermediate(shared),
        shared_index=both,
        shared_loads=intermediate(wide),
        n_mask=intermediate(unmasked),
        scalar_group=intermediate(scalar),
        final=stage["candidate"],
    )


def variants(op, index, shape, stage_num, stage):
    has_base = "original" in stage
    versions = {"original": stage["original"]} if has_base else {}
    parent, final = stage["parent"], stage["candidate"]
    ir = (HERE / parent["file"]).read_text()
    if op == "attention_dkdv":
        versions.update(flat_head=parent, late_dot=intermediate(dot_only(ir)))
    elif op == "int4_gemm":
        versions.update(
            shared_index=parent,
            shared_loads=intermediate(shared_wide_loads(ir, shape[2])),
        )
    elif op == "moe_routing":
        constants = moe_constants(ir, shape)
        membership = ir
        if stage_num == 1:
            membership = archived_edit("scripts/make_candidates.py", "membership")(
                ir, shape[1]
            )
        versions.update(
            shift=parent,
            constants=intermediate(constants),
            membership=intermediate(moe_constants(membership, shape)),
        )
    elif op == "norm_quant":
        port = read(f"h100_port/main/norm_quant/{index:02}.json")
        assert port["stages"]["candidate"]["ttir"] == parent["ttir"]
        versions["hoist_amax" if has_base else "stream"] = port["stages"]["parent"]
        versions["reciprocal"] = parent
    versions["final"] = final
    return versions


def run(op, row, mode, split_int4=False):
    index, shape = row["index"], row["shape"]
    seed = {"main": 7491, "repeat": 8171, "confirm": 8901}[mode] + index
    torch.manual_seed(seed)
    record = read(f"round3/results/{FINAL[op]}/main/{op}/{index:02}.json")
    assert record["shape"] == shape
    tag = Path(row["baseline_record"]).parts[1]
    case = cases.make(op, shape, cases.load(op), profile=tag)
    base = read(row["baseline_record"])
    sequences, stages = {}, []
    for j, (step, arch) in enumerate(zip(case.steps, record["stages"], strict=True)):
        abi, grid, opts = arch["abi"], arch["grid"], arch["options"]
        assert list(step[1]) == grid
        if "original" in arch:
            indices = base["stages"][j]["runtime_indices"]
            assert step[3] == opts
        else:
            assert op == "norm_quant" and len(abi) == 6 and j == 0
            indices = list(range(len(abi)))
        versions = (
            int4_steps(arch, shape)
            if split_int4
            else variants(op, index, shape, j, arch)
        )
        builds = {}
        for name, arch_ir in versions.items():
            path = HERE / arch_ir["file"]
            assert digest(path.read_bytes()) == arch_ir["ttir"]
            ck = native.from_file(path, opts, abi)
            binary_hash = digest(ck.kernel)
            if "npubin" in arch_ir:
                assert arch_ir["npubin"] == binary_hash
            builds[name] = {**arch_ir, "npubin": binary_hash}
            launch = native.launcher(ck, step, {"runtime_indices": indices})
            sequences.setdefault(name, []).append(launch)
        stages.append(dict(grid=grid, abi=abi, options=opts, versions=builds))

    correctness = {}
    anchor = None
    for name, launches in sequences.items():
        case.clear()
        for launch in launches:
            launch()
        correctness[name] = verify(op, shape, case)
        outputs = [v.cpu() for v, _ in case.buffers]
        if anchor is None:
            anchor = outputs
        correctness[name]["output_mismatches_vs_first"] = [
            int((a != b).sum()) for a, b in zip(anchor, outputs, strict=True)
        ]
    count = 1 if op == "int4_gemm" else 16
    rounds, rep_ms = (5, 10) if op == "moe_routing" else (7, 20)
    graphs = {
        name: TimedGraph(launches, count=count) for name, launches in sequences.items()
    }
    first = next(iter(sequences))
    graphs["control"] = TimedGraph(sequences[first], count=count)
    raw = paired(graphs, rounds, rep_ms, seed)

    def ratio(a, b):
        return statistics.median(r["us"][a] / r["us"][b] for r in raw)

    steps = list(sequences)
    return dict(
        op=op,
        index=index,
        shape=shape,
        mode=mode,
        seed=seed,
        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        stages=stages,
        correctness=correctness,
        steps=steps,
        launches_per_graph=count,
        rounds=rounds,
        rep_ms=rep_ms,
        raw=raw,
        aa=ratio(first, "control"),
        adjacent={b: ratio(a, b) for a, b in zip(steps, steps[1:])},
        first_to_final=ratio(first, "final"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=SAMPLE)
    parser.add_argument("mode", choices=("main", "repeat", "confirm"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument(
        "--split-int4",
        action="store_true",
        help="isolate the INT4 index, mask and load-width steps",
    )
    args = parser.parse_args()
    if args.split_int4 and args.op != "int4_gemm":
        parser.error("--split-int4 requires int4_gemm")
    native.init()
    torch.set_num_threads(4)
    indices = args.indices or SAMPLE[args.op]
    for row in read("shape_results.json"):
        if row["op"] == args.op and row["index"] in indices:
            dst = args.output / args.mode / args.op / f"{row['index']:02}.json"
            if dst.exists():
                raise FileExistsError(dst)
            out = run(args.op, row, args.mode, args.split_int4)
            write(dst, out)
            print(args.op, row["index"], out["adjacent"], flush=True)
