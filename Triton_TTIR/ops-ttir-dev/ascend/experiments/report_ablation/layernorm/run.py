"""Time each frozen LayerNorm milestone in one interleaved 910C experiment per shape.

From the repository root with an idle ASCEND_RT_VISIBLE_DEVICES value, run:

    python ascend/experiments/report_ablation/layernorm/run.py layer_norm main --out /tmp/ln-check
    python ascend/experiments/report_ablation/layernorm/run.py layer_norm repeat --out /tmp/ln-check

Use layer_norm_backward_dx for dX. Each invocation defaults to the full width matrix.
"""

import argparse
import json
import os
import re
import statistics
import sys
from pathlib import Path

import torch

# Keep the same import path for direct and module launches.
OUT = Path(__file__).resolve().parent
ASCEND = OUT.parents[1]
sys.path.insert(0, str(ASCEND))

import cases  # noqa: E402
import native  # noqa: E402
from accuracy import verify  # noqa: E402
from baselines import write  # noqa: E402
from freeze import digest, freeze  # noqa: E402
from round4_dx.edits import layout  # noqa: E402
from timing import TimedGraph, paired  # noqa: E402


def read(path):
    return json.loads((ASCEND / path).read_text())


def replicated_w(ir, n):
    """Load a G x K map of repeated W addresses in the fast path with the same grid."""
    group, tile = layout(n, "dx_batch_v3")
    ptr = f"tensor<{group}x{tile}x!tt.ptr<f16>>"
    idx = f"tensor<{group}x{tile}xi32>"
    half = f"tensor<{group}x{tile}xf16>"
    full = f"tensor<{group}x{tile}xf32>"
    operands = ", %valid, %hzero" if n % tile else ""
    replacement = (
        f"      %wp_rep = tt.splat %W : !tt.ptr<f16> -> {ptr}\n"
        f"      %wa_rep = tt.addptr %wp_rep, %coff : {ptr}, {idx}\n"
        f"      %wh_rep = tt.load %wa_rep{operands} : {ptr}\n"
        f"      %w = arith.extf %wh_rep : {half} to {full}\n"
    )
    ir, count = re.subn(
        r"^      %wp = tt.splat[^\n]*\n(?:      %[^\n]*\n){4}      %w = tt.broadcast[^\n]*\n",
        replacement,
        ir,
        flags=re.M,
    )
    assert count == (1 if n <= tile else 2)
    return ir


def versions(op, i, n):
    filename = f"{op}/{i:02}.json"
    port = read(f"h100_port/main/{filename}")
    grid = port["grid"]
    p = port["stages"]
    entries = {}
    if "original" in p:
        entries["original"] = (p["original"], grid)
    if op == "layer_norm":
        entries["tile2048"] = (p["parent"], grid)
        entries["unroll"] = (p["candidate"], grid)
        for label in ["exact", "reuse"]:
            r = read(f"round3/results/ln_{label}/main/{filename}")["stages"][0]
            entries[label] = (r["candidate"], grid)
    else:
        entries["inv_n" if "original" in p else "stream1024"] = (p["parent"], grid)
        entries["fold_mask"] = (p["candidate"], grid)
        r = read(f"round4/results/dx_batch_v3/main/{filename}")["stages"][0]
        entries["exact"] = (r["parent"], r["parent"]["grid"])
        batch = r["candidate"]
        assert digest((ASCEND / batch["file"]).read_bytes()) == batch["ttir"]
        ir = replicated_w((ASCEND / batch["file"]).read_text(), n)
        path = OUT / "ir" / f"w_replicated_n{n}.ttir"
        freeze(path, ir)
        entries["grouped_w2d"] = (
            {"file": str(path.relative_to(ASCEND)), "ttir": digest(ir)},
            batch["grid"],
        )
        entries["grouped_w1d"] = (batch, batch["grid"])
    return entries, port["options"], port["abi"]


def run(op, n, mode):
    shape = [4096, n]
    i = cases.MATRIX[op]["shapes"].index(shape)
    entries, opts, abi = versions(op, i, n)
    seed = (6101 if mode == "main" else 9551) + i
    torch.manual_seed(seed)
    case = cases.make(op, shape, cases.load(op))
    (step,) = case.steps
    indices = [j for j in range(len(step[2])) if j not in step[0].constexprs]
    stages, launches, accuracy, rejected = {}, {}, {}, {}
    for label, (entry, grid) in entries.items():
        path = ASCEND / entry["file"]
        assert digest(path.read_bytes()) == entry["ttir"]
        try:
            ck = native.from_file(path, opts, abi)
        except Exception as exc:
            if label != "grouped_w2d":
                raise
            rejected[label] = dict(**entry, error=str(exc), grid=grid)
            continue
        binary = digest(ck.kernel)
        assert binary == entry.get("npubin", binary)
        stages[label] = dict(
            file=entry["file"], ttir=entry["ttir"], npubin=binary, grid=grid
        )
        fn = native.launcher(
            ck, (step[0], tuple(grid), step[2], opts), {"runtime_indices": indices}
        )
        case.clear()
        fn()
        accuracy[label] = verify(op, shape, case)
        launches[label] = fn

    graphs = {k: TimedGraph([fn], count=16) for k, fn in launches.items()}
    anchor = next(iter(launches))
    graphs["control"] = TimedGraph([launches[anchor]], count=16)
    raw = paired(graphs, rounds=7, rep_ms=10, seed=seed)
    pairs = dict(zip(list(launches)[1:], list(launches)[:-1]))
    return dict(
        op=op,
        shape=shape,
        index=i,
        mode=mode,
        seed=seed,
        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        options=opts,
        abi=abi,
        stages=stages,
        rejected=rejected,
        accuracy=accuracy,
        rounds=7,
        launches_per_graph=16,
        rep_ms=10,
        control=anchor,
        raw=raw,
        medians_us={k: statistics.median(r["us"][k] for r in raw) for k in graphs},
        step_ratios={
            f"{a}/{b}": statistics.median(r["us"][a] / r["us"][b] for r in raw)
            for b, a in pairs.items()
        },
        aa=statistics.median(r["us"][anchor] / r["us"]["control"] for r in raw),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=["layer_norm", "layer_norm_backward_dx"])
    parser.add_argument("mode", choices=["main", "repeat"])
    parser.add_argument(
        "--widths", nargs="+", type=int, default=range(1024, 15873, 512)
    )
    parser.add_argument("--out", type=Path, default=OUT / "results")
    args = parser.parse_args()
    torch.set_num_threads(4)
    native.init()
    for width in args.widths:
        path = args.out / args.op / args.mode / f"{width}.json"
        if path.exists():
            raise FileExistsError(f"Choose a new --out directory to preserve {path}")
        result = run(args.op, width, args.mode)
        write(path, result)
        print(args.op, width, result["step_ratios"], "A/A", result["aa"], flush=True)
