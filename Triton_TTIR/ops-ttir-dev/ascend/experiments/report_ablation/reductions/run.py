"""Direct paired 910C ablations; run from ascend/experiments with PYTHONPATH=. ."""

import argparse
import itertools
import os
import statistics
from pathlib import Path

import cases
import native
import torch
from accuracy import verify
from baselines import write
from freeze import HERE, digest, freeze
from round3_run import read
from round4_reductions.kernels import var_group
from timing import TimedGraph, paired

ROOT = Path(__file__).resolve().parent
POINTS = {
    "mean": [3, 13, 19, 21, 26],
    "sum": [1, 12, 13, 14, 16],
    "var_mean": [6, 8, 12, 18, 20, 21, 22, 24],
    "logsumexp": [12, 16, 18, 19, 21, 25, 29],
}


def archived(op, index, name, label="candidate"):
    rd = (
        "round4"
        if name in ("rows_group_v2", "rows_chan_v1", "sum_dual_output")
        else "round3"
    )
    data = read(f"{rd}/results/{name}/main/{op}/{index:02}.json")
    assert data["status"] == "MEASURED"
    if "executions" in data:
        return data["executions"][label]
    return [
        {"abi": s["abi"], "options": s["options"], "grid": s["grid"], **s[label]}
        for s in data["stages"]
    ]


def ir_of(stage):
    ir = (HERE / stage["file"]).read_text()
    assert digest(ir) == stage["ttir"]
    return ir


def local(stage, ir, variant, grid=None):
    path = ROOT / "ir" / variant / digest(ir)[:20] / "candidate.ttir"
    freeze(path, ir)
    return dict(
        file=str(path.relative_to(HERE)),
        ttir=digest(ir),
        abi=stage["abi"],
        options=stage["options"],
        grid=grid or stage["grid"],
    )


def plan(op, index, shape):
    rd3 = dict(
        mean="reduce_h100_v1",
        sum="reduce_h100_v1",
        var_mean="var_short_v2",
        logsumexp="lse_dispatch_v3",
    )[op]
    original = archived(op, index, rd3, "original")
    narrow = archived(op, index, rd3, "parent")
    best3 = archived(op, index, rd3)
    seq = {"original": original, "parent": narrow}
    if op == "mean":
        stage = best3[0]
        ir = ir_of(stage)
        if "%unroll0_offsets" in ir:
            start = ir.index("      %step1 =")
            sum_start = ir.index("      %sum0 =", start)
            sum_end = ir.index("\n", sum_start)
            emit = ir.index("      scf.yield %sum3", sum_end)
            ir = (
                ir[:start]
                + ir[sum_start:sum_end]
                + "\n"
                + ir[emit:].replace("scf.yield %sum3", "scf.yield %sum0", 1)
            )
            ir = ir.replace("    %four = arith.constant 4 : i32\n", "").replace(
                "step %four iter_args", "step %c1_i32 iter_args", 1
            )
            seq["single_row_loop"] = [local(stage, ir, "single_row_loop")]
        seq["final"] = best3
    elif op == "sum":
        seq["two_stage"] = best3
        final = archived(op, index, "sum_dual_output")
        if shape[0] <= 16384:
            stage = final[0]
            ir = ir_of(stage)
            start, stop = ir.index('    %total = "tt.reduce"'), ir.index(
                "    %g = tt.make_range"
            )
            ir = (ir[:start] + ir[stop:]).replace(
                "    tt.store %Out, %total : !tt.ptr<f32>\n", ""
            )
            seq["one_program_partials"] = [
                local(stage, ir, "one_program_partials"),
                best3[1],
            ]
        seq["final"] = final
    elif op == "var_mean":
        m, n = shape
        seq["one_tile"] = best3
        final = archived(op, index, "rows_group_v2")
        if n < 4096:
            grouped = final[0]
            one, _ = var_group(ir_of(grouped), 1, n)
            seq["group_of_one"] = [local(grouped, one, "group_of_one", [m, 1, 1])]
        else:
            seq["alternative"] = archived(op, index, "rows_chan_v1")
        seq["final"] = final
    else:
        if index in (16, 21, 25, 29):
            seq["single_exp_guarded"] = archived(op, index, "reduce_h100_v1")
        if index == 18:
            stage = best3[0]
            fast, fallback = ir_of(stage).split("    } else {", 1)
            assert "end = 128 :" in fast and "tensor<128x" in fast
            fast = fast.replace("end = 128 :", "end = 512 :").replace(
                "tensor<128x", "tensor<512x"
            )
            seq["width512"] = [
                local(stage, fast + "    } else {" + fallback, "width512")
            ]
        if index in (25, 29):
            seq["two_pass_all"] = archived(op, index, "lse_twopass_v2")
        seq["final"] = best3
    return seq


def measure(row, mode, build_plan=plan):
    op, i, shape = row["op"], row["index"], row["shape"]
    seed = {"main": 1753, "repeat": 4973, "confirm": 9973}[mode] + i
    torch.manual_seed(seed)
    base = read(row["baseline_record"])
    case = cases.make(
        op, shape, cases.load(op), profile=Path(row["baseline_record"]).parts[1]
    )
    seq = build_plan(op, i, shape)
    launches = {}
    accuracy = {}
    for name, stages in seq.items():
        functions = []
        case.clear()
        for j, stage in enumerate(stages):
            ir_of(stage)
            kernel = native.from_file(
                HERE / stage["file"], stage["options"], stage["abi"]
            )
            image_hash = digest(kernel.kernel)
            if "npubin" in stage:
                assert stage["npubin"] == image_hash
            stage["npubin"] = image_hash
            grid = tuple(stage["grid"])
            if op == "sum" and stage["abi"] == ["*fp32"] * 3:
                args = (case.inputs[0], case.buffers[0][0], case.buffers[1][0])

                def launch(kernel=kernel[grid], args=args):
                    kernel(*args)

            else:
                step = case.steps[j]
                assert step[3] == stage["options"]
                launch = native.launcher(
                    kernel, (step[0], grid, step[2], step[3]), base["stages"][j]
                )
            launch()
            functions.append(launch)
        accuracy[name] = verify(op, shape, case)
        launches[name] = functions
    graphs = {name: TimedGraph(fns, 16) for name, fns in launches.items()}
    graphs["control"] = TimedGraph(launches["original"], 16)
    raw = paired(graphs, 7, 20, seed)
    ratios = {
        f"{a}/{b}": statistics.median(r["us"][a] / r["us"][b] for r in raw)
        for a, b in itertools.combinations(graphs, 2)
    }
    return dict(
        op=op,
        shape=shape,
        index=i,
        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        mode=mode,
        seed=seed,
        executions=seq,
        accuracy=accuracy,
        raw=raw,
        ratios=ratios,
        rounds=7,
        rep_ms=20,
        launches_per_graph=16,
        aa=ratios["original/control"],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["main", "repeat", "confirm"])
    ap.add_argument("ops", nargs="+", choices=POINTS)
    ap.add_argument("--indices", type=int, nargs="+")
    ap.add_argument("--output", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    torch.set_num_threads(4)
    native.init()
    for row in read("shape_results.json"):
        op, i = row["op"], row["index"]
        if (
            op not in args.ops
            or i not in POINTS[op]
            or (args.indices and i not in args.indices)
        ):
            continue
        dest = args.output / args.mode / op / f"{i:02}.json"
        if dest.exists():
            continue
        result = measure(row, args.mode)
        write(dest, result)
        print(op, i, result["aa"], result["ratios"]["original/final"], flush=True)
