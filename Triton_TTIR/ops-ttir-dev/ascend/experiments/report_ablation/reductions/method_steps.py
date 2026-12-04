"""Isolate the individual source-equivalent Mean and VarMean edits on 910C."""

import argparse
import re
from pathlib import Path

import torch

import native
from baselines import write
from report_ablation.reductions.run import ROOT, ir_of, local, measure, plan
from round3_run import read

POINTS = {"mean": (13, 21, 26), "var_mean": (8, 12, 24)}


def intermediate(op, index, shape):
    versions = plan(op, index, shape)
    if op == "mean":
        stage = versions["single_row_loop"][0]
        guarded = ir_of(stage)
        prefix, body = guarded.split("    scf.if %in_shape {\n", 1)
        hot, tail = body.split("    } else {\n", 1)
        assert shape[2] % 1024 == 0
        masked, n = re.subn(r"(tt.load %\w+) :", r"\1, %k_mask_16, %cst :", hot)
        assert n == 1
        masked, n = re.subn(r"(tt.store %\w+, %\w+) :", r"\1, %k_mask_16 :", masked)
        assert n == 1
        ungated_head = prefix.split("    %spec_N = ", 1)[0]
        function_end = tail[tail.index("    tt.return") :]
        dynamic = (
            ungated_head
            + masked.replace("%spec_N", "%N").replace("%spec_K", "%K")
            + function_end
        )
        guarded_mask = (
            prefix + "    scf.if %in_shape {\n" + masked + "    } else {\n" + tail
        )
        versions["flat_masked_dynamic"] = [
            local(stage, dynamic, "flat_masked_dynamic_v1")
        ]
        versions["flat_masked_guard"] = [
            local(stage, guarded_mask, "flat_masked_guard_v1")
        ]
    else:
        stage = versions["one_tile"][0]
        ir = ir_of(stage)
        hot, tail = ir.split("    } else {", 1)
        match = re.search(r"^\s*%x_18 = tt.load[^\n]+", hot, re.M)
        assert match and hot.count("%diff_19 = arith.subf %x_18,") == 1
        fetch_again = match[0].replace("%x_18 =", "%reloaded =")
        offset = hot.index("      %diff_19 =")
        hot = hot[:offset] + fetch_again + "\n" + hot[offset:]
        hot = hot.replace(
            "%diff_19 = arith.subf %x_18,", "%diff_19 = arith.subf %reloaded,"
        )
        versions["one_tile_reload"] = [
            local(stage, hot + "    } else {" + tail, "one_tile_reload_v1")
        ]
    return versions


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["main", "repeat", "confirm"])
    p.add_argument("--output", type=Path, default=ROOT / "method_step_results")
    a = p.parse_args()
    native.init()
    torch.set_num_threads(4)
    for row in read("shape_results.json"):
        op, i = row["op"], row["index"]
        if i not in POINTS.get(op, ()):
            continue
        dest = a.output / a.mode / op / f"{i:02}.json"
        if dest.exists():
            continue
        result = measure(row, a.mode, build_plan=intermediate)
        write(dest, result)
        print(op, i, result["aa"], flush=True)
