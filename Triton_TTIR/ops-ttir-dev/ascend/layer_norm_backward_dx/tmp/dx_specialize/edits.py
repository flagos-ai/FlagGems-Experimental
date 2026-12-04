"""Eliminate redundant memory masks for an exactly matched full dX tile."""

import re


def rewrite(op, index, shape, stage, ir, variant):
    assert op == "layer_norm_backward_dx" and stage == 0 and variant == "dx_exact"
    n = shape[1]
    header = ir.index("\n", ir.index("  tt.func public")) + 1
    end = ir.index("    tt.return", header)
    body = ir[header:end]
    tile = int(re.search(r"tt.make_range \{end = (\d+)", body)[1])
    fast = re.sub(r"%N\b", "%specialized_n", body)
    streamed = "%lane_stats:2 = scf.for" in body
    assert streamed or n <= tile
    if n % tile == 0:
        fast, loads = re.subn(r"(tt.load %\w+), %mask_1, %cst :", r"\1 :", fast)
        fast, stores = re.subn(r"(tt.store %\w+, %\w+), %mask_1 :", r"\1 :", fast)
        assert loads == (6 if streamed else 3) and stores == 1
    guard = (
        f"    %specialized_n = arith.constant {n} : i32\n"
        "    %matches_n = arith.cmpi eq, %N, %specialized_n : i32\n"
        "    scf.if %matches_n {\n"
    )
    return ir[:header] + guard + fast + "    } else {\n" + body + "    }\n" + ir[end:]
