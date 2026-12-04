"""Carry the selected finite FP32 value's sign in the stable 32-bit ID reduction."""

import re


def rewrite(op, index, shape, stage, ir, variant):
    assert variant == "folded_id_sign" and op == "partial_topk" and shape[1] < 2**30 - 1
    pattern = re.compile(
        r"^( +)(%best_id(?:_u1)?) = arith.select (%matches_\w+), (%\w+), (%\w+) :"
        r" tensor<(\d+)xi1>, tensor<\d+xi32>[^\n]*\n"
        r" +(%best_id_\w+) = (\"tt.reduce\"\(\2\).*?^ +}\) : \(tensor<\d+xi32>\) -> i32[^\n]*\n)",
        re.M | re.S,
    )

    def replace(m):
        space, selected, matches, ids, sentinel, width, winner, red = m.groups()
        suffix = "_u1" if "_u1" in selected else ""
        val = re.search(rf"{matches} = arith.cmpf oeq, (%\w+),", ir)[1]
        f = f"tensor<{width}xf32>"
        t = f"tensor<{width}xi32>"
        b = f"tensor<{width}xi1>"
        v = "%witness" + suffix
        it = [
            f"{v}_one_v = arith.constant dense<1> : {t}",
            f"{v}_s_v = arith.constant dense<31> : {t}",
            f"{v}_bits = tt.bitcast {val} : {f} -> {t}",
            f"{v}_sign = arith.shrui {v}_bits, {v}_s_v : {t}",
            f"{v}_id2 = arith.shli {ids}, {v}_one_v : {t}",
            f"{v}_code = arith.ori {v}_id2, {v}_sign : {t}",
            f"{v}_valid = arith.cmpi ne, {ids}, {sentinel} : {t}",
            f"{v}_match = arith.andi {matches}, {v}_valid : {b}",
            f"{selected} = arith.select {v}_match, {v}_code, {sentinel} : {b}, {t}",
            f"{v}_min = " + red.rstrip(),
            f"{v}_imax = arith.constant 2147483647 : i32",
            f"{v}_one = arith.constant 1 : i32",
            f"{v}_shift = arith.constant 31 : i32",
            f"{v}_data = arith.cmpi ne, {v}_min, {v}_imax : i32",
            f"{v}_id = arith.shrui {v}_min, {v}_one : i32",
            f"{winner} = arith.select {v}_data, {v}_id, {v}_imax : i32",
            f"{v}_sbit = arith.shli {v}_min, {v}_shift : i32",
            f"{v}_best = tt.bitcast %best{suffix} : f32 -> i32",
            f"{v}_mag = arith.andi {v}_best, {v}_imax : i32",
            f"{v}_payload = arith.ori {v}_mag, {v}_sbit : i32",
            f"{v}_score = tt.bitcast {v}_payload : i32 -> f32",
        ]
        return "".join(space + line + "\n" for line in it)

    ir, n = pattern.subn(replace, ir)
    assert n in (1, 2)
    ir, c = re.subn(
        r"(tt.store %\w+, )%best(_u1)?( : !tt.ptr<f32>)",
        lambda m: m[1] + "%witness" + (m[2] or "") + "_score" + m[3],
        ir,
    )
    assert n == c
    return ir
