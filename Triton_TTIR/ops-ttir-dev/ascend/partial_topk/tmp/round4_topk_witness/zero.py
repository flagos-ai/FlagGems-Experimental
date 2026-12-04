"""Use the original stable selector and recover the exact selected zero on demand."""

import re


def rewrite(op, index, shape, stage, ir, variant):
    assert op == "partial_topk" and variant == "zero_witness"
    _, n, k = shape
    base = re.search(r"(%\w+) = tt.addptr %X, %\w+ : !tt.ptr<f32>, i32", ir)[1]
    if stage:
        ibase = re.search(r"(%\w+) = tt.addptr %I, %\w+ : !tt.ptr<i32>, i32", ir)[1]
    pattern = re.compile(
        r"^( +)tt.store (%\w+), (%best(?:_u1)?) : !tt.ptr<f32>[^\n]*", re.M
    )

    def subst(m):
        ident = re.search(r"tt.store %\w+, (%\w+) : !tt.ptr<i32>", ir[m.end() :])[1]
        ws, out, val = m.groups()
        v = "%zw" + ("1" if val.endswith("u1") else "0")
        ops = [
            f"{v}_mask = arith.constant 2147483647 : i32",
            f"{v}_zero = arith.constant 0 : i32",
            f"{v}_bits = tt.bitcast {val} : f32 -> i32",
            f"{v}_abs = arith.andi {v}_bits, {v}_mask : i32",
            f"{v}_iszero = arith.cmpi eq, {v}_abs, {v}_zero : i32",
            f"{v}_out = scf.if {v}_iszero -> (f32) {{",
        ]
        if stage:
            ops.extend(
                [
                    f"{v}_chunkbits = arith.constant 10 : i32",
                    f"{v}_len = arith.constant {k} : i32",
                    f"{v}_one = arith.constant 1 : i32",
                    f"{v}_chunk = arith.shrui {ident}, {v}_chunkbits : i32",
                    f"{v}_off = arith.muli {v}_chunk, {v}_len : i32",
                    f"{v}_ids = tt.addptr {ibase}, {v}_off : !tt.ptr<i32>, i32",
                    f"{v}_vals = tt.addptr {base}, {v}_off : !tt.ptr<f32>, i32",
                    f"{v}_winner = scf.for %rank = {v}_zero to {v}_len step {v}_one "
                    f"iter_args(%previous = {v}_zero) -> (i32) : i32 {{",
                    f"  %idptr = tt.addptr {v}_ids, %rank : !tt.ptr<i32>, i32",
                    "  %idval = tt.load %idptr : !tt.ptr<i32>",
                    f"  %chosen = arith.cmpi eq, %idval, {ident} : i32",
                    "  %pos = arith.select %chosen, %rank, %previous : i32",
                    "  scf.yield %pos : i32",
                    "}",
                    f"{v}_ptr = tt.addptr {v}_vals, {v}_winner : !tt.ptr<f32>, i32",
                ]
            )
        else:
            ops.append(f"{v}_ptr = tt.addptr {base}, {ident} : !tt.ptr<f32>, i32")
        ops.extend(
            [
                f"{v}_raw = tt.load {v}_ptr : !tt.ptr<f32>",
                f"scf.yield {v}_raw : f32",
                "} else {",
                f"scf.yield {val} : f32",
                "}",
                f"tt.store {out}, {v}_out : !tt.ptr<f32>",
            ]
        )
        return "\n".join(ws + line for line in ops)

    result, count = pattern.subn(subst, ir)
    assert count in (1, 2)
    return result
