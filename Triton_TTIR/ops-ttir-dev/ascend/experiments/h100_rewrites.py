"""Direct H100-inspired edits of the previous Ascend candidate TTIR."""

import re

from rewrites import use


def static_rows(ir, n):
    tile = 2048
    trips = (n + tile - 1) // tile
    start = ir.index("    %_mean = scf.for")
    end = ir.index("    tt.return", start)
    dynamic = ir[start:end]
    pattern = re.compile(
        r"^    (?:%(_mean|_var) = )?scf.for %off = %c0_i32 to %N step %c2048_i32[^\n]*\{\n"
        r"(.*?)^    }[^\n]*\n",
        re.M | re.S,
    )

    def expand(match):
        reduction = match[1]
        body = match[2]
        if reduction:
            (carry,) = re.findall(r"iter_args\((%\w+) = %cst_0\)", match[0])
            (out,) = re.findall(r"scf.yield (%\w+)", body)
            body = body[: body.index("      scf.yield")]
        local = re.findall(r"^      (%\w+) =", body, re.M)
        chunks = []
        previous = "%cst_0"
        for k in range(trips):
            prefix = f"%{reduction or 'store'}_t{k}_"
            names = {v: prefix + v[1:] for v in local}
            names["%off"] = f"%offset{k}"
            if reduction:
                names[carry] = previous
                if k == trips - 1:
                    names[out] = "%" + reduction
                previous = names[out]
            chunks.append(re.sub(r"%\w+", lambda m: names.get(m[0], m[0]), body))
        return "".join(chunks)

    fast, count = pattern.subn(expand, dynamic)
    assert count == 3
    offsets = "".join(
        f"    %offset{k} = arith.constant {tile*k} : i32\n" for k in range(trips)
    )
    guard = (
        f"    %limit = arith.constant {tile*trips} : i32\n"
        "    %fits = arith.cmpi sle, %N, %limit : i32\n    scf.if %fits {\n"
    )
    return (
        ir[:start]
        + offsets
        + guard
        + fast
        + "    } else {\n"
        + dynamic
        + "    }\n"
        + ir[end:]
    )


def fold_dx(ir):
    assert all(
        re.search(r"tt.load %" + ptr + r", %mask_1, %cst :", ir)
        for ptr in ["w_12", "dy_9", "x_6"]
    )
    for before, after in [("%xhat_20", "%xhat_19"), ("%wdy_21", "%wdy")]:
        pattern = rf"^    {before} = arith.select %mask_1, {after}, %cst_0 : [^\n]+\n"
        ir, count = re.subn(pattern, "", ir, flags=re.M)
        assert count in (1, 2)
        ir = use(ir, before, after)
    return ir


def reciprocal_scale(ir):
    # The streamed parent defines scale before its output loop; the uniform
    # reciprocal belongs there too, so every tile reuses it.
    defined = re.search(r"^    %scale_31 = arith.select [^\n]+\n", ir, re.M)
    assert defined and "%cst_6 = arith.constant 1.000000e+00 : f32" in ir
    ir = (
        ir[: defined.end()]
        + "    %inv_scale = arith.divf %cst_6, %scale_31 : f32\n"
        + ir[defined.end() :]
    )
    assert (
        ir.count("tt.splat %scale_31 :")
        == ir.count("tt.precise_divf %y_27, %q_32")
        == 1
    )
    return ir.replace("tt.splat %scale_31 :", "tt.splat %inv_scale :").replace(
        "tt.precise_divf %y_27, %q_32", "arith.mulf %y_27, %q_32"
    )


def candidate(op, parent, n):
    if op == "layer_norm":
        return static_rows(parent, n)
    if op == "layer_norm_backward_dx":
        return fold_dx(parent)
    if op == "norm_quant":
        return reciprocal_scale(parent)
    raise ValueError(op)
