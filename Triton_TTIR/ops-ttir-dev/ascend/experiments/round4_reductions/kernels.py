"""Rebuild reductions directly in TTIR, retaining the parent's Ascend module target."""

import math


def ir(parent, name, params, body):
    target = parent[parent.index("module attributes") :].splitlines()[0]
    header = f"{target}\n  tt.func public @{name}({params}) attributes {{noinline = false}} {{\n"
    return header + body + "    tt.return\n  }\n}\n"


def reduce(result, data, kind, axis, src, dst):
    return f"""    %{result} = "tt.reduce"(%{data}) <{{axis = {axis} : i32}}> ({{
    ^bb0(%a: f32, %b: f32):
      %ab = arith.{kind} %a, %b : f32
      tt.reduce.return %ab : f32
    }}) : ({src}) -> {dst}
"""


def pow2(n):
    return 1 << (n - 1).bit_length()


def sum_fused(parent, n):
    """Compute the archived partial array and final scalar in one program."""
    b = 1 << math.isqrt(n - 1).bit_length()
    tile = pow2(n)
    groups = tile // b
    size = math.ceil(n / b)
    indices = f"tensor<{tile}xi32>"
    vals = f"tensor<{tile}xf32>"
    ptr = f"tensor<{tile}x!tt.ptr<f32>>"
    gindices = f"tensor<{groups}xi32>"
    partials = f"tensor<{groups}xf32>"
    gptr = f"tensor<{groups}x!tt.ptr<f32>>"
    matrix = f"tensor<{groups}x{b}xf32>"
    body = (
        f"""    %idx = tt.make_range {{end = {tile} : i32, start = 0 : i32}} : {indices}
    %p = tt.splat %X : !tt.ptr<f32> -> {ptr}
    %addr = tt.addptr %p, %idx : {ptr}, {indices}
    %n = arith.constant {n} : i32
    %nvec = tt.splat %n : i32 -> {indices}
    %valid = arith.cmpi slt, %idx, %nvec : {indices}
    %zero = arith.constant dense<0.0> : {vals}
    %x = tt.load %addr, %valid, %zero : {ptr}
    %matrix = tt.reshape %x : {vals} -> {matrix}
"""
        + reduce("part", "matrix", "addf", 1, matrix, partials)
        + reduce("total", "part", "addf", 0, partials, "f32")
        + f"""    %g = tt.make_range {{end = {groups} : i32, start = 0 : i32}} : {gindices}
    %size = arith.constant {size} : i32
    %sizes = tt.splat %size : i32 -> {gindices}
    %gvalid = arith.cmpi slt, %g, %sizes : {gindices}
    %pp = tt.splat %Mid : !tt.ptr<f32> -> {gptr}
    %pptr = tt.addptr %pp, %g : {gptr}, {gindices}
    tt.store %pptr, %part, %gvalid : {gptr}
    tt.store %Out, %total : !tt.ptr<f32>
"""
    )
    return ir(
        parent,
        "sum_partials_and_total",
        "%X: !tt.ptr<f32>, %Mid: !tt.ptr<f32>, %Out: !tt.ptr<f32>",
        body,
    )


VAR_ARGS = "%X: !tt.ptr<f32>, %Var: !tt.ptr<f32>, %Mean: !tt.ptr<f32>, %M: i32, %N: i32, %C: i32"


def var_group(parent, m, n):
    width = pow2(n)
    rows = min(16, pow2(m), max(1, 4096 // width))
    ri = f"tensor<{rows}xi32>"
    rf = f"tensor<{rows}xf32>"
    rp = f"tensor<{rows}x!tt.ptr<f32>>"
    ci = f"tensor<{width}xi32>"
    mi = f"tensor<{rows}x{width}xi32>"
    mf = f"tensor<{rows}x{width}xf32>"
    mb = f"tensor<{rows}x{width}xi1>"
    mp = f"tensor<{rows}x{width}x!tt.ptr<f32>>"
    body = (
        f"""    %pid = tt.get_program_id x : i32
    %numrows = arith.constant {rows} : i32
    %r0 = arith.muli %pid, %numrows : i32
    %ridx = tt.make_range {{end = {rows} : i32, start = 0 : i32}} : {ri}
    %rbase = tt.splat %r0 : i32 -> {ri}
    %row = arith.addi %rbase, %ridx : {ri}
    %mvec = tt.splat %M : i32 -> {ri}
    %rmask = arith.cmpi slt, %row, %mvec : {ri}
    %stride = tt.splat %N : i32 -> {ri}
    %rofs = arith.muli %row, %stride : {ri}
    %col = tt.make_range {{end = {width} : i32, start = 0 : i32}} : {ci}
    %nvec = tt.splat %N : i32 -> {ci}
    %cmask = arith.cmpi slt, %col, %nvec : {ci}
    %rr = tt.expand_dims %rofs {{axis=1 : i32}} : {ri} -> tensor<{rows}x1xi32>
    %cc = tt.expand_dims %col {{axis=0 : i32}} : {ci} -> tensor<1x{width}xi32>
    %rfull = tt.broadcast %rr : tensor<{rows}x1xi32> -> {mi}
    %cfull = tt.broadcast %cc : tensor<1x{width}xi32> -> {mi}
    %ofs = arith.addi %rfull, %cfull : {mi}
    %mptr = tt.splat %X : !tt.ptr<f32> -> {mp}
    %xptr = tt.addptr %mptr, %ofs : {mp}, {mi}
    %rm = tt.expand_dims %rmask {{axis=1 : i32}} : tensor<{rows}xi1> -> tensor<{rows}x1xi1>
    %cm = tt.expand_dims %cmask {{axis=0 : i32}} : tensor<{width}xi1> -> tensor<1x{width}xi1>
    %rmfull = tt.broadcast %rm : tensor<{rows}x1xi1> -> {mb}
    %cmfull = tt.broadcast %cm : tensor<1x{width}xi1> -> {mb}
    %valid = arith.andi %rmfull, %cmfull : {mb}
    %zero = arith.constant dense<0.0> : {mf}
    %x = tt.load %xptr, %valid, %zero : {mp}
"""
        + reduce("sum", "x", "addf", 1, mf, rf)
        + f"""    %fn = arith.sitofp %N : i32 to f32
    %dn = tt.splat %fn : f32 -> {rf}
    %mu = arith.divf %sum, %dn : {rf}
    %mu2 = tt.expand_dims %mu {{axis=1 : i32}} : {rf} -> tensor<{rows}x1xf32>
    %muvec = tt.broadcast %mu2 : tensor<{rows}x1xf32> -> {mf}
    %diff = arith.subf %x, %muvec : {mf}
    %d = arith.select %valid, %diff, %zero : {mb}, {mf}
    %d2 = arith.mulf %d, %d : {mf}
"""
        + reduce("ss", "d2", "addf", 1, mf, rf)
        + f"""    %divi = arith.subi %N, %C : i32
    %divf = arith.sitofp %divi : i32 to f32
    %dd = tt.splat %divf : f32 -> {rf}
    %var = arith.divf %ss, %dd : {rf}
    %mup = tt.splat %Mean : !tt.ptr<f32> -> {rp}
    %varp = tt.splat %Var : !tt.ptr<f32> -> {rp}
    %meanout = tt.addptr %mup, %row : {rp}, {ri}
    %varout = tt.addptr %varp, %row : {rp}, {ri}
    tt.store %meanout, %mu, %rmask : {rp}
    tt.store %varout, %var, %rmask : {rp}
"""
    )
    return ir(parent, "var_mean_rows", VAR_ARGS, body), math.ceil(m / rows)


def var_chan(parent, tile=2048):
    vi = f"tensor<{tile}xi32>"
    vf = f"tensor<{tile}xf32>"
    pv = f"tensor<{tile}x!tt.ptr<f32>>"
    body = (
        f"""    %p = tt.get_program_id x : i32
    %ci = arith.constant 0 : i32
    %tile = arith.constant {tile} : i32
    %zero = arith.constant 0.0 : f32
    %zeros = arith.constant dense<0.0> : {vf}
    %lane = tt.make_range {{end = {tile} : i32, start = 0 : i32}} : {vi}
    %row = arith.muli %p, %N : i32
    %base = tt.addptr %X, %row : !tt.ptr<f32>, i32
    %ptr = tt.splat %base : !tt.ptr<f32> -> {pv}
    %nvec = tt.splat %N : i32 -> {vi}
    %mom:2 = scf.for %off = %ci to %N step %tile iter_args(%ma = %zero, %va = %zero) -> (f32, f32) : i32 {{
      %begin = tt.splat %off : i32 -> {vi}
      %cols = arith.addi %begin, %lane : {vi}
      %valid = arith.cmpi slt, %cols, %nvec : {vi}
      %xptr = tt.addptr %ptr, %cols : {pv}, {vi}
      %x = tt.load %xptr, %valid, %zeros : {pv}
      %rem = arith.subi %N, %off : i32
      %cnt = arith.minsi %rem, %tile : i32
      %fb = arith.sitofp %cnt : i32 to f32
"""
        + reduce("sum", "x", "addf", 0, vf, "f32")
        + f"""      %mb = arith.divf %sum, %fb : f32
      %meanvec = tt.splat %mb : f32 -> {vf}
      %unmasked = arith.subf %x, %meanvec : {vf}
      %d = arith.select %valid, %unmasked, %zeros : tensor<{tile}xi1>, {vf}
      %d2 = arith.mulf %d, %d : {vf}
"""
        + reduce("vb", "d2", "addf", 0, vf, "f32")
        + """      %count = arith.addi %off, %cnt : i32
      %total = arith.sitofp %count : i32 to f32
      %fa = arith.sitofp %off : i32 to f32
      %ratio = arith.divf %fb, %total : f32
      %delta = arith.subf %mb, %ma : f32
      %update = arith.mulf %delta, %ratio : f32
      %mc = arith.addf %ma, %update : f32
      %cross0 = arith.mulf %fa, %ratio : f32
      %sq = arith.mulf %delta, %delta : f32
      %cross = arith.mulf %sq, %cross0 : f32
      %sumv = arith.addf %va, %vb : f32
      %vc = arith.addf %sumv, %cross : f32
      scf.yield %mc, %vc : f32,f32
    }
    %denom = arith.subi %N, %C : i32
    %df = arith.sitofp %denom : i32 to f32
    %v = arith.divf %mom#1, %df : f32
    %mp = tt.addptr %Mean, %p : !tt.ptr<f32>, i32
    %vp = tt.addptr %Var, %p : !tt.ptr<f32>, i32
    tt.store %mp, %mom#0 : !tt.ptr<f32>
    tt.store %vp, %v : !tt.ptr<f32>
"""
    )
    return ir(parent, "var_mean_chan", VAR_ARGS, body)


def rewrite(op, index, shape, stage, parent, variant):
    assert (
        op == "var_mean" and stage == 0 and variant in ("rows_chan_v1", "rows_group_v2")
    )
    m, n = shape
    if variant == "rows_group_v2" and (m == 1 or pow2(n) >= 4096):
        return parent
    return var_group(parent, m, n)[0] if n <= 4096 else var_chan(parent)


def candidate_grid(op, index, shape, stage, original_grid, variant):
    m, n = shape
    if n > 4096:
        return original_grid
    rows = min(16, pow2(m), max(1, 4096 // pow2(n)))
    return (math.ceil(m / rows), 1, 1)
