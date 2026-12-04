"""Compute several complete dX rows per program and share the W tile across them."""


def layout(n, variant):
    assert variant in ("dx_rows4", "dx_rows4_v2", "dx_rows8_v2", "dx_batch_v3")
    if variant == "dx_batch_v3":
        return (
            (8, 1024)
            if n <= 1024
            else (4, min(1 << (n - 1).bit_length(), 2048 if n <= 2048 else 1024))
        )
    g = 4 if variant.startswith("dx_rows4") else 8
    tile = min(1 << (n - 1).bit_length(), 2048 if g == 4 else 1024)
    return g, tile


def candidate_grid(op, index, shape, stage, original_grid, variant):
    m, n = shape
    g, _ = layout(n, variant)
    return (1, m // g, 1) if m % g == 0 and m > g else (m, 1, 1)


def batch(n, variant):
    g, k = layout(n, variant)
    v = f"tensor<{g}x{k}xf32>"
    i = f"tensor<{g}x{k}xi32>"
    h = f"tensor<{g}x{k}xf16>"
    hptr = f"tensor<{g}x{k}x!tt.ptr<f16>>"
    col = f"tensor<{k}xi32>"
    row = f"tensor<{g}xi32>"
    fr = f"tensor<{g}xf32>"

    def broadcast(name, src, dtype, axis):
        base = g if axis == 1 else k
        extra = f"{g}x1" if axis == 1 else f"1x{k}"
        return (
            f"      %{name}_e = tt.expand_dims %{src} {{axis = {axis} : i32}} : "
            f"tensor<{base}x{dtype}> -> tensor<{extra}x{dtype}>\n"
            f"      %{name} = tt.broadcast %{name}_e : tensor<{extra}x{dtype}> -> tensor<{g}x{k}x{dtype}>\n"
        )

    def scalar_stat(name, arg):
        ptr = f"tensor<{g}x!tt.ptr<f32>>"
        return (
            f"    %{name}p = tt.splat %{arg} : !tt.ptr<f32> -> {ptr}\n"
            f"    %{name}a = tt.addptr %{name}p, %rows : {ptr}, {row}\n"
            f"    %{name}v = tt.load %{name}a : {ptr}\n"
            + broadcast(name, name + "v", "f32", 1)
        )

    prefix = f"""    %g = arith.constant {g} : i32
    %k = arith.constant {k} : i32
    %z = arith.constant 0 : i32
    %zeros = arith.constant dense<0.0> : {v}
    %hzero = arith.constant dense<0.0> : {h}
    %wzero = arith.constant dense<0.0> : tensor<{k}xf16>
    %rs = tt.make_range {{start = 0 : i32, end = {g} : i32}} : {row}
    %cs = tt.make_range {{start = 0 : i32, end = {k} : i32}} : {col}
    %block = tt.get_program_id y : i32
    %base = arith.muli %block, %g : i32
    %br = tt.splat %base : i32 -> {row}
    %rows = arith.addi %rs, %br : {row}
    %stride_v = tt.splat %stride : i32 -> {row}
    %rowoff = arith.muli %rows, %stride_v : {row}
"""
    prefix += (
        broadcast("roff", "rowoff", "i32", 1)
        + scalar_stat("mu", "Mean")
        + scalar_stat("inv", "Rstd")
    )
    reads = f"""      %offv = tt.splat %off : i32 -> {col}
      %cols = arith.addi %cs, %offv : {col}
"""
    reads += broadcast("coff", "cols", "i32", 0)
    reads += f"      %addr = arith.addi %roff, %coff : {i}\n"
    masked = n % k != 0
    if masked:
        reads += (
            f"      %nv = tt.splat %specialized_n : i32 -> {col}\n      %ok = arith.cmpi slt, %cols, %nv : {col}\n"
            + broadcast("valid", "ok", "i1", 0)
        )
    for label, arg in [("x", "X"), ("dy", "DY")]:
        reads += (
            f"      %{label}p = tt.splat %{arg} : !tt.ptr<f16> -> {hptr}\n"
            f"      %{label}a = tt.addptr %{label}p, %addr : {hptr}, {i}\n"
            f"      %{label}h = tt.load %{label}a"
            + (", %valid, %hzero" if masked else "")
            + f" : {hptr}\n"
            f"      %{label} = arith.extf %{label}h : {h} to {v}\n"
        )
    wp = f"tensor<{k}x!tt.ptr<f16>>"
    reads += (
        f"      %wp = tt.splat %W : !tt.ptr<f16> -> {wp}\n"
        f"      %wa = tt.addptr %wp, %cols : {wp}, {col}\n"
        f"      %wh = tt.load %wa" + (", %ok, %wzero" if masked else "") + f" : {wp}\n"
        f"      %wc = arith.extf %wh : tensor<{k}xf16> to tensor<{k}xf32>\n"
    )
    reads += (
        broadcast("w", "wc", "f32", 0) + f"      %center = arith.subf %x, %mu : {v}\n"
        f"      %xh = arith.mulf %center, %inv : {v}\n      %wd = arith.mulf %w, %dy : {v}\n"
    )
    single = n <= k
    if single:
        body = (
            "    %off = arith.constant 0 : i32\n"
            + reads
            + f"      %prod = arith.mulf %xh, %wd : {v}\n"
        )
    else:
        body = (
            f"    %lane:2 = scf.for %off = %z to %specialized_n step %k "
            f"iter_args(%a = %zeros, %b = %zeros) -> ({v}, {v}) : i32 {{\n"
            + reads
            + f"      %prod = arith.mulf %xh, %wd : {v}\n"
            f"      %aa = arith.addf %a, %prod : {v}\n      %bb = arith.addf %b, %wd : {v}\n"
            f"      scf.yield %aa, %bb : {v}, {v}\n    }}\n"
        )
    for name, src in [
        ("beta", "%prod" if single else "%lane#0"),
        ("alpha", "%wd" if single else "%lane#1"),
    ]:
        body += (
            f'    %{name}_sum = "tt.reduce"({src}) <{{axis = 1 : i32}}> ({{\n'
            "    ^bb0(%lhs: f32, %rhs: f32):\n"
            f"      %plus = arith.addf %lhs, %rhs : f32\n      tt.reduce.return %plus : f32\n"
            f"    }}) : ({v}) -> {fr}\n"
            f"    %{name}_n = arith.constant dense<{float(n):.1f}> : {fr}\n"
            f"    %{name}_v = arith.divf %{name}_sum, %{name}_n : {fr}\n"
        ) + broadcast(name, name + "_v", "f32", 1)
    if not single:
        body += "    scf.for %off = %z to %specialized_n step %k : i32 {\n" + reads
    body += (
        f"      %t1 = arith.mulf %xh, %beta : {v}\n"
        f"      %t2 = arith.addf %t1, %alpha : {v}\n      %t3 = arith.subf %wd, %t2 : {v}\n"
        f"      %out = arith.mulf %t3, %inv : {v}\n      %out_h = arith.truncf %out : {v} to {h}\n"
        f"      %dstp = tt.splat %DX : !tt.ptr<f16> -> {hptr}\n      %dst = tt.addptr %dstp, %addr : {hptr}, {i}\n"
        f"      tt.store %dst, %out_h" + (", %valid" if masked else "") + f" : {hptr}\n"
    )
    code = prefix + body + ("" if single else "    }\n")
    if variant != "dx_rows4":
        code = code.replace("%xh = arith.mulf", "%xhat_full = arith.mulf").replace(
            "arith.mulf %xh,", "arith.mulf %xhat_full,"
        )
    return code


def rewrite(op, index, shape, stage, ir, variant):
    assert op == "layer_norm_backward_dx" and stage == 0
    loc = ir.index("    %matches_n")
    end = ir.index("    tt.return", loc)
    # Compact y grid for aligned row groups; ordinary x launch retains the parent.
    return (
        ir[:loc]
        + "    %ny = tt.get_num_programs y : i32\n    %one = arith.constant 1 : i32\n"
        + "    %batching = arith.cmpi sgt, %ny, %one : i32\n    scf.if %batching {\n"
        + batch(shape[1], variant)
        + "    } else {\n"
        + ir[loc:end]
        + "    }\n"
        + ir[end:]
    )
