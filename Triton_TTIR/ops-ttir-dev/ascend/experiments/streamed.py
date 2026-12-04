"""TTIR-only bounded-column rewrites based on FlagGems Ascend's row reduction loops."""

import re

from rewrites import use


def between(ir, a, b):
    return ir[ir.index(a) : ir.index(b, ir.index(a))]


def tile_inputs(ir, begin, end, idx, width):
    text = between(ir, "    " + begin, "    " + end)
    # Keep the original mask and add the loop's column offset to every vector of lanes.
    return (
        f"      %base_col = tt.splat %off : i32 -> tensor<{width}xi32>\n"
        f"      %column = arith.addi %lane, %base_col : tensor<{width}xi32>\n"
        + use(text, idx, "%column")
    )


def streamed(ir, op, n, tile=1024):
    idx = "%cols" if op == "layer_norm_backward_dx" else "%col"
    old = re.search(r"tt.make_range \{end = (\d+) : i32", ir)[1]
    ir = ir.replace(f"tensor<{old}x", f"tensor<{tile}x").replace(
        "end = " + old + " : i32", "end = " + str(tile) + " : i32"
    )
    prefix = ir[: ir.index("    " + idx + " = tt.make_range")]
    prefix += (
        f"    %step_col = arith.constant {tile} : i32\n"
        "    %zero_col = arith.constant 0 : i32\n    %zero_f = arith.constant 0.0 : f32\n"
    )
    prefix += f"    %lane = tt.make_range {{end = {tile} : i32, start = 0 : i32}} : tensor<{tile}xi32>\n"
    suffix = ir[ir.index("    tt.return") :]
    if op == "layer_norm_backward_dx":
        # Compute the two row statistics over tiles, then reload X, DY, W to write dX.
        body = tile_inputs(ir, "%mask =", "%c1_22 =", idx, tile)
        red1 = between(ir, "    %c1_22 =", "    %c1_23 =")
        red2 = between(ir, "    %c2 =", "    %c2_25 =")
        stats = (
            "    %row_sum:2 = scf.for %off = %zero_col to %N step %step_col "
            "iter_args(%acc1 = %zero_f, %acc2 = %zero_f) -> (f32, f32) {\n"
            + body
            + red1
            + red2
            + "      %s1 = arith.addf %acc1, %c1_22 : f32\n      %s2 = arith.addf %acc2, %c2 : f32\n"
            "      scf.yield %s1, %s2 : f32, f32\n    }\n"
        )
        scale = between(ir, "    %c1_23 =", "    %c2 =") + between(
            ir, "    %c2_25 =", "    %dx ="
        )
        scale = use(use(scale, "%c1_22", "%row_sum#0"), "%c2", "%row_sum#1")
        loop = (
            "    scf.for %off = %zero_col to %N step %step_col {\n"
            + body
            + use(between(ir, "    %dx =", "    tt.return"), idx, "%column")
            + "    }\n"
        )
        return prefix + stats + scale + loop + suffix
    # First pass computes the sum of squares and the maximum of |z*w|.
    # The positive row rsqrt factors out of the maximum; the output pass keeps
    # the FP32 residual and the original precise division and rounding code.
    end = f"%c{n}_i32"
    assert end + " = arith.constant" in prefix
    body = tile_inputs(ir, "%mask_10 =", "%ss =", idx, tile)
    # The %mask dense upper bound is a constant in the prefix.
    r1 = between(ir, "    %ss =", "    %rho_24 =")
    r2 = between(ir, "    %amax =", "    %scale_29 =").replace(
        "math.absf %y_27", "math.absf %u"
    )
    stats = (
        f"    %row_sum:2 = scf.for %off = %zero_col to {end} step %step_col "
        "iter_args(%acc = %zero_f, %mx = %zero_f) -> (f32, f32) {\n"
        + body
        + r1
        + r2
        + "      %ssum = arith.addf %acc, %ss_23 : f32\n      %mmax = arith.maxnumf %mx, %amax_28 : f32\n"
        "      scf.yield %ssum, %mmax : f32, f32\n    }\n"
    )
    rho = use(between(ir, "    %rho_24 =", "    %y ="), "%ss_23", "%row_sum#0")
    scale = use(
        between(ir, "    %scale_29 =", "    %q_32 ="), "%amax_28", "%scaled_max"
    )
    scale = rho + "    %scaled_max = arith.mulf %row_sum#1, %rho_26 : f32\n" + scale
    emit = between(ir, "    %y =", "    %amax =") + between(
        ir, "    %q_32 =", "    %6 = tt.addptr %S"
    )
    loop = (
        f"    scf.for %off = %zero_col to {end} step %step_col {{\n"
        + body
        + use(emit, idx, "%column")
        + "    }\n"
    )
    return (
        prefix
        + stats
        + scale
        + loop
        + between(ir, "    %6 = tt.addptr %S", "    tt.return")
        + suffix
    )


def vector_statistics(ir, op, n, tile=1024):
    """Accumulate independent lanes across column tiles and reduce each vector once."""
    ir = streamed(ir, op, n, tile)
    start = ir.index("    %row_sum:2 =")
    stop = ir.index("\n    }", ir.index("      scf.yield", start)) + len("\n    }")
    vector = f"tensor<{tile}xf32>"
    head = ir[start : ir.index("\n", start)]
    head = head.replace("row_sum:2", "lane_stats:2").replace("%zero_f", "%zero_lanes")
    head = head.replace("-> (f32, f32) {", f"-> ({vector}, {vector}) : i32 {{")
    head = f"    %zero_lanes = arith.constant dense<0.0> : {vector}\n" + head
    loop = ir[ir.index("\n", start) : stop]
    first = "%c1_22" if op == "layer_norm_backward_dx" else "%ss_23"
    second = "%c2" if op == "layer_norm_backward_dx" else "%amax_28"
    reductions = []
    for result, source, index in [
        (first, "%c1" if op == "layer_norm_backward_dx" else "%ss", 0),
        (second, "%wdy_21" if op == "layer_norm_backward_dx" else "%amax", 1),
    ]:
        begin = loop.index("    " + result + ' = "tt.reduce"')
        end = loop.index("\n", loop.index("}) :", begin))
        red = loop[begin:end]
        reductions.append(
            red.replace(f'"tt.reduce"({source})', f'"tt.reduce"(%lane_stats#{index})')
        )
        loop = loop[:begin] + loop[end:]
    if op == "layer_norm_backward_dx":
        loop = loop.replace("%acc1, %c1_22 : f32", f"%acc1, %c1 : {vector}")
        loop = loop.replace("%acc2, %c2 : f32", f"%acc2, %wdy_21 : {vector}")
    else:
        loop = loop.replace("%acc, %ss_23 : f32", f"%acc, %ss : {vector}")
        loop = loop.replace("%mx, %amax_28 : f32", f"%mx, %amax : {vector}")
    loop = loop.replace(": f32, f32\n", f": {vector}, {vector}\n")
    rest = ir[stop:].replace("%row_sum#0", first).replace("%row_sum#1", second)
    return (
        ir[:start]
        + head
        + loop
        + "\n"
        + "\n".join(reductions)
        + rest.replace("step %step_col {", "step %step_col : i32 {")
    )


def unrolled_statistics(ir, op, n, tile=1024):
    """Specialize the statistics pass to a frozen row width, keeping stores tiled."""
    ir = streamed(ir, op, n, tile)
    left = ir.index("    %row_sum:2 = scf.for")
    first = ir.index("\n", left) + 1
    last = ir.index("      scf.yield", first)
    after = ir.index("\n    }", last) + len("\n    }")
    body = ir[first:last]
    # Name each SSA value, including the reducer region's local block arguments.
    local = set(re.findall(r"^\s*(%\w+) =", body, re.M))
    local.update(re.findall(r"(%\w+): f32 loc", body))
    acc = ["%zero_f", "%zero_f"]
    accumulators = (
        ("%acc1", "%acc2") if op == "layer_norm_backward_dx" else ("%acc", "%mx")
    )
    outputs = ("%s1", "%s2") if op == "layer_norm_backward_dx" else ("%ssum", "%mmax")
    tiles = []
    for off in range(0, n, tile):
        renames = {k: f"%tile{off}_{k[1:]}" for k in local}
        renames.update(zip(accumulators, acc))
        renames["%off"] = f"%start_{off}"
        tiles.append(f"    %start_{off} = arith.constant {off} : i32\n")
        tiles.append(re.sub(r"%\w+", lambda m: renames.get(m[0], m[0]), body))
        acc = [renames[k] for k in outputs]
    suffix = ir[after:].replace("%row_sum#0", acc[0]).replace("%row_sum#1", acc[1])
    return (
        ir[:left]
        + "".join(tiles)
        + suffix.replace("step %step_col {", "step %step_col : i32 {")
    )
