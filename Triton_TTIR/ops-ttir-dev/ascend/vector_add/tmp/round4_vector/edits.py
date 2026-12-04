"""Ascend vector tiles with their matching candidate-only launch grids."""

import re

VARIANTS = ("v4_compact", "v4_stream64", "v4_stream128", "v4_chunk16k")


def dispatched(n, original_grid):
    if n < 65536:
        return "parent"
    return "v4_compact" if original_grid[0] >= 65535 else "v4_stream64"


def layout(n, variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    cap = 128 if variant == "v4_stream128" else 64
    max_tile = 16384 if variant == "v4_chunk16k" else 8192
    target = max(64, (n + cap - 1) // cap)
    tile = min(max_tile, 1 << (target - 1).bit_length())
    tiles = (n + tile - 1) // tile
    groups = min(cap, tiles) if variant.startswith("v4_stream") else tiles
    return tile, groups, cap


def candidate_grid(op, index, shape, stage, original_grid, variant):
    assert op == "vector_add" and stage == 0
    if variant in ("v4_dispatch", "v4_general", "v4_aligned"):
        variant = dispatched(shape[0], original_grid)
        if variant == "parent":
            return original_grid
    return (layout(shape[0], variant)[1], 1, 1)


def add_tile(tile, block, masked):
    """One contiguous pair of loads and one store from the original FP32 add."""
    lane = f"tensor<{tile}xi32>"
    tensor = f"tensor<{tile}xf32>"
    ptr = f"tensor<{tile}x!tt.ptr<f32>>"
    ir = f"""
      %off = arith.muli {block}, %tile : i32
      %scalar = tt.splat %off : i32 -> {lane}
      %indices = arith.addi %scalar, %lanes : {lane}
"""
    if masked:
        ir += f"""      %length = tt.splat %n_elements : i32 -> {lane}
      %valid = arith.cmpi slt, %indices, %length : {lane}
      %zero = arith.constant dense<0.0> : {tensor}
"""
    for name, arg in [("x", "x_ptr"), ("y", "y_ptr"), ("out", "output_ptr")]:
        ir += f"""      %{name}_base = tt.splat %{arg} : !tt.ptr<f32> -> {ptr}
      %{name}_ptrs = tt.addptr %{name}_base, %indices : {ptr}, {lane}
"""
    load_mask = ", %valid, %zero" if masked else ""
    store_mask = ", %valid" if masked else ""
    return ir + f"""      %x = tt.load %x_ptrs{load_mask} : {ptr}
      %y = tt.load %y_ptrs{load_mask} : {ptr}
      %z = arith.addf %x, %y : {tensor}
      tt.store %out_ptrs, %z{store_mask} : {ptr}
"""


def rewrite(op, index, shape, stage, ir, variant):
    assert op == "vector_add" and stage == 0 and "tt.func public @add_kernel" in ir
    general = variant == "v4_general" or (
        variant == "v4_aligned" and shape[0] % 16 != 0
    )
    if variant in ("v4_dispatch", "v4_general", "v4_aligned"):
        variant = dispatched(shape[0], ((shape[0] + 1023) // 1024, 1, 1))
        if variant == "parent":
            if general:
                return ir.replace(
                    "%n_elements: i32 {tt.divisibility = 16 : i32}", "%n_elements: i32"
                )
            return ir
    tile, _, cap = layout(shape[0], variant)
    # Preserve the pointer ABI. Unlike the archived performance rows, the
    # tail oracle also exercises lengths that are not divisible by 16.
    head, count = re.subn(
        r"%n_elements: i32 \{tt.divisibility = 16 : i32\}", "%n_elements: i32", ir
    )
    assert count == 1
    header_end = head.index("\n", head.index("tt.func public @add_kernel"))
    entry = head[: header_end + 1]
    common = f"""    %tile = arith.constant {tile} : i32
    %zero_i = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %pid = tt.get_program_id x : i32
    %lanes = tt.make_range {{end = {tile} : i32, start = 0 : i32}} : tensor<{tile}xi32>
    %nfull = arith.divsi %n_elements, %tile : i32
"""
    if variant.startswith("v4_stream"):
        body = f"""    %cap = arith.constant {cap} : i32
    %remainder = arith.remsi %n_elements, %tile : i32
    %has_tail = arith.cmpi ne, %remainder, %zero_i : i32
    %flag = arith.extui %has_tail : i1 to i32
    %count = arith.addi %nfull, %flag : i32
    %minus = arith.subi %count, %one : i32
    %quot = arith.divsi %minus, %cap : i32
    %per = arith.addi %quot, %one : i32
    %first = arith.muli %pid, %per : i32
    %end = arith.addi %first, %per : i32
    %stop = arith.minsi %end, %nfull : i32
    scf.for %block = %first to %stop step %one : i32 {{
{add_tile(tile, "%block", False)}    }}
    %from = arith.cmpi sle, %first, %nfull : i32
    %to = arith.cmpi slt, %nfull, %end : i32
    %contains = arith.andi %from, %to : i1
    %emit = arith.andi %has_tail, %contains : i1
    scf.if %emit {{
{add_tile(tile, "%nfull", True)}    }}
"""
    else:
        body = f"""    %full = arith.cmpi slt, %pid, %nfull : i32
    scf.if %full {{
{add_tile(tile, "%pid", False)}    }} else {{
{add_tile(tile, "%pid", True)}    }}
"""
    return entry + common + body + head[head.index("    tt.return") :]
