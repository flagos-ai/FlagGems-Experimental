"""Directly select the first K lanes tied for the maximum, then use certified prefix sorting."""

from .edits import sorted_prefix


def tie_fast(ir, shape):
    v1 = sorted_prefix(ir, shape)
    start = v1.index("    %rawbits =")
    end = v1.index("    %active = arith.cmpi ne, %chosen")
    fallback = v1[start:end].replace("%chosen = scf.if", "%guarded = scf.if")
    width, k = 1024, shape[-1]
    vi, vf, vb = (f"tensor<{width}x{ty}>" for ty in ("i32", "f32", "i1"))
    qi, qf = (f"tensor<{k}x{ty}>" for ty in ("i32", "f32"))
    # Compare an integer order key so +/-0 tie, and distinct subnormals are kept.
    # Signed negative FP32 bit patterns must reverse their magnitude ordering.
    # Invalid lanes hold -inf and are masked explicitly when counting winners.
    probe = f"""    %tie_bits = tt.bitcast %values : {vf} -> {vi}
    %tie_z = arith.constant dense<0> : {vi}
    %tie_one = arith.constant dense<1> : {vi}
    %tie_mag = arith.andi %tie_bits, %imax : {vi}
    %tie_iszero = arith.cmpi eq, %tie_mag, %tie_z : {vi}
    %tie_normal = arith.select %tie_iszero, %tie_z, %tie_bits : {vb}, {vi}
    %tie_reverse = arith.xori %tie_normal, %imax : {vi}
    %tie_negative = arith.cmpi slt, %tie_normal, %tie_z : {vi}
    %tie_key = arith.select %tie_negative, %tie_reverse, %tie_normal : {vb}, {vi}
    %tie_max = "tt.reduce"(%tie_key) <{{axis = 0 : i32}}> ({{
    ^bb0(%a: i32, %b: i32):
      %max = arith.maxsi %a, %b : i32
      tt.reduce.return %max : i32
    }}) : ({vi}) -> i32
    %tie_wide = tt.splat %tie_max : i32 -> {vi}
    %tie_match = arith.cmpi eq, %tie_key, %tie_wide : {vi}
    %tie_live = arith.andi %tie_match, %valid : {vb}
    %tie_ones = arith.select %tie_live, %tie_one, %tie_z : {vb}, {vi}
    %tie_count = "tt.reduce"(%tie_ones) <{{axis = 0 : i32}}> ({{
    ^bb0(%a: i32, %b: i32):
      %sum = arith.addi %a, %b : i32
      tt.reduce.return %sum : i32
    }}) : ({vi}) -> i32
    %many = arith.cmpi sge, %tie_count, %k : i32
    %chosen = scf.if %many -> ({qi}) {{
      %tie_miss = arith.constant dense<-2048> : {vi}
      %tie_lanes = arith.subi %tie_z, %lanes : {vi}
      %tie_scores = arith.select %tie_live, %tie_lanes, %tie_miss : {vb}, {vi}
      %tie_floats = arith.sitofp %tie_scores : {vi} to {vf}
      %tie_sorted = ascend.sort %tie_floats, 0, true : {vf} -> {vf}
      %tie_winners = tt.gather %tie_sorted[%ranks] {{axis = 0 : i32}} : ({vf}, {qi}) -> {qf}
      %tie_ids = arith.fptosi %tie_winners : {qf} to {qi}
      %tie_forward = arith.subi %zeroes, %tie_ids : {qi}
      scf.yield %tie_forward : {qi}
    }} else {{
"""
    return (
        v1[:start]
        + probe
        + fallback
        + f"      scf.yield %guarded : {qi}\n    }}\n"
        + v1[end:]
    )


def rewrite(op, index, shape, stage, ir, variant):
    assert op == "partial_topk" and variant in ("tie_fast_v2", "tie_repair_v3")
    if stage:
        return ir
    return (
        tie_fast(ir, shape) if variant == "tie_fast_v2" else tie_on_collision(ir, shape)
    )


def candidate_grid(op, index, shape, stage, *, original_grid, variant):
    return original_grid


def tie_on_collision(ir, shape):
    """Keep the prefix-sort certificate as the first branch; handle packed ties on fallback."""
    base = sorted_prefix(ir, shape)
    prior = tie_fast(ir, shape)
    probe = prior[prior.index("    %tie_bits =") : prior.index("    %rawbits =")]
    probe = probe.replace("%chosen = scf.if %many", "%tie_choice = scf.if %many")
    fallback = base.index("    %wins:2 = scf.for", base.index("%chosen = scf.if %fast"))
    end = base.index("    %active = arith.cmpi ne, %chosen", fallback)
    q = f"tensor<{shape[-1]}xi32>"
    close = f"      scf.yield %tie_choice : {q}\n    }}\n"
    return base[:fallback] + probe + base[fallback:end] + close + base[end:]
