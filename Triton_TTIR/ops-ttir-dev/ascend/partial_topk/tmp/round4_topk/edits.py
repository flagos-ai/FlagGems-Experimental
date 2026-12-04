"""Graft frozen H100 sorted-head TTIR bodies onto the matching Ascend parent ABI."""

import re

from freeze import H100_ROOT

ARCHIVE = H100_ROOT / "partial_topk/tmp/multiround/r6/ir"


def normalize_bits(body):
    # Integer zero test makes both signed zero representations equal as keys,
    # without comparing subnormal FP32 to zero in the device FP pipeline.
    pattern = re.compile(
        r"^(\s*)(%\w+) = arith.cmpf oeq, (%\w+), %\w+ : tensor<(\d+)xf32>[^\n]*\n"
        r"\s*(%\w+) = arith.select \2, %\w+, \3 : tensor<\4xi1>, tensor<\4xf32>[^\n]*\n"
        r"\s*(%\w+) = tt.bitcast \5 : tensor<\4xf32> -> tensor<\4xi32>[^\n]*",
        re.M,
    )

    def encode(m):
        spaces, flag, src, width, _, out = m.groups()
        ity, fty = f"tensor<{width}xi32>", f"tensor<{width}xf32>"
        return "\n".join(
            spaces + line
            for line in [
                f"{flag}_raw = tt.bitcast {src} : {fty} -> {ity}",
                f"{flag}_ones = arith.constant dense<2147483647> : {ity}",
                f"{flag}_zero = arith.constant dense<0> : {ity}",
                f"{flag}_mag = arith.andi {flag}_raw, {flag}_ones : {ity}",
                f"{flag} = arith.cmpi eq, {flag}_mag, {flag}_zero : {ity}",
                f"{out} = arith.select {flag}, {flag}_zero, {flag}_raw : tensor<{width}xi1>, {ity}",
            ]
        )

    sentinel = re.search(r"^    %sentinel_key = [^\n]+\n", body, re.M)
    if sentinel:
        body = sentinel[0] + body.replace(sentinel[0], "")
    result, count = pattern.subn(encode, body)
    assert count > 0
    return result


def emit_source_values(body, stage, k):
    for step in range(k):
        if stage == 0:
            prefix = f"%r2u{step}"
            line = re.search(rf"tt.store {prefix}_\d+, (%\w+) : !tt.ptr<i32>", body)
            winner = line[1]
            read = [
                f"{prefix}_zeroidx = arith.constant 0 : i32",
                f"{prefix}_safe = arith.select {prefix}_r2_finite, {winner}, {prefix}_zeroidx : i32",
                f"{prefix}_src = tt.addptr %values_5, {prefix}_safe : !tt.ptr<f32>, i32",
                f"{prefix}_ninf = arith.constant 0xFF800000 : f32",
                f"{prefix}_orig = tt.load {prefix}_src, {prefix}_r2_finite, {prefix}_ninf : !tt.ptr<f32>",
            ]
            start = f"tt.store {prefix}_4, {prefix}_best : !tt.ptr<f32>"
            end = f"tt.store {prefix}_4, {prefix}_orig : !tt.ptr<f32>"
        else:
            prefix = f"%h{step}"
            cursor = "%izero" if step == 0 else f"%h{step-1}_cursor"
            chunk_width = int(
                re.search(r"%chunkids = tt.make_range \{end = (\d+)", body)[1]
            )
            ity = f"tensor<{chunk_width}xi32>"
            read = [
                f"{prefix}_ten = arith.constant 10 : i32",
                f"{prefix}_winner_chunk = arith.shrui {prefix}_bestid, {prefix}_ten : i32",
                f"{prefix}_winner_vec = tt.splat {prefix}_winner_chunk : i32 -> {ity}",
                f"{prefix}_winning = arith.cmpi eq, %chunkids, {prefix}_winner_vec : {ity}",
                f"{prefix}_pos = arith.select {prefix}_winning, {cursor}, %izero : tensor<{chunk_width}xi1>, {ity}",
                f'{prefix}_rank = "tt.reduce"({prefix}_pos) <{{axis = 0 : i32}}> ({{',
                "^bb0(%cur_l: i32, %cur_r: i32):",
                "%cur_m = arith.maxsi %cur_l, %cur_r : i32",
                "tt.reduce.return %cur_m : i32",
                f"}}) : ({ity}) -> i32",
                f"{prefix}_chunk_base = arith.muli {prefix}_winner_chunk, %k : i32",
                f"{prefix}_idx = arith.addi {prefix}_chunk_base, {prefix}_rank : i32",
                f"{prefix}_src = tt.addptr %xbase, {prefix}_idx : !tt.ptr<f32>, i32",
                f"{prefix}_orig = tt.load {prefix}_src : !tt.ptr<f32>",
            ]
            start = f"tt.store {prefix}_vp, {prefix}_value : !tt.ptr<f32>"
            end = f"tt.store {prefix}_vp, {prefix}_orig : !tt.ptr<f32>"
        assert body.count(start) == 1
        body = body.replace(start, "\n    ".join(read + [end]))
    return body


def rewrite(op, index, shape, stage, ir, variant):
    if variant == "tier_sign_v2":
        from .batch import local
        from .winner import sign_ids

        batch = tier_width(shape)
        return safe_sign(
            local(ir, shape, batch) if stage == 0 and batch > 1 else sign_ids(ir)
        )
    if variant in ("batch4_sign", "batch8_sign"):
        from .batch import local
        from .winner import sign_ids

        return (
            sign_ids(ir)
            if stage
            else local(ir, shape, 4 if variant == "batch4_sign" else 8)
        )
    if variant == "signed_id":
        from .winner import sign_ids

        return sign_ids(ir)
    if variant == "packed_loop":
        from .packed import packed

        return packed(ir, shape, stage)
    if variant in ("heads_loop", "heads_loop_raw"):
        from .loop import heads, return_winner_bits

        return (
            heads(ir, shape)
            if stage
            else (return_winner_bits(ir) if variant == "heads_loop_raw" else ir)
        )
    assert op == "partial_topk" and variant in ("heads32_bits", "heads64_bits")
    m, n, k = shape
    name = (
        "merge_heads_packed_v2"
        if variant == "heads64_bits" or stage == 0
        else "merge_heads"
    )
    ref = ARCHIVE / f"m{m}_n{n}_k{k}" / ("merge" if stage else "local") / f"{name}.ttir"
    donor = ref.read_text()
    anchor = "attributes {noinline = false} {\n"
    body = donor.split(anchor, 1)[1]
    body = body[: re.search(r"^[ \t]*tt.return(?: loc\([^\n]+)?$", body, re.M).start()]
    # Donor loc ids refer to the H100 source tree. Strip debug locations only;
    # the frozen parent retains its own argument locations and module target.
    body = re.sub(r" loc\((?:callsite\([^)]*\)|#[a-zA-Z0-9_]+)\)", "", body)
    body = emit_source_values(normalize_bits(body), stage, k)
    return ir.split(anchor, 1)[0] + anchor + body + "    tt.return\n  }\n}\n"


def candidate_grid(op, index, shape, stage, *, original_grid, variant):
    if stage == 0 and variant == "tier_sign_v2":
        b = tier_width(shape)
        return (original_grid[0], (original_grid[1] + b - 1) // b, original_grid[2])
    if stage == 0 and variant in ("batch4_sign", "batch8_sign"):
        b = 4 if variant == "batch4_sign" else 8
        return (original_grid[0], (original_grid[1] + b - 1) // b, original_grid[2])
    return original_grid


def tier_width(shape):
    m, n, _ = shape
    if m <= 4 or n % 1024:
        return 1
    if n >= 1048576 and m >= 64:
        return 4
    if m >= 64 or (m == 16 and n >= 262144):
        return 8
    return 4


def safe_sign(ir):
    # On this backend shifting an i32 vector of sign bits can be canonicalized
    # as an arithmetic shift; lower an explicit signed comparison to {0, 1}.
    def sub(m):
        indent, name, src, width = m.groups()
        v = f"tensor<{width}xi32>"
        b = f"tensor<{width}xi1>"
        return "\n".join(
            indent + s
            for s in [
                f"{name}_zero = arith.constant dense<0> : {v}",
                f"{name}_one = arith.constant dense<1> : {v}",
                f"{name}_neg = arith.cmpi slt, {src}, {name}_zero : {v}",
                f"{name} = arith.select {name}_neg, {name}_one, {name}_zero : {b}, {v}",
            ]
        )

    out, count = re.subn(
        r"^([ ]*)(%(?:signs|signbits)) = arith.shrui (%raw(?:bits)?), %shift31 : tensor<(\d+)xi32>",
        sub,
        ir,
        flags=re.M,
    )
    assert count == 1
    return out
