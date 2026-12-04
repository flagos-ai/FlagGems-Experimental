"""Guarded H100-inspired reductions, preserving the Ascend launch interfaces."""

import math
import re


def token(body, name, new):
    return re.sub(rf"%{name}(?![\w.])", new, body)


def unmask_load(body):
    return re.sub(r"(tt.load %\w+), %\w+, %\w+( :)", r"\1\2", body)


def sum_body(body, shape, stage):
    n = shape[0]
    block = 1 << (math.isqrt(n - 1)).bit_length()
    extent = (n + block - 1) // block if stage else n
    width = (
        1 if extent == 1 else int(re.search(r"tt.make_range \{end = (\d+)", body)[1])
    )
    if extent == 1 and width == 1:
        src, dst = ("%mid", "%out") if stage else ("%inp", "%mid")
        return f"    %copy = tt.load {src} : !tt.ptr<f32>\n    tt.store {dst}, %copy : !tt.ptr<f32>\n"
    return unmask_load(body) if extent % width == 0 else body


def var_body(body, shape):
    n = shape[1]
    if n > 4096:
        assert n % 1024 == 0
        return unmask_load(body)
    width = 1 << (n - 1).bit_length()
    body = body.replace("1024", str(width))
    start = body.index("    %_sum = scf.for ")
    pre = body[:start]
    loads = body[
        body.index("      %cols =", start) : body.index(
            "      %_sum_", body.index(" = tt.load ", start)
        )
    ]
    loads = loads.replace("%off", "%c0_i32")
    mid = body[
        body.index("    %mean = tt.reshape", start) : body.index(
            "    %_acc = scf.for", start
        )
    ]
    variance = body[
        body.index("      %diff =", body.index("    %_acc = scf.for")) : body.index(
            "      %_acc_22 ="
        )
    ]
    tail = body[body.index("    %var = tt.reshape", start) :]
    fast = (
        pre
        + loads
        + token(mid, "_sum", "%x_18")
        + variance
        + token(tail, "_acc", "%_acc_21")
    )
    return unmask_load(fast) if n == width else fast


def online_exp(body):
    match = re.search(
        r"^      %m_new = arith.maxnumf %m, (%\w+) : (tensor<[^>]+>)", body, re.M
    )
    if not match:
        # One tile has no online update. The maximum of FP16 inputs can
        # be reduced at input precision before its use in FP32 subtraction.
        block = re.search(
            r'    (%m) = "tt.reduce"\((%\w+)\)(.*?)^    }\) : \((tensor<[^>]+>)\) -> ([^\n]+)',
            body,
            re.S | re.M,
        )
        if not block:
            return body
        source = re.search(rf"{block[2]} = arith.extf (%\w+) :", body)[1]
        last_type = block[5].split(" loc(")[0]
        if not last_type.endswith("f32") and not last_type.endswith("xf32>"):
            return body
        reduced = (
            block[0]
            .replace('"tt.reduce"(' + block[2] + ")", '"tt.reduce"(' + source + ")")
            .replace("f32", "f16")
            .replace("    %m =", "    %max_half =")
        )
        return (
            body[: block.start()]
            + reduced
            + f"\n    %m = arith.extf %max_half : {last_type.replace('f32', 'f16')} to {last_type}"
            + body[block.end() :]
        )
    inp, ty = match.groups()
    start = body.index("      %z_", body.index("      %all_neg_inf =", match.start()))
    end = body.index(" = arith.select %all_neg_inf", start)
    end = body.rindex("\n", start, end) + 1
    final = re.search(r"%all_neg_inf, (%\w+), (%\w+)", body[end:])
    z, out = final.groups()
    mask = ty.replace("f32", "i1")
    code = f"""      %delta = arith.subf {inp}, %m : {ty}
      %mag = math.absf %delta : {ty}
      %neg = arith.negf %mag : {ty}
      %q = math.exp %neg : {ty}
      %one = arith.constant dense<1.0> : {ty}
      %up = arith.cmpf ogt, {inp}, %m : {ty}
      %scaled = arith.mulf {z}, %q : {ty}
      %up_z = arith.addf %scaled, %one : {ty}
      %down_z = arith.addf {z}, %q : {ty}
      {out} = arith.select %up, %up_z, %down_z : {mask}, {ty}
"""
    return body[:start] + code + body[end:]


def mean_body(body, shape):
    _, n, k = shape
    if "%k_base" not in body:
        return body
    width = int(re.search(r"%k_base = arith.constant (\d+) : i32", body)[1])
    if k % width == 0:
        body = unmask_load(body)
        body = re.sub(r"(tt.store %\w+, %\w+), %k_mask_\d+", r"\1", body)
    # Flatten lanes and unroll four independent reads, preserving FP32 add order.
    start = body.index("    %k_offsets_3 = tt.make_range")
    end = body.index("    %k_mask_15 =", start)
    body = (
        body[:start]
        + f"""    %lanes = tt.make_range {{end = {width} : i32, start = 0 : i32}} : tensor<{width}xi32>
    %base_lanes = tt.splat %k_base_2 : i32 -> tensor<{width}xi32>
    %k_offsets_14 = arith.addi %base_lanes, %lanes : tensor<{width}xi32>
"""
        + body[end:]
    )
    body = body.replace("128x8x", f"{width}x")
    if n % 4 or n < 4:
        return body
    start = body.index("      %offsets = arith.muli")
    end = body.index("      scf.yield", start)
    segment, add = body[start:end].split("      %acc_32 =", 1)
    values = re.findall(r"^      (%\w+) =", segment, re.M)
    tiles, accum = [], []
    for j in range(4):
        names = {v: f"%unroll{j}_{v[1:]}" for v in values}
        off = "%n" if j == 0 else f"%iv{j}"
        if j:
            tiles.append(
                f"      %step{j} = arith.constant {j} : i32\n      {off} = arith.addi %n, %step{j} : i32\n"
            )
        names["%n"] = off
        tiles.append(re.sub(r"%\w+", lambda m: names.get(m[0], m[0]), segment))
        old = "%acc_24" if not j else f"%sum{j-1}"
        accum.append(
            f"      %sum{j} = "
            + add.strip().replace("%acc_24", old).replace("%acc_31", names["%acc_31"])
            + "\n"
        )
    body = body[:start] + "".join(tiles + accum) + token(body[end:], "acc_32", "%sum3")
    return body.replace(
        "    %acc_19 = scf.for",
        "    %four = arith.constant 4 : i32\n    %acc_19 = scf.for",
    ).replace("step %c1_i32 iter_args", "step %four iter_args")


def twopass(body):
    # The two loops scan equal tiles. First reduce lane maxima, then accumulate
    # exp(x - row_max) in FP32, including partial or entirely -inf rows.
    loop = re.search(
        r"^    (%\w+):2 = scf.for (.*?) iter_args\(%m = (%\w+), (%\w+) = (%\w+)\) -> \((tensor<[^>]+>),",
        body,
        re.M,
    )
    result, bounds, neginf, _, zero, ty = loop.groups()
    loads = body[body.index("\n", loop.end()) + 1 : body.index("      %m_new =")]
    inp = re.search(r"      %m_new = arith.maxnumf %m, (%\w+)", body)[1]
    reduction = body.index('    %m_reduced = "tt.reduce"')
    diff = re.search(
        r"    %\w+ = arith.subf " + re.escape(result) + r"#0, (%\w+) :",
        body[reduction:],
    )
    row_max = diff[1]
    zred = re.search(
        r'^    (%\w+) = "tt.reduce"\((%\w+)\)', body[reduction + diff.end() :], re.M
    )
    rest = body[reduction + diff.end() + zred.start() :]
    transform = body[reduction : reduction + diff.start()].replace(
        result + "#0", "%lane_max"
    )
    return (
        body[: loop.start()]
        + f"    %lane_max = scf.for {bounds} iter_args(%max0 = {neginf}) -> ({ty}) : i32 {{\n"
        + loads
        + f"      %max1 = arith.maxnumf %max0, {inp} : {ty}\n      scf.yield %max1 : {ty}\n    }}\n"
        + transform
        + f"    %lane_sum = scf.for {bounds} iter_args(%sum0 = {zero}) -> ({ty}) : i32 {{\n"
        + loads
        + f"      %shift = arith.subf {inp}, {row_max} : {ty}\n      %expo = math.exp %shift : {ty}\n"
        + f"      %sum1 = arith.addf %sum0, %expo : {ty}\n      scf.yield %sum1 : {ty}\n    }}\n"
        + rest.replace('"tt.reduce"(' + zred[2] + ")", '"tt.reduce"(%lane_sum)', 1)
    )


def rewrite(op, index, shape, stage, ir, variant):
    assert variant in (
        "reduce_h100_v1",
        "lse_twopass_v2",
        "lse_dispatch_v3",
        "var_short_v2",
    )
    if variant == "var_short_v2":
        assert op == "var_mean"
        if shape[1] > 4096:
            return ir
    head, body = ir.split("attributes {noinline = false} {\n", 1)
    body, tail = body.split("    tt.return", 1)
    if variant in ("lse_twopass_v2", "lse_dispatch_v3"):
        assert op == "logsumexp"
        if "scf.for" in body:
            # Multi-column streamed blocks incur a second strided tensor read.
            # Keep online accumulation for this entire layout family.
            if variant == "lse_dispatch_v3" and re.search(
                r"%k_offsets_\d+ = tt.make_range", body
            ):
                return ir
            fast = twopass(body)
            return (
                head
                + "attributes {noinline = false} {\n"
                + fast
                + "    tt.return"
                + tail
            )
        if shape[2] == 1:
            fast = online_exp(body)
            return (
                head
                + "attributes {noinline = false} {\n"
                + fast
                + "    tt.return"
                + tail
            )
        width = int(re.search(r"%n_offsets = tt.make_range \{end = (\d+)", body)[1])
        new = 1 << (shape[1] - 1).bit_length()
        if new >= width:
            return ir
        fast = body.replace(f"tensor<{width}x", f"tensor<{new}x").replace(
            f"end = {width} :", f"end = {new} :"
        )
        dims = {"N": shape[1]}
    elif op == "sum":
        n = shape[0]
        block = 1 << math.isqrt(n - 1).bit_length()
        dims = {"mid_size": (n + block - 1) // block} if stage else {"M": n}
        fast = sum_body(body, shape, stage)
    elif op == "var_mean":
        dims = {"N": shape[1]}
        fast = var_body(body, shape)
    elif op == "logsumexp":
        dims = {"N": shape[1], "K": shape[2]}
        fast = online_exp(body)
    elif op == "mean":
        dims = {"N": shape[1], "K": shape[2]}
        fast = mean_body(body, shape)
    else:
        raise KeyError(op)
    fast = re.sub(r"%(\d+)(?![\w.])", r"%vfast\1", fast)
    conditions = []
    setup = []
    for name, val in dims.items():
        if not re.search(rf"%{name}: i32\b", head):
            continue
        key = f"%spec_{name}"
        setup += [
            f"    {key} = arith.constant {val} : i32",
            f"    %eq_{name} = arith.cmpi eq, %{name}, {key} : i32",
        ]
        conditions.append(f"%eq_{name}")
        fast = token(fast, name, key)
    if conditions:
        guard = conditions[0]
        if len(conditions) > 1:
            setup.append(f"    %in_shape = arith.andi {guard}, {conditions[1]} : i1")
            guard = "%in_shape"
        fast = (
            "\n".join(setup)
            + f"\n    scf.if {guard} {{\n"
            + fast
            + "    } else {\n"
            + body
            + "    }\n"
        )
    return head + "attributes {noinline = false} {\n" + fast + "    tt.return" + tail
