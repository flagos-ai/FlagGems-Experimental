"""Direct edits of frozen Ascend TTIR from the H100 ablation archive."""

import re

from .group_rank import grouped


def later_dv(ir):
    # Each query loop has its own dV dot; it reads neither dK nor dK's accumulator.
    pattern = (
        r"^(?P<dv>      %ppT = arith.truncf [^\n]+\n      %dv_\d+ = tt.dot [^\n]+\n)"
        r"(?P<dk>.*?^      %dk_\d+ = tt.dot [^\n]+\n)"
    )
    changed, count = re.subn(pattern, r"\g<dk>\g<dv>", ir, flags=re.M | re.S)
    assert count == ir.count(" = scf.for ") and count > 0
    return changed


def moe_constants(ir, shape):
    tokens, experts = shape
    values = {
        "num_tokens": tokens,
        "num_experts": experts,
        "n_group": 8,
        "topk_group": 4,
        "topk": 8,
        "num_experts_per_group": experts // 8,
        "stride_scores_token": experts,
        "stride_group_scores_token": 8,
        "stride_out_token": 8,
    }
    header, body = ir.split("attributes {noinline = false} {\n", 1)
    scalar_args = re.findall(r"%(\w+): i32", header.split("tt.func public")[1])
    constants = []
    for name in scalar_args:
        value = values[name]
        const = f"%spec_{name}"
        constants.append(f"    {const} = arith.constant {value} : i32\n")
        body = re.sub(rf"%{name}\b", const, body)
    return header + "attributes {noinline = false} {\n" + "".join(constants) + body


def fixed_ids(ir, stage, shape):
    # Valid scores are finite. A full tile, and every merge, has >= K valid
    # entries, so suppressing just the selected score suffices to exclude it.
    _, n, k = shape
    if stage == 0 and 0 < n % 1024 < k:
        return ir
    loop = re.search(r"iter_args\((%\w+) = (%\w+), (%\w+) = (%\w+)\)", ir)
    assert loop
    id_arg, immutable = loop.group(3, 4)
    head, body = ir.split(loop[0])
    updated = re.findall(r"^      (%ids_\w+) = arith.select .*\n", body, re.M)
    assert updated
    body = re.sub(r"^      %ids_\w+ = arith.select .*\n", "", body, flags=re.M)
    for name in [id_arg, *updated]:
        body = re.sub(re.escape(name) + r"\b", immutable, body)
    ir = head + loop[0] + body
    if (stage == 0 and n % 1024 == 0) or (
        stage == 1 and n % 1024 == 0 and n & (n - 1) == 0
    ):
        ir, count = re.subn(r"(tt.load %\w+), %mask_4, %cst(?:_0)? :", r"\1 :", ir)
        assert count == (1 if stage == 0 else 2)
    return ir


def narrow_params(ir, shape):
    # Each 16-wide K iteration fits within a single 128-element group.
    # Load one row of N scales/zeros, broadcast to byte lanes, share both nibbles.
    assert shape[2] % 128 == 0 and "step %c16_i32" in ir
    nmask = re.search(r"(%\w+) = arith.cmpi slt, %packed, %\w+ : tensor<1x16xi32>", ir)[
        1
    ]
    new = [
        "      %group_bits = arith.constant 7 : i32",
        "      %scalar_group = arith.shrui %k0, %group_bits : i32",
        "      %fill = arith.constant dense<0.0> : tensor<1x16xf16>",
    ]
    for tag, ptr, stride in (
        ("scale", "qScale_ptr", "stride_sg"),
        ("zero", "qZeros_ptr", "stride_zg"),
    ):
        new.extend(
            [
                f"      %{tag}_offset = arith.muli %scalar_group, %{stride} : i32",
                f"      %{tag}_base = tt.addptr %{ptr}, %{tag}_offset : !tt.ptr<f16>, i32",
                f"      %{tag}_bases = tt.splat %{tag}_base : !tt.ptr<f16> -> tensor<1x16x!tt.ptr<f16>>",
                f"      %{tag}_ptrs = tt.addptr %{tag}_bases, %packed : tensor<1x16x!tt.ptr<f16>>, tensor<1x16xi32>",
                f"      %{tag}_row = tt.load %{tag}_ptrs, {nmask}, %fill : tensor<1x16x!tt.ptr<f16>>",
                f"      %{tag}_f32 = arith.extf %{tag}_row : tensor<1x16xf16> to tensor<1x16xf32>",
                f"      %{tag}_tile = tt.broadcast %{tag}_f32 : tensor<1x16xf32> -> tensor<8x16xf32>",
            ]
        )
    for tag in ["scale", "zero"]:
        for half in ["low", "high"]:
            result = re.search(rf"(%{tag}_{half}_\d+) = arith.extf ", ir)[1]
            ir = re.sub(re.escape(result) + r"\b", f"%{tag}_tile", ir)
    ir, n = re.subn(
        r"^      %group_low = .*?(?=^      %low = )",
        "\n".join(new) + "\n",
        ir,
        flags=re.M | re.S,
    )
    assert n == 1
    ir, n = re.subn(
        r"^      %group_high = .*?(?=^      %high = )", "", ir, flags=re.M | re.S
    )
    assert n == 1
    return ir


def rewrite(op, index, shape, stage, ir, variant):
    if variant == "h100_moe_groups_v2":
        assert op == "moe_routing"
        ir = grouped(ir, shape[1]) if stage == 1 else ir
        return moe_constants(ir, shape)
    assert variant == "h100_selection_v1"
    if op == "attention_dkdv":
        return later_dv(ir)
    if op == "moe_routing":
        return moe_constants(ir, shape)
    if op == "partial_topk":
        return fixed_ids(ir, stage, shape)
    assert op == "int4_gemm"
    return narrow_params(ir, shape)
