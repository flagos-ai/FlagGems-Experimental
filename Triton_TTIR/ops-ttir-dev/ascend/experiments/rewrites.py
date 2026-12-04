"""Round 1 direct textual edits of the immutable, post-frontend Ascend TTIR."""

import re

SSA = r"%[A-Za-z0-9_]+"


def use(ir, old, new):
    return re.sub(re.escape(old) + r"(?![\w.])", lambda _: new, ir)


def narrow(ir):
    header = next(x for x in ir.splitlines() if "tt.func public" in x)
    if "i64" in header:
        return ir
    ir = ir.replace("i64", "i32")
    cast = re.compile(
        r"^( +)("
        + SSA
        + r") = arith\.(?:extsi|extui|trunci) ("
        + SSA
        + r") : ([^\n]+?) to (\S+)(?: loc\([^\n]+)?$",
        re.M,
    )
    for m in list(cast.finditer(ir)):
        if m[4] == m[5]:
            ir = ir.replace(m[0] + "\n", "")
            ir = use(ir, m[2], m[3])
    return ir


def unroll_select(ir):
    # The frozen local and merge loops start at zero and have constant even K.
    pat = (
        r"^(    )("
        + SSA
        + r"):\d+ = scf.for ("
        + SSA
        + r") = %c0_i32 to %c(8|16)_i32 step %c1_i32 iter_args\(([^\n]+?)\) -> [^\n]+\{\n"
        r"([\s\S]*?)^      scf.yield (.*?) : ([^\n]+)\n    }"
    )
    m = re.search(pat, ir, re.M)
    if not m:
        return ir
    args = re.findall(r"(" + SSA + r") = " + SSA, m[5])
    yields = m[7].split(", ")
    assert len(args) == len(yields) == 2
    body = m[6]
    # Rename every locally defined SSA value, including region block arguments.
    locals_ = set(re.findall(r"^\s*(" + SSA + r")\s*=", body, re.M))
    locals_.update(re.findall(r"(" + SSA + r"): [if]\d+ loc", body))
    sub = {x: x + "_u1" for x in locals_}
    sub.update(dict(zip(args, yields)))
    sub[m[3]] = "%unroll_iv"
    body2 = re.sub(SSA, lambda t: sub.get(t[0], t[0]), body)
    term = m[0][m[0].rindex("      scf.yield ") :]
    term2 = re.sub(SSA, lambda t: sub.get(t[0], t[0]), term)
    head = m[0].split("\n", 1)[0].replace("step %c1_i32", "step %unroll_step")
    return (
        ir[: m.start()]
        + "    %unroll_step = arith.constant 2 : i32\n"
        + head
        + "\n"
        + body
        + "      %unroll_iv = arith.addi "
        + m[3]
        + ", %c1_i32 : i32\n"
        + body2
        + term2
        + ir[m.end() :]
    )


def rewrite(op, ir):
    if op in ("mean", "var_mean", "logsumexp", "sum", "attention_dkdv"):
        return narrow(ir)
    if op == "layer_norm":
        return ir.replace("8192", "2048") if "step %c8192_i32" in ir else ir
    if op == "layer_norm_backward_dx":
        div = re.compile(
            r"^(    )(" + SSA + r") = arith.divf (" + SSA + r"), (" + SSA + r") : f32",
            re.M,
        )
        ms = list(div.finditer(ir))
        if len(ms) != 2 or ms[0][4] != ms[1][4]:
            return ir
        ir = div.sub(
            lambda m: f"    {m[2]} = arith.mulf {m[3]}, %shared_inv_n : f32", ir
        )
        return ir.replace(
            "    " + ms[0][2] + " =",
            f"    %one_inv = arith.constant 1.0 : f32\n    %shared_inv_n = arith.divf %one_inv, {ms[0][4]} : f32\n    "
            + ms[0][2]
            + " =",
            1,
        )
    if op in ("int4_gemm", "mm", "moe_routing"):
        # All uses matched below are integer index arithmetic on positive dimensions
        # and nonnegative pid/tile offsets in the frozen matrix.
        return ir.replace("arith.divsi ", "arith.divui ").replace(
            "arith.remsi ", "arith.remui "
        )
    if op == "partial_topk":
        return unroll_select(ir)
    if op == "norm_quant":
        # rho > 0 on finite validated inputs. max(abs(u*rho)) = max(abs(u))*rho.
        y = re.search(
            r"    (" + SSA + r") = arith.mulf %u, (" + SSA + r") : tensor", ir
        )
        rho = re.search(r"    (" + SSA + r") = math.rsqrt ", ir)
        red = re.search(r"    (" + SSA + r') = "tt.reduce"\(%amax\)', ir)
        if not (y and rho and red):
            return ir
        ir = ir.replace("math.absf " + y[1] + " :", "math.absf %u :")
        pos = ir.index("\n", ir.index("}) :", ir.index(red[0])))
        before, after = ir[:pos], ir[pos:]
        return (
            before
            + f"\n    %scaled_amax = arith.mulf {red[1]}, {rho[1]} : f32"
            + use(after, red[1], "%scaled_amax")
        )
    if op == "vector_add":
        start = ir.index("    %x_4 = tt.load")
        end = ir.index("    tt.return", start)
        body = ir[start:end]
        fast = re.sub(r"(tt.load %\w+), %mask_2, %cst", r"\1", body)
        fast = re.sub(r"(tt.store %\w+, %\w+), %mask_2", r"\1", fast)
        # Complete tiles take unmasked I/O, the original path handles partial tails.
        return (
            ir[:start]
            + (
                "    %limit = arith.addi %block_start, %c1024_i32 : i32\n"
                "    %full = arith.cmpi sle, %limit, %n_elements : i32\n    scf.if %full {\n"
                + fast
                + "    } else {\n"
                + body
                + "    }\n"
            )
            + ir[end:]
        )
    raise KeyError(op)


def round2(op, ir):
    if op == "int4_gemm":
        # low and high nibble correspond to even k and k+1; group size is 128.
        divs = list(
            re.finditer(
                r"^(\s*)("
                + SSA
                + r") = arith.divsi ("
                + SSA
                + r"), ("
                + SSA
                + r") : (tensor<\d+x1xi32>)([^\n]*)$",
                ir,
                re.M,
            )
        )
        if len(divs) != 2:
            raise ValueError("INT4 group-index pattern changed")
        lo, hi = divs
        assert lo[4] == hi[4] and lo[5] == hi[5]
        ir = ir.replace(hi[0] + "\n", "")
        ir = use(ir, hi[2], lo[2])
        return ir.replace(
            lo[0],
            f"{lo[1]}%group_shift = arith.constant dense<7> : {lo[5]}\n"
            f"{lo[1]}{lo[2]} = arith.shrui {lo[3]}, %group_shift : {lo[5]}{lo[6]}",
        )
    if op == "moe_routing":
        pat = (
            r"^( +)("
            + SSA
            + r") = arith\.(divsi|remsi) ("
            + SSA
            + r"), ("
            + SSA
            + r") : (i32|tensor<(\d+)xi32>)([^\n]*)$"
        )

        def edit(m):
            first = "topk_with_k2_triton(" in ir and m[5] == "%n_group"
            second = (
                "group_idx_and_topk_triton(" in ir
                and m[2].startswith("%expert_group")
                and m[7]
            )
            if not first and not second:
                return m[0]
            factor = 8 if first else int(m[7]) // 8
            assert factor in (8, 32, 64)
            value = factor.bit_length() - 1 if m[3] == "divsi" else factor - 1
            literal = f"dense<{value}>" if m[7] else str(value)
            opcode = "shrui" if m[3] == "divsi" else "andi"
            symbol = m[2] + "_factor"
            return (
                f"{m[1]}{symbol} = arith.constant {literal} : {m[6]}\n"
                f"{m[1]}{m[2]} = arith.{opcode} {m[4]}, {symbol} : {m[6]}{m[8]}"
            )

        return re.sub(pat, edit, ir, flags=re.M)
    if op == "partial_topk":
        return re.sub(r"%(\d+)_u1\b", r"%unroll_tmp_\1", unroll_select(ir))
    return rewrite(op, ir)


def aligned_k(ir):
    """On full K tiles the tutorial's two reduction-axis load masks are true."""
    load = r"(tt.load %\w+), %\w+, %\w+( : tensor<[^>]+x!tt.ptr<f16>>)"
    ir, count = re.subn(load, r"\1\2", ir)
    assert count == 2, f"expected the two dot operand loads, found {count}"
    return ir
