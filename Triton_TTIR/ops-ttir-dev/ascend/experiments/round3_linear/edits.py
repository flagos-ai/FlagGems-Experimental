"""Direct rewrites of the selected Ascend TTIR for MM, VectorAdd and NormQuant."""

import re


def early_residual(ir):
    start = ir.index("    %0 = tt.addptr %Z, %x")
    end = ir.index("\n", ir.index("    tt.store %2, %z, %mask_10", start)) + 1
    store = ir[start:end]
    ir = ir[:start] + ir[end:]
    # On the streamed path this moves Z to the statistics pass. X, R and W
    # are immutable and all outputs are disjoint under the runner's contract.
    after = ir.index("\n", ir.index("    %z = arith.addf %x_15, %r_19")) + 1
    return ir[:after] + store + ir[after:]


def larger_vector_tile(ir):
    # Keep the original grid. For large vectors only the first ceil(N/4096)
    # programs are active. Small vectors and their existing tail handling stay
    # on the 1024-lane path.
    start = ir.index("    %cst = arith.constant")
    stop = ir.index("    tt.return", start)
    body = ir[start:stop]
    wide = body.replace("1024", "4096")
    p = wide.index("    %block_start = arith.muli")
    wide = (
        wide[:p] + "    %one = arith.constant 1 : i32\n"
        "    %last_element = arith.subi %n_elements, %one : i32\n"
        "    %last_program = arith.divsi %last_element, %c4096_i32 : i32\n"
        "    %active = arith.cmpi sle, %pid, %last_program : i32\n    scf.if %active {\n"
        + wide[p:]
        + "    }\n"
    )
    return (
        ir[:start] + "    %large = arith.constant 262144 : i32\n"
        "    %wide = arith.cmpi sge, %n_elements, %large : i32\n    scf.if %wide {\n"
        + wide
        + "    } else {\n"
        + body
        + "    }\n"
        + ir[stop:]
    )


def mm_block_loads(ir, typed_iv):
    # Recover the frozen tiling from the existing dot, leaving its accumulation
    # type, pid mapping, loop trip count and the output stage intact.
    dot = re.search(
        r"tt.dot [^:]+: tensor<(\d+)x(\d+)xf16> \* tensor<\d+x(\d+)xf16> -> tensor<\d+x\d+xf32>",
        ir,
    )
    bm, bk, bn = dot.groups()
    header = re.search(
        r"^    (%accumulator_\d+):3 = scf.for %k = %c0_i32 to (%\w+) step %c1_i32 iter_args",
        ir,
        re.M,
    )
    end = ir.index("    %c = arith.truncf", header.end())
    acc = f"tensor<{bm}x{bn}xf32>"
    at, bt = f"tensor<{bm}x{bk}xf16>", f"tensor<{bk}x{bn}xf16>"
    body = "".join(
        f"    %long_{v} = arith.extsi %{v} : i32 to i64\n"
        for v in ("M", "N", "K", "stride_am", "stride_bk")
    )
    iv_type = " : i32" if typed_iv else ""
    loop_range = f"%k = %c0_i32 to {header[2]} step %c1_i32"
    a_layout = "[%long_M, %long_K], [%long_stride_am, %unit_stride], [%offs_am, %koff]"
    b_layout = "[%long_K, %long_N], [%long_stride_bk, %unit_stride], [%koff, %offs_bn]"
    body += f"""    %unit_stride = arith.constant 1 : i64
    %tile_k = arith.constant {bk} : i32
    %blocked_acc = scf.for {loop_range} iter_args(%part = %accumulator) -> ({acc}){iv_type} {{
      %koff = arith.muli %k, %tile_k : i32
      %ablock = tt.make_tensor_ptr %a_ptr, {a_layout} {{order = array<i32: 1, 0>}} : <{at}>
      %bblock = tt.make_tensor_ptr %b_ptr, {b_layout} {{order = array<i32: 1, 0>}} : <{bt}>
      %av = tt.load %ablock {{boundaryCheck = array<i32: 0, 1>, padding = 1 : i32}} : !tt.ptr<{at}>
      %bv = tt.load %bblock {{boundaryCheck = array<i32: 0, 1>, padding = 1 : i32}} : !tt.ptr<{bt}>
      %next = tt.dot %av, %bv, %part : {at} * {bt} -> {acc}
      scf.yield %next : {acc}
    }}
"""
    return (
        ir[: header.start()] + body + ir[end:].replace(header[1] + "#2", "%blocked_acc")
    )


def rewrite(op, index, shape, stage, ir, variant):
    assert stage == 0
    if op == "mm" and variant in ("block_loads", "block_loads_v2"):
        return mm_block_loads(ir, typed_iv=variant == "block_loads_v2")
    if (op, variant) == ("norm_quant", "bounded_rne"):
        # On the clamped [-127,127] domain, adding 1.5 * 2**23 brings
        # every value to the binade whose FP32 ULP is exactly 1. A
        # round-to-nearest-even add followed by an exact subtract rounds
        # half ties to the even integer. No fast-math flags are introduced.
        pattern = r"^    %q_36 = math.floor %q_35 : (tensor<\d+xf32>)[^\n]*\n.*?(?=^    %q_53 = arith.fptosi %q_52)"
        body = (
            r"    %rne_bias = arith.constant dense<1.2582912e+07> : \1\n"
            r"    %shifted_q = arith.addf %q_35, %rne_bias : \1\n"
            r"    %q_52 = arith.subf %shifted_q, %rne_bias : \1\n"
        )
        updated, count = re.subn(pattern, body, ir, flags=re.M | re.S)
        assert count == 1
        return updated
    if (op, variant) == ("norm_quant", "early_residual"):
        return early_residual(ir)
    if (op, variant) == ("mm", "group_pid"):
        # Within each (group, pid_n), group_size_m consecutive program IDs
        # enumerate every row exactly once, including an incomplete last group.
        updated, count = re.subn(
            r"(= arith.remsi )%pid_m(, %group_size_m_\d+ : i32)", r"\1%pid\2", ir
        )
        assert count == 1
        return updated
    if (op, variant) == ("vector_add", "store_cs"):
        updated, n = re.subn(
            r"^(    tt.store [^:\n]+) :", r"\1 cacheModifier = cs :", ir, flags=re.M
        )
        assert n == 2
        return updated
    if (op, variant) == ("vector_add", "wide_vector"):
        return larger_vector_tile(ir)
    if (op, variant) == ("vector_add", "wide_auto_only"):
        # Match Case.add's frozen auto-blockify group boundary.
        return larger_vector_tile(ir) if (shape[0] + 1023) // 1024 >= 65535 else ir
    raise ValueError((op, variant))
