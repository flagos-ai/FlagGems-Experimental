"""Retile only the contraction dimension, and optionally use a 2-D block store."""

import re


def once(ir, pattern, replacement):
    out, count = re.subn(pattern, replacement, ir, flags=re.M)
    assert count == 1, (pattern, count)
    return out


def retile_k(ir, bm, bn, old, new):
    # Change each operand separately: for square tiles the A/B/C types can coincide.
    start = ir.index("    %5 = arith.addi %K,")
    ir = (
        ir[:start]
        + (
            f"    %tile_k = arith.constant {new} : i32\n"
            f"    %tile_k_minus_one = arith.constant {new-1} : i32\n"
        )
        + ir[start:]
    )
    ir = once(ir, r"(%5 = arith.addi %K, )%\w+", r"\g<1>%tile_k_minus_one")
    ir = once(ir, r"(%6 = arith.divsi %5, )%\w+", r"\g<1>%tile_k")
    ir = once(ir, r"(= arith.muli %k, )%\w+", r"\g<1>%tile_k")
    for label, ptr, before, after in [
        ("a", "a_ptr", f"{bm}x{old}xf16", f"{bm}x{new}xf16"),
        ("b", "b_ptr", f"{old}x{bn}xf16", f"{new}x{bn}xf16"),
    ]:
        ir = once(
            ir, rf"(tt.make_tensor_ptr %{ptr}, .*?<tensor<){before}>", rf"\g<1>{after}>"
        )
        ir = once(
            ir, rf"(%{label} = tt.load .*?!tt.ptr<tensor<){before}>", rf"\g<1>{after}>"
        )
    return once(
        ir,
        rf"(tt.dot .*?: )tensor<{bm}x{old}xf16> \* tensor<{old}x{bn}xf16>",
        rf"\g<1>tensor<{bm}x{new}xf16> * tensor<{new}x{bn}xf16>",
    )


def block_store(ir, bm, bn):
    row = re.search(r"%offs_cm = arith.muli ([^\n]+)", ir)[1]
    col = re.search(r"%offs_cn = arith.muli ([^\n]+)", ir)[1]
    start, end = ir.index("    %offs_cm ="), ir.index("    tt.return")
    layout = "[%out_m, %out_n], [%out_stride, %c1_i64], [%out_row, %out_col]"
    order = "{order = array<i32: 1, 0>}"
    body = f"""    %out_row = arith.muli {row}
    %out_col = arith.muli {col}
    %out_m = arith.extsi %M : i32 to i64
    %out_n = arith.extsi %N : i32 to i64
    %out_stride = arith.extsi %stride_cm : i32 to i64
    %out_ptr = tt.make_tensor_ptr %c_ptr, {layout} {order} : <tensor<{bm}x{bn}xf16>>
    tt.store %out_ptr, %c {{boundaryCheck = array<i32: 0, 1>}} : !tt.ptr<tensor<{bm}x{bn}xf16>>
"""
    return ir[:start] + body + ir[end:]


def candidate(ir, cfg, variant):
    bm, bn, bk = cfg[:3]
    if variant == "pid":
        return once(
            ir, r"(= arith.remsi )%pid_m(, %group_size_m_\d+ : i32)", r"\g<1>%pid\2"
        )
    if "k" in variant:
        ir = retile_k(ir, bm, bn, bk, int(re.search(r"k(\d+)", variant)[1]))
    if "store" in variant:
        ir = block_store(ir, bm, bn)
    return ir
