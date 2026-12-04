"""Stable ID/sign pairs fit in i32 for the frozen matrix's < 2**30 columns."""

import re


def sign_ids(ir):
    head, body = ir.split(" = scf.for ", 1)
    header, loop = body.split("\n", 1)
    found = re.search(
        r"iter_args\(%\w+ = (%\w+), %\w+ = (%\w+)\) -> \(tensor<(\d+)xf32>", header
    )
    value, index, width = found.groups()
    i, f, b = f"tensor<{width}xi32>", f"tensor<{width}xf32>", f"tensor<{width}xi1>"
    head, loop_label = head.rsplit("\n", 1)
    head += f"""
    %rawbits = tt.bitcast {value} : {f} -> {i}
    %shift31 = arith.constant dense<31> : {i}
    %onevec = arith.constant dense<1> : {i}
    %signbits = arith.shrui %rawbits, %shift31 : {i}
    %doubleid = arith.shli {index}, %onevec : {i}
    %withsign = arith.ori %doubleid, %signbits : {i}
    %goodid = arith.cmpi ne, {index}, %cst : {i}
    %encoded = arith.select %goodid, %withsign, %cst : {b}, {i}
    %intmax = arith.constant 2147483647 : i32
    %intone = arith.constant 1 : i32
    %intsign = arith.constant -2147483648 : i32
"""
    header = re.sub(rf" = {index}\)", " = %encoded)", header)
    loop = re.sub(rf"{index}\b", "%encoded", loop)
    for j, (fk, val, ik, idx) in enumerate(
        re.findall(
            r"tt.store (%\w+), (%\w+) : !tt.ptr<f32>"
            r"[^\n]*\n(?:[^\n]*\n){0,4}?\s*tt.store (%\w+), (%\w+) : !tt.ptr<i32>",
            loop,
        )
    ):
        prefix = f"%win{j}"
        code = f"""{prefix}_shifted = arith.shrui {idx}, %intone : i32
      {prefix}_empty = arith.cmpi eq, {idx}, %intmax : i32
      {prefix}_id = arith.select {prefix}_empty, %intmax, {prefix}_shifted : i32
      {prefix}_sig = arith.andi {idx}, %intone : i32
      {prefix}_sign = arith.muli {prefix}_sig, %intsign : i32
      {prefix}_bits = tt.bitcast {val} : f32 -> i32
      {prefix}_mag = arith.andi {prefix}_bits, %intmax : i32
      {prefix}_repr = arith.ori {prefix}_mag, {prefix}_sign : i32
      {prefix}_val = tt.bitcast {prefix}_repr : i32 -> f32
      tt.store {fk}, {prefix}_val : !tt.ptr<f32>"""
        loop = loop.replace(f"tt.store {fk}, {val} : !tt.ptr<f32>", code).replace(
            f"tt.store {ik}, {idx} : !tt.ptr<i32>",
            f"tt.store {ik}, {prefix}_id : !tt.ptr<i32>",
        )
    assert "tt.store " in loop and "%win0_repr" in loop
    return head + loop_label + " = scf.for " + header + "\n" + loop
