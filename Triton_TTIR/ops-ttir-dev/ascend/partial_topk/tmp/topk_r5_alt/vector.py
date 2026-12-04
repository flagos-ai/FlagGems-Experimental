"""Collect per-rank outputs in small vectors before doing two contiguous stores."""

import re


def stores(ir, shape, stage):
    m, n, k = shape
    # Existing unbatched IR contains one or two ranks per iteration.
    header = re.search(
        r"^(    )(%\w+):2 = scf.for ([^\n]+?) iter_args\(([^\n]+?)\) -> \(([^\n]+?)\)([^\n]+?\{)\n",
        ir,
        re.M,
    )
    if not header:
        return ir
    body = ir[header.end() :]
    y = re.search(r"      scf.yield ([^\n]+?) : ([^\n]+?) loc\(", body)
    assert y is not None
    scorety = f"tensor<{k}xf32>"
    idty = f"tensor<{k}xi32>"
    condty = f"tensor<{k}xi1>"
    pf = f"tensor<{k}x!tt.ptr<f32>>"
    pi = f"tensor<{k}x!tt.ptr<i32>>"
    pre = f"""    %out_ranks = tt.make_range {{start = 0 : i32, end = {k} : i32}} : {idty}
    %out_zeros = arith.constant dense<0.0> : {scorety}
    %out_intzeros = arith.constant dense<0> : {idty}
"""
    scores = r"%out_scores"
    ids = r"%out_ids"
    stores = list(
        re.finditer(
            r"      tt.store (%\w+), (%win(\d+)_(?:val|id)) : !tt.ptr<(f32|i32)>[^\n]*\n",
            body,
        )
    )
    for mat in reversed(stores):
        tag = mat[3]
        is_val = mat[4] == "f32"
        old = (
            ("%out_scores" if is_val else "%out_ids")
            if tag == "0"
            else ("%rankvals0" if is_val else "%rankids0")
        )
        ty = scorety if is_val else idty
        rank = re.search(rf"{mat[1]} = tt.addptr %\w+, (%\w+) :", body)[1]
        add = (
            (
                f"      %rank_vec{tag} = tt.splat {rank} : i32 -> {idty}\n"
                f"      %rank_mask{tag} = arith.cmpi eq, %out_ranks, %rank_vec{tag} : {idty}\n"
            )
            if is_val
            else ""
        )
        name = "%rankvals" + tag if is_val else "%rankids" + tag
        sub = (
            add + f"      {name}_b = tt.splat {mat[2]} : {mat[4]} -> {ty}\n"
            f"      {name} = arith.select %rank_mask{tag}, {name}_b, {old} : {condty}, {ty}\n"
        )
        body = body[: mat.start()] + sub + body[mat.end() :]
    last = stores[-1][3]
    body = body.replace(
        y[0],
        f"      scf.yield {y[1]}, %rankvals{last}, %rankids{last} : {y[2]}, {scorety}, {idty} loc(",
    )
    groups = 1 if stage else (n + 1023) // 1024
    # scalar result vectors then stored through regular contiguous pointers
    epilog = f"""    %out_groups = arith.constant {groups} : i32
    %out_k = arith.constant {k} : i32
    %out_row = arith.muli %row, %out_groups : i32
    %out_tile = arith.addi %out_row, %chunk : i32
    %out_start = arith.muli %out_tile, %out_k : i32
    %out_vbase = tt.addptr %V, %out_start : !tt.ptr<f32>, i32
    %out_ibase = tt.addptr %O, %out_start : !tt.ptr<i32>, i32
    %out_vvec = tt.splat %out_vbase : !tt.ptr<f32> -> {pf}
    %out_ivec = tt.splat %out_ibase : !tt.ptr<i32> -> {pi}
    %out_vp = tt.addptr %out_vvec, %out_ranks : {pf}, {idty}
    %out_ip = tt.addptr %out_ivec, %out_ranks : {pi}, {idty}
    tt.store %out_vp, {header[2]}#2 : {pf}
    tt.store %out_ip, {header[2]}#3 : {pi}
"""
    body = body.replace("    tt.return", epilog + "    tt.return", 1)
    h = (
        f"    {header[2]}:4 = scf.for {header[3]} iter_args({header[4]}, "
        f"{scores} = %out_zeros, {ids} = %out_intzeros) -> ({header[5]}, {scorety}, {idty}){header[6]}\n"
    )
    return ir[: header.start()] + pre + h + body
