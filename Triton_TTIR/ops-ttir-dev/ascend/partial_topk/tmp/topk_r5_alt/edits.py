"""Stable fused argmax using the exact winning FP32 payload and its source ID."""


def argmax_pair(ir, shape, stage):
    m, n, k = shape
    chunks = (n + 1023) // 1024
    width = (1 << (chunks * k - 1).bit_length()) if stage else 1024
    cols = chunks * k if stage else n
    groups = 1 if stage else chunks
    F = f"tensor<{width}xf32>"
    it = f"tensor<{width}xi32>"
    B = f"tensor<{width}xi1>"
    body = f"""
    %z = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %k = arith.constant {k} : i32
    %cols = arith.constant {cols} : i32
    %width = arith.constant {width} : i32
    %groups = arith.constant {groups} : i32
    %row = tt.get_program_id x : i32
    %chunk = tt.get_program_id y : i32
    %base = arith.muli %chunk, %width : i32
    %start = tt.splat %base : i32 -> {it}
    %lanes = tt.make_range {{start = 0 : i32, end = {width} : i32}} : {it}
    %realid = arith.addi %lanes, %start : {it}
    %end = tt.splat %cols : i32 -> {it}
    %mask = arith.cmpi slt, %realid, %end : {it}
    %rowoff = arith.muli %row, %cols : i32
    %x = tt.addptr %X, %rowoff : !tt.ptr<f32>, i32
    %xv = tt.splat %x : !tt.ptr<f32> -> tensor<{width}x!tt.ptr<f32>>
    %xp = tt.addptr %xv, %realid : tensor<{width}x!tt.ptr<f32>>, {it}
    %nf = arith.constant dense<0xFF800000> : {F}
    %imax = arith.constant dense<2147483647> : {it}
    %score = tt.load %xp, %mask, %nf : tensor<{width}x!tt.ptr<f32>>
"""
    if stage:
        body += f"""    %ip = tt.addptr %I, %rowoff : !tt.ptr<i32>, i32
    %ipvec = tt.splat %ip : !tt.ptr<i32> -> tensor<{width}x!tt.ptr<i32>>
    %ixp = tt.addptr %ipvec, %realid : tensor<{width}x!tt.ptr<i32>>, {it}
    %sourceid = tt.load %ixp, %mask, %imax : tensor<{width}x!tt.ptr<i32>>
"""
    else:
        body += f"    %sourceid = arith.select %mask, %realid, %imax : {B}, {it}\n"
    body += f"""    %outrow = arith.muli %row, %groups : i32
    %outtile = arith.addi %outrow, %chunk : i32
    %outbase = arith.muli %outtile, %k : i32
    %vp = tt.addptr %V, %outbase : !tt.ptr<f32>, i32
    %op = tt.addptr %O, %outbase : !tt.ptr<i32>, i32
    %result:2 = scf.for %rank = %z to %k step %one iter_args(%scores = %score, %ids = %sourceid) -> ({F}, {it}) : i32 {{
      %winner:2 = "tt.reduce"(%scores, %ids) <{{axis = 0 : i32}}> ({{
      ^bb0(%left: f32, %li: i32, %right: f32, %ri: i32):
        %eq = arith.cmpf oeq, %left, %right : f32
        %lt = arith.cmpi slt, %li, %ri : i32
        %tie = arith.andi %eq, %lt : i1
        %gt = arith.cmpf ogt, %left, %right : f32
        %useleft = arith.ori %gt, %tie : i1
        %val = arith.select %useleft, %left, %right : f32
        %id = arith.select %useleft, %li, %ri : i32
        tt.reduce.return %val, %id : f32, i32
      }}) : ({F}, {it}) -> (f32, i32)
      %vptr = tt.addptr %vp, %rank : !tt.ptr<f32>, i32
      %optr = tt.addptr %op, %rank : !tt.ptr<i32>, i32
      tt.store %vptr, %winner#0 : !tt.ptr<f32>
      tt.store %optr, %winner#1 : !tt.ptr<i32>
      %best = tt.splat %winner#1 : i32 -> {it}
      %remove = arith.cmpi eq, %ids, %best : {it}
      %rest = arith.select %remove, %nf, %scores : {B}, {F}
      %restids = arith.select %remove, %imax, %ids : {B}, {it}
      scf.yield %rest, %restids : {F}, {it}
    }}
    tt.return
  }}
}}
"""
    anchor = "attributes {noinline = false} {"
    return ir.split(anchor)[0] + anchor + body


def rewrite(op, index, shape, stage, ir, variant):
    if variant.startswith("tree"):
        from .tree import emit

        return ir if stage else emit(ir, shape, int(variant[4:].split("_")[0]))
    if variant in ("g2", "g4", "g8"):
        if stage:
            return ir
        from round4_topk.batch import local
        from round4_topk.edits import safe_sign

        return safe_sign(local(ir, shape, int(variant[1:])))
    if variant == "heads_cache":
        from .heads import emit

        return emit(ir, shape) if stage else ir
    if variant in ("vector", "vector_merge"):
        from .vector import stores

        return stores(ir, shape, stage) if stage or variant == "vector" else ir
    assert op == "partial_topk" and variant in ("pair", "mergpair")
    return argmax_pair(ir, shape, stage) if stage or variant == "pair" else ir


def grid(index, shape, stage, original_grid, variant):
    if variant.startswith("tree"):
        return original_grid if stage else (shape[0], (shape[1] + 1023) // 1024, 1)
    if variant in ("g2", "g4", "g8"):
        b = int(variant[1:])
        return (
            original_grid
            if stage
            else (shape[0], ((shape[1] + 1023) // 1024 + b - 1) // b, 1)
        )
    if variant.startswith("vector") or variant == "heads_cache":
        return original_grid
    return (
        (shape[0], 1 if stage else (shape[1] + 1023) // 1024, 1)
        if stage or variant == "pair"
        else original_grid
    )
