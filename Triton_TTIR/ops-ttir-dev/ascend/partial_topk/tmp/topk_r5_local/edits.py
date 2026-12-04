"""Local stable selection with one contiguous write of each winning tile."""


def local(ir, shape, variant):
    """Collect stable local lane IDs, gather unmodified scores, and write each K-vector once."""
    _, n, k = shape
    width = 1024
    chunks = (n + 1023) // 1024
    vec = f"tensor<{width}xi32>"
    vals = f"tensor<{width}xf32>"
    bits = f"tensor<{width}xi1>"
    ids = f"tensor<{k}xi32>"
    fids = f"tensor<{k}xf32>"
    bm = f"tensor<{k}xi1>"

    def pv(w, t):
        return f"tensor<{w}x!tt.ptr<{t}>>"

    anchor = "attributes {noinline = false} {"
    accumulators = "iter_args(%current = %values, %outids = %zeroes)"
    body = f"""
    %z = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %k = arith.constant {k} : i32
    %n = arith.constant {n} : i32
    %chunks = arith.constant {chunks} : i32
    %width = arith.constant {width} : i32
    %row = tt.get_program_id x : i32
    %chunk = tt.get_program_id y : i32
    %off = arith.muli %chunk, %width : i32
    %base = tt.splat %off : i32 -> {vec}
    %lanes = tt.make_range {{start = 0 : i32, end = {width} : i32}} : {vec}
    %indices = arith.addi %base, %lanes : {vec}
    %xrow = arith.muli %row, %n : i32
    %xaddr = tt.addptr %X, %xrow : !tt.ptr<f32>, i32
    %xbase = tt.splat %xaddr : !tt.ptr<f32> -> {pv(width, 'f32')}
    %xp = tt.addptr %xbase, %indices : {pv(width, 'f32')}, {vec}
    %minusinf = arith.constant dense<0xFF800000> : {vals}
    %imax = arith.constant dense<2147483647> : {vec}
    %limit = tt.splat %n : i32 -> {vec}
    %valid = arith.cmpi slt, %indices, %limit : {vec}
    %ranks = tt.make_range {{start = 0 : i32, end = {k} : i32}} : {ids}
    %zeroes = arith.constant dense<0> : {ids}
    %maxids = arith.constant dense<2147483647> : {ids}
    %ninf = arith.constant dense<0xFF800000> : {fids}
    %values = tt.load %xp{', %valid, %minusinf' if n % 1024 else ''} : {pv(width, 'f32')}
    %maxint = arith.constant 2147483647 : i32
    %sminf = arith.constant 0xFF800000 : f32
    %wins:2 = scf.for %step = %z to %k step %one {accumulators} -> ({vals}, {ids}) : i32 {{
      %best = "tt.reduce"(%current) <{{axis = 0 : i32}}> ({{
      ^bb0(%l: f32, %r: f32):
        %v = arith.maxnumf %l, %r : f32
        tt.reduce.return %v : f32
      }}) : ({vals}) -> f32
      %wide = tt.splat %best : f32 -> {vals}
      %matches = arith.cmpf oeq, %current, %wide : {vals}
      %choices = arith.select %matches, %lanes, %imax : {bits}, {vec}
      %local = "tt.reduce"(%choices) <{{axis = 0 : i32}}> ({{
      ^bb0(%l: i32, %r: i32):
        %v = arith.minsi %l, %r : i32
        tt.reduce.return %v : i32
      }}) : ({vec}) -> i32
      %nonempty = arith.cmpf ogt, %best, %sminf : f32
      %winner = arith.select %nonempty, %local, %maxint : i32
      %pos = tt.splat %step : i32 -> {ids}
      %at = arith.cmpi eq, %ranks, %pos : {ids}
      %idvec = tt.splat %winner : i32 -> {ids}
      %nextids = arith.select %at, %idvec, %outids : {bm}, {ids}
      %locs = tt.splat %local : i32 -> {vec}
      %drop = arith.cmpi eq, %lanes, %locs : {vec}
      %rem = arith.select %drop, %minusinf, %current : {bits}, {vals}
      scf.yield %rem, %nextids : {vals}, {ids}
    }}
    %active = arith.cmpi ne, %wins#1, %maxids : {ids}
    %safe = arith.select %active, %wins#1, %zeroes : {bm}, {ids}
    %exact = tt.gather %values[%safe] {{axis = 0 : i32}} : ({vals}, {ids}) -> {fids}
    %cv = tt.splat %off : i32 -> {ids}
    %gi = arith.addi %cv, %safe : {ids}
    %finalid = arith.select %active, %gi, %maxids : {bm}, {ids}
    %finalval = arith.select %active, %exact, %ninf : {bm}, {fids}
    %outputrow = arith.muli %row, %chunks : i32
    %tile = arith.addi %outputrow, %chunk : i32
    %outputoff = arith.muli %tile, %k : i32
    %vo = tt.addptr %V, %outputoff : !tt.ptr<f32>, i32
    %io = tt.addptr %O, %outputoff : !tt.ptr<i32>, i32
    %vp = tt.splat %vo : !tt.ptr<f32> -> {pv(k, 'f32')}
    %ip = tt.splat %io : !tt.ptr<i32> -> {pv(k, 'i32')}
    %vps = tt.addptr %vp, %ranks : {pv(k, 'f32')}, {ids}
    %ips = tt.addptr %ip, %ranks : {pv(k, 'i32')}, {ids}
    tt.store %vps, %finalval : {pv(k, 'f32')}
    tt.store %ips, %finalid : {pv(k, 'i32')}
    tt.return
  }}
}}
"""
    return ir.split(anchor)[0] + anchor + body


def rewrite(op, index, shape, stage, ir, variant):
    assert op == "partial_topk" and variant in ("stash", "prefix_sort", "sorted_repair")
    if variant == "sorted_repair" and not stage:
        return sorted_repair(ir, shape)
    if variant == "prefix_sort" and not stage:
        return sorted_prefix(ir, shape)
    return ir if stage else local(ir, shape, variant)


def grid(index, shape, stage, original_grid, variant):
    return original_grid if stage else (shape[0], (shape[1] + 1023) // 1024, 1)


def sorted_prefix(ir, shape):
    # Preserve exact tie/low-bit ordering through the ordinary selector when
    # truncated score prefixes collide among the top K+1 sorted keys.
    n, k = shape[1:]
    base = local(ir, shape, "stash")
    start = base.index("    %wins:2 = scf.for")
    stop = base.index("    %active =", start)
    fallback = base[start:stop]
    old = base[:start]
    v, b = "tensor<1024xi32>", "tensor<1024xi1>"
    f = "tensor<1024xf32>"
    q, qf, qb = f"tensor<{k}xi32>", f"tensor<{k}xf32>", f"tensor<{k}xi1>"
    # The sorter returns FP32 values without source IDs. Store a 10-bit source lane
    # in the low mantissa bits. For negative values, smaller raw mantissas compare
    # larger numerically; for positive values use 1023-lane to break ties by lane.
    # Different 22-bit prefixes retain their numeric order for finite normals.
    #
    # A distinct prefix at *each* adjacent top-(K+1) boundary therefore certifies
    # the exact K winners. A shared prefix might hide a discarded mantissa bit;
    # the original stable selector resolves that whole tile. It also handles
    # signed zero, subnormals and incomplete tiles. Values always come from %values.
    gate = f"""    %rawbits = tt.bitcast %values : {f} -> {v}
    %coarsemask = arith.constant dense<-1024> : {v}
    %coarse = arith.andi %rawbits, %coarsemask : {v}
    %zv = arith.constant dense<0> : {v}
    %lowmask = arith.constant dense<1023> : {v}
    %rev = arith.xori %lanes, %lowmask : {v}
    %neg = arith.cmpi slt, %rawbits, %zv : {v}
    %tag = arith.select %neg, %lanes, %rev : {b}, {v}
    %coded = arith.ori %coarse, %tag : {v}
    %encoded_key = tt.bitcast %coded : {v} -> {f}
    %sort_input = arith.select %valid, %encoded_key, %minusinf : {b}, {f}
    %sorted = ascend.sort %sort_input, 0, true : {f} -> {f}
    %qmask = arith.constant dense<-1024> : {q}
    %qlo = arith.constant dense<1023> : {q}
    %qo = arith.constant dense<1> : {q}
    %next_ranks = arith.addi %ranks, %qo : {q}
    %at0 = tt.gather %sorted[%ranks] {{axis = 0 : i32}} : ({f}, {q}) -> {qf}
    %at1 = tt.gather %sorted[%next_ranks] {{axis = 0 : i32}} : ({f}, {q}) -> {qf}
    %bits0 = tt.bitcast %at0 : {qf} -> {q}
    %bits1 = tt.bitcast %at1 : {qf} -> {q}
    %prefix0 = arith.andi %bits0, %qmask : {q}
    %prefix1 = arith.andi %bits1, %qmask : {q}
    %same = arith.cmpi eq, %prefix0, %prefix1 : {q}
    %samei = arith.select %same, %qo, %zeroes : {qb}, {q}
    %collision = "tt.reduce"(%samei) <{{axis = 0 : i32}}> ({{
    ^bb0(%a: i32, %b: i32):
      %or = arith.maxsi %a, %b : i32
      tt.reduce.return %or : i32
    }}) : ({q}) -> i32
    %clean = arith.cmpi eq, %collision, %z : i32
    %em = arith.constant dense<2139095040> : {v}
    %exps = arith.andi %rawbits, %em : {v}
    %minexp = "tt.reduce"(%exps) <{{axis = 0 : i32}}> ({{
    ^bb0(%a: i32, %b: i32):
      %min = arith.minsi %a, %b : i32
      tt.reduce.return %min : i32
    }}) : ({v}) -> i32
    %normals = arith.cmpi ne, %minexp, %z : i32
    %fullstop = arith.addi %off, %width : i32
    %full = arith.cmpi sle, %fullstop, %n : i32
    %good = arith.andi %normals, %full : i1
    %fast = arith.andi %clean, %good : i1
    %chosen = scf.if %fast -> ({q}) {{
      %tags = arith.andi %bits0, %qlo : {q}
      %forward = arith.xori %tags, %qlo : {q}
      %isneg = arith.cmpi slt, %bits0, %zeroes : {q}
      %exactid = arith.select %isneg, %tags, %forward : {qb}, {q}
      scf.yield %exactid : {q}
    }} else {{
"""
    return (
        old
        + gate
        + fallback
        + f"      scf.yield %wins#1 : {q}\n    }}\n"
        + base[stop:].replace("%wins#1", "%chosen")
    )


def sorted_repair(ir, shape):
    """Sort decorated coarse values once, restore discarded bits, and verify the frontier."""

    parent = sorted_prefix(ir, shape)
    k = shape[-1]
    f = "tensor<1024xf32>"
    q = f"tensor<{k}xi32>"
    qf = f"tensor<{k}xf32>"
    qb = f"tensor<{k}xi1>"
    a = parent.index("    %prefix0 = ")
    b = parent.index("    %em = ", a)
    proof = f"""    %tags0 = arith.andi %bits0, %qlo : {q}
    %tags1 = arith.andi %bits1, %qlo : {q}
    %rev0 = arith.xori %tags0, %qlo : {q}
    %rev1 = arith.xori %tags1, %qlo : {q}
    %neg0 = arith.cmpi slt, %bits0, %zeroes : {q}
    %neg1 = arith.cmpi slt, %bits1, %zeroes : {q}
    %ids0 = arith.select %neg0, %tags0, %rev0 : {qb}, {q}
    %ids1 = arith.select %neg1, %tags1, %rev1 : {qb}, {q}
    %orig0 = tt.gather %values[%ids0] {{axis = 0 : i32}} : ({f}, {q}) -> {qf}
    %orig1 = tt.gather %values[%ids1] {{axis = 0 : i32}} : ({f}, {q}) -> {qf}
    %worse = arith.cmpf olt, %orig0, %orig1 : {qf}
    %bad_i = arith.select %worse, %qo, %zeroes : {qb}, {q}
    %obs_bad = "tt.reduce"(%bad_i) <{{axis = 0 : i32}}> ({{
    ^bb0(%a: i32, %b: i32):
      %max = arith.maxsi %a, %b : i32
      tt.reduce.return %max : i32
    }}) : ({q}) -> i32
    %prefix0 = arith.andi %bits0, %qmask : {q}
    %prefix1 = arith.andi %bits1, %qmask : {q}
    %same = arith.cmpi eq, %prefix0, %prefix1 : {q}
    %last = arith.constant dense<{k-1}> : {q}
    %last_rank = arith.cmpi eq, %ranks, %last : {q}
    %frontier = arith.andi %same, %last_rank : {qb}
    %endbad = arith.select %frontier, %qo, %zeroes : {qb}, {q}
    %cut = "tt.reduce"(%endbad) <{{axis = 0 : i32}}> ({{
    ^bb0(%a: i32, %b: i32):
      %max = arith.maxsi %a, %b : i32
      tt.reduce.return %max : i32
    }}) : ({q}) -> i32
    %bad = arith.ori %cut, %obs_bad : i32
    %clean = arith.cmpi eq, %bad, %z : i32
"""
    return parent[:a] + proof + parent[b:]


def candidate_grid(op, index, shape, stage, *, original_grid, variant):
    assert op == "partial_topk"
    return grid(index, shape, stage, original_grid, variant)
