"""Merge sorted chunk lists from a single contiguous workspace load using UB gathers."""


def emit(ir, shape):
    _, n, k = shape
    chunks = (n + 1023) // 1024
    c = 1 << (chunks - 1).bit_length()
    w = c * k
    f, i, b = [f"tensor<{c}x{x}>" for x in ("f32", "i32", "i1")]
    fw, iw = [f"tensor<{w}x{x}>" for x in ("f32", "i32")]
    pf, pi = [f"tensor<{w}x!tt.ptr<{x}>>" for x in ("f32", "i32")]
    body = f"""
    %z = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %k = arith.constant {k} : i32
    %len = arith.constant {chunks*k} : i32
    %row = tt.get_program_id x : i32
    %start = arith.muli %row, %len : i32
    %x = tt.addptr %X, %start : !tt.ptr<f32>, i32
    %p = tt.addptr %I, %start : !tt.ptr<i32>, i32
    %xv = tt.splat %x : !tt.ptr<f32> -> {pf}
    %iv = tt.splat %p : !tt.ptr<i32> -> {pi}
    %lanes = tt.make_range {{start=0 : i32, end={w} : i32}} : {iw}
    %end = tt.splat %len : i32 -> {iw}
    %mask = arith.cmpi slt, %lanes, %end : {iw}
    %xp = tt.addptr %xv, %lanes : {pf}, {iw}
    %ip = tt.addptr %iv, %lanes : {pi}, {iw}
    %nf = arith.constant dense<0xFF800000> : {fw}
    %imax = arith.constant dense<2147483647> : {iw}
    %scores = tt.load %xp, %mask, %nf : {pf}
    %indices = tt.load %ip, %mask, %imax : {pi}
    %bases = tt.make_range {{start=0 : i32, end={c} : i32}} : {i}
    %kv = arith.constant dense<{k}> : {i}
    %heads = arith.muli %bases, %kv : {i}
    %zero = arith.constant dense<0> : {i}
    %ones = arith.constant dense<1> : {i}
    %sentinel = arith.constant dense<2147483647> : {i}
    %intmax = arith.constant 2147483647 : i32
    %signval = arith.constant -2147483648 : i32
    %out = arith.muli %row, %k : i32
    %v = tt.addptr %V, %out : !tt.ptr<f32>, i32
    %o = tt.addptr %O, %out : !tt.ptr<i32>, i32
    %result = scf.for %rank = %z to %k step %one iter_args(%cursor=%heads) -> ({i}) : i32 {{
      %vals = tt.gather %scores[%cursor] {{axis=0 : i32}} : ({fw}, {i}) -> {f}
      %ids = tt.gather %indices[%cursor] {{axis=0 : i32}} : ({iw}, {i}) -> {i}
      %best = "tt.reduce"(%vals) <{{axis=0 : i32}}> ({{
      ^bb0(%l:f32, %r:f32):
        %m = arith.maxnumf %l, %r : f32
        tt.reduce.return %m : f32
      }}) : ({f}) -> f32
      %raw = tt.bitcast %vals : {f} -> {i}
      %neg = arith.cmpi slt, %raw, %zero : {i}
      %sign = arith.select %neg, %ones, %zero : {b},{i}
      %double = arith.shli %ids,%ones : {i}
      %encoded = arith.ori %double,%sign : {i}
      %bestvec = tt.splat %best : f32 -> {f}
      %match = arith.cmpf oeq,%vals,%bestvec : {f}
      %choices=arith.select %match,%encoded,%sentinel : {b},{i}
      %winner="tt.reduce"(%choices) <{{axis=0 : i32}}> ({{
      ^bb0(%l:i32,%r:i32):
        %m=arith.minsi %l,%r : i32
        tt.reduce.return %m : i32
      }}) : ({i}) -> i32
      %original=arith.shrui %winner,%one : i32
      %sg=arith.andi %winner,%one : i32
      %sb=arith.muli %sg,%signval : i32
      %rb=tt.bitcast %best : f32 -> i32
      %mag=arith.andi %rb,%intmax : i32
      %cb=arith.ori %mag,%sb : i32
      %cv=tt.bitcast %cb : i32 -> f32
      %vp=tt.addptr %v,%rank : !tt.ptr<f32>,i32
      %op=tt.addptr %o,%rank : !tt.ptr<i32>,i32
      tt.store %vp,%cv : !tt.ptr<f32>
      tt.store %op,%original : !tt.ptr<i32>
      %winvec=tt.splat %original : i32 -> {i}
      %found=arith.cmpi eq,%ids,%winvec : {i}
      %inc=arith.select %found,%ones,%zero : {b},{i}
      %next=arith.addi %cursor,%inc : {i}
      scf.yield %next : {i}
    }}
    tt.return
  }}
}}
"""
    anchor = "attributes {noinline = false} {"
    return ir.split(anchor)[0] + anchor + body
