"""Select K stable winners independently in each row of a B x 1024 TTIR tile."""


def local(ir, shape, b):
    _, n, k = shape
    chunks = (n + 1023) // 1024

    def flat(dtype):
        return f"tensor<{1024*b}x{dtype}>"

    def mat(dtype):
        return f"tensor<{b}x1024x{dtype}>"

    def vec(dtype):
        return f"tensor<{b}x{dtype}>"

    def col(dtype):
        return f"tensor<{b}x1x{dtype}>"

    body = f"""    %row = tt.get_program_id x : i32
    %pid = tt.get_program_id y : i32
    %n = arith.constant {n} : i32
    %chunks = arith.constant {chunks} : i32
    %k = arith.constant {k} : i32
    %kvec = tt.splat %k : i32 -> {vec("i32")}
    %batch = arith.constant {b} : i32
    %stepcol = arith.constant {b*1024} : i32
    %one = arith.constant 1 : i32
    %zero = arith.constant 0 : i32
    %oneflat = arith.constant dense<1> : {flat("i32")}
    %onevec = arith.constant dense<1> : {vec("i32")}
    %signvec = arith.constant dense<-2147483648> : {vec("i32")}
    %maxvec = arith.constant dense<2147483647> : {vec("i32")}
    %allmax = arith.constant dense<2147483647> : {mat("i32")}
    %flatmax = arith.constant dense<2147483647> : {flat("i32")}
    %shift31 = arith.constant dense<31> : {flat("i32")}
    %inf = arith.constant dense<0xFF800000> : {mat("f32")}
    %iflat = arith.constant dense<0xFF800000> : {flat("f32")}
    %lanes = tt.make_range {{start = 0 : i32, end = {b*1024} : i32}} : {flat("i32")}
    %off = arith.muli %pid, %stepcol : i32
    %offset = tt.splat %off : i32 -> {flat("i32")}
    %idx = arith.addi %offset, %lanes : {flat("i32")}
    %end = tt.splat %n : i32 -> {flat("i32")}
    %valid = arith.cmpi slt, %idx, %end : {flat("i32")}
    %srcrow = arith.muli %row, %n : i32
    %src = tt.addptr %X, %srcrow : !tt.ptr<f32>, i32
    %srcs = tt.splat %src : !tt.ptr<f32> -> {flat("!tt.ptr<f32>")}
    %xp = tt.addptr %srcs, %idx : {flat("!tt.ptr<f32>")}, {flat("i32")}
    %flatx = tt.load %xp, %valid, %iflat : {flat("!tt.ptr<f32>")}
    %score0 = tt.reshape %flatx : {flat("f32")} -> {mat("f32")}
    %raw = tt.bitcast %flatx : {flat("f32")} -> {flat("i32")}
    %signs = arith.shrui %raw, %shift31 : {flat("i32")}
    %idbits = arith.shli %idx, %oneflat : {flat("i32")}
    %tiebits = arith.ori %idbits, %signs : {flat("i32")}
    %safebits = arith.select %valid, %tiebits, %flatmax : {flat("i1")}, {flat("i32")}
    %ties = tt.reshape %safebits : {flat("i32")} -> {mat("i32")}
    %range = tt.make_range {{start = 0 : i32, end = {b} : i32}} : {vec("i32")}
    %cgbase = arith.muli %pid, %batch : i32
    %cg = tt.splat %cgbase : i32 -> {vec("i32")}
    %chunk = arith.addi %range, %cg : {vec("i32")}
    %cend = tt.splat %chunks : i32 -> {vec("i32")}
    %outmask = arith.cmpi slt, %chunk, %cend : {vec("i32")}
    %outputrow = arith.muli %row, %chunks : i32
    %rvec = tt.splat %outputrow : i32 -> {vec("i32")}
    %oc = arith.addi %rvec, %chunk : {vec("i32")}
    %base = arith.muli %oc, %kvec : {vec("i32")}
    %vp = tt.splat %V : !tt.ptr<f32> -> {vec("!tt.ptr<f32>")}
    %ip = tt.splat %O : !tt.ptr<i32> -> {vec("!tt.ptr<i32>")}
    %done = scf.for %step = %zero to %k step %one iter_args(%scores = %score0) -> ({mat("f32")}) : i32 {{
      %best = "tt.reduce"(%scores) <{{axis = 1 : i32}}> ({{
      ^bb0(%l: f32, %r: f32):
        %m = arith.maxnumf %l, %r : f32
        tt.reduce.return %m : f32
      }}) : ({mat("f32")}) -> {vec("f32")}
      %maxcol = tt.expand_dims %best {{axis = 1 : i32}} : {vec("f32")} -> {col("f32")}
      %maxmat = tt.broadcast %maxcol : {col("f32")} -> {mat("f32")}
      %winners = arith.cmpf oeq, %scores, %maxmat : {mat("f32")}
      %options = arith.select %winners, %ties, %allmax : {mat("i1")}, {mat("i32")}
      %id = "tt.reduce"(%options) <{{axis = 1 : i32}}> ({{
      ^bb0(%l: i32, %r: i32):
        %m = arith.minsi %l, %r : i32
        tt.reduce.return %m : i32
      }}) : ({mat("i32")}) -> {vec("i32")}
      %winnerbits = tt.bitcast %best : {vec("f32")} -> {vec("i32")}
      %infvec = arith.constant dense<-8388608> : {vec("i32")}
      %empty = arith.cmpi eq, %winnerbits, %infvec : {vec("i32")}
      %safeid = arith.select %empty, %maxvec, %id : {vec("i1")}, {vec("i32")}
      %decoded = arith.shrui %safeid, %onevec : {vec("i32")}
      %outid = arith.select %empty, %maxvec, %decoded : {vec("i1")}, {vec("i32")}
      %origsign = arith.andi %safeid, %onevec : {vec("i32")}
      %sm = arith.muli %origsign, %signvec : {vec("i32")}
      %mag = arith.andi %winnerbits, %maxvec : {vec("i32")}
      %exact = arith.ori %mag, %sm : {vec("i32")}
      %value = tt.bitcast %exact : {vec("i32")} -> {vec("f32")}
      %rank = tt.splat %step : i32 -> {vec("i32")}
      %loc = arith.addi %base, %rank : {vec("i32")}
      %vo = tt.addptr %vp, %loc : {vec("!tt.ptr<f32>")}, {vec("i32")}
      %io = tt.addptr %ip, %loc : {vec("!tt.ptr<i32>")}, {vec("i32")}
      tt.store %vo, %value, %outmask : {vec("!tt.ptr<f32>")}
      tt.store %io, %outid, %outmask : {vec("!tt.ptr<i32>")}
      %idcol = tt.expand_dims %safeid {{axis = 1 : i32}} : {vec("i32")} -> {col("i32")}
      %idmat = tt.broadcast %idcol : {col("i32")} -> {mat("i32")}
      %remove = arith.cmpi eq, %ties, %idmat : {mat("i32")}
      %next = arith.select %remove, %inf, %scores : {mat("i1")}, {mat("f32")}
      scf.yield %next : {mat("f32")}
    }}
    tt.return
  }}
}}
"""
    anchor = "attributes {noinline = false} {\n"
    return ir.split(anchor, 1)[0] + anchor + body
