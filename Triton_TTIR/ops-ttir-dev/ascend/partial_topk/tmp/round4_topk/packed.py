"""Single-reduction packed stable FP32/id comparison with lossless sign-of-zero."""


def packed(parent, shape, stage):
    _, n, k = shape
    chunks = (n + 1023) // 1024
    width = (1 << ((chunks * k - 1).bit_length())) if stage else 1024
    stride = chunks * k if stage else n
    outchunks = 1 if stage else chunks
    i = f"tensor<{width}xi32>"
    w = f"tensor<{width}xi64>"
    b = f"tensor<{width}xi1>"
    f = f"tensor<{width}xf32>"
    ip = f"tensor<{width}x!tt.ptr<i32>>"
    fp = f"tensor<{width}x!tt.ptr<f32>>"
    sentinel = ((-0x7F800001) << 32) | 1
    lines = [f"""    %row = tt.get_program_id x : i32
    %chunk = tt.get_program_id y : i32
    %stride = arith.constant {stride} : i32
    %width = arith.constant {width} : i32
    %outchunks = arith.constant {outchunks} : i32
    %k = arith.constant {k} : i32
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %s32 = arith.constant 32 : i64
    %s1 = arith.constant 1 : i64
    %smax = arith.constant 2147483647 : i32
    %imin = arith.constant -2147483648 : i32
    %zeros = arith.constant dense<0> : {i}
    %imax = arith.constant dense<2147483647> : {i}
    %sign = arith.constant dense<-2147483648> : {i}
    %sz = arith.constant dense<31> : {i}
    %w32 = arith.constant dense<32> : {w}
    %w1 = arith.constant dense<1> : {w}
    %ninf = arith.constant dense<0xFF800000> : {f}
    %rowoff = arith.muli %row, %stride : i32
    %xbase = tt.addptr %X, %rowoff : !tt.ptr<f32>, i32
    %lane = tt.make_range {{end = {width} : i32, start = 0 : i32}} : {i}
    %start = arith.muli %chunk, %width : i32
    %startvec = tt.splat %start : i32 -> {i}
    %col = arith.addi %lane, %startvec : {i}
    %length = tt.splat %stride : i32 -> {i}
    %valid = arith.cmpi slt, %col, %length : {i}
    %xp = tt.splat %xbase : !tt.ptr<f32> -> {fp}
    %xa = tt.addptr %xp, %col : {fp}, {i}
    %values = tt.load %xa, %valid, %ninf : {fp}
    %outrow = arith.muli %row, %outchunks : i32
    %outchunk = arith.addi %outrow, %chunk : i32
    %outoff = arith.muli %outchunk, %k : i32
    %vo = tt.addptr %V, %outoff : !tt.ptr<f32>, i32
    %io = tt.addptr %O, %outoff : !tt.ptr<i32>, i32"""]
    if stage:
        lines.append(f"""    %ibase = tt.addptr %I, %rowoff : !tt.ptr<i32>, i32
    %ip = tt.splat %ibase : !tt.ptr<i32> -> {ip}
    %ia = tt.addptr %ip, %col : {ip}, {i}
    %ids = tt.load %ia, %valid, %imax : {ip}""")
    else:
        lines.append(f"    %ids = arith.select %valid, %col, %imax : {b}, {i}")
    lines.append(f"""    %bits = tt.bitcast %values : {f} -> {i}
    %mag = arith.andi %bits, %imax : {i}
    %iszero = arith.cmpi eq, %mag, %zeros : {i}
    %norm = arith.select %iszero, %zeros, %bits : {b}, {i}
    %neg = arith.cmpi slt, %norm, %zeros : {i}
    %flip = arith.select %neg, %imax, %zeros : {b}, {i}
    %key = arith.xori %norm, %flip : {i}
    %origsign = arith.shrui %bits, %sz : {i}
    %rev = arith.subi %imax, %ids : {i}
    %rv = arith.extui %rev : {i} to {w}
    %lo = arith.shli %rv, %w1 : {w}
    %sg = arith.extui %origsign : {i} to {w}
    %detail = arith.ori %lo, %sg : {w}
    %hi = arith.extsi %key : {i} to {w}
    %order = arith.shli %hi, %w32 : {w}
    %initial = arith.ori %order, %detail : {w}
    %empty = arith.constant dense<{sentinel}> : {w}
    %done = scf.for %step = %zero to %k step %one iter_args(%current = %initial) -> ({w}) : i32 {{
      %win = "tt.reduce"(%current) <{{axis = 0 : i32}}> ({{
      ^bb0(%l: i64, %r: i64):
        %m = arith.maxsi %l, %r : i64
        tt.reduce.return %m : i64
      }}) : ({w}) -> i64
      %hiwin = arith.shrsi %win, %s32 : i64
      %winkey = arith.trunci %hiwin : i64 to i32
      %negwin = arith.cmpi slt, %winkey, %zero : i32
      %unflip = arith.select %negwin, %smax, %zero : i32
      %fpbits = arith.xori %winkey, %unflip : i32
      %signbit64 = arith.andi %win, %s1 : i64
      %signbit = arith.trunci %signbit64 : i64 to i32
      %sg = arith.muli %signbit, %imin : i32
      %exact = arith.ori %fpbits, %sg : i32
      %value = tt.bitcast %exact : i32 -> f32
      %idshift = arith.shrui %win, %s1 : i64
      %idlow = arith.trunci %idshift : i64 to i32
      %idrev = arith.andi %idlow, %smax : i32
      %id = arith.subi %smax, %idrev : i32
      %vout = tt.addptr %vo, %step : !tt.ptr<f32>, i32
      %iout = tt.addptr %io, %step : !tt.ptr<i32>, i32
      tt.store %vout, %value : !tt.ptr<f32>
      tt.store %iout, %id : !tt.ptr<i32>
      %wvec = tt.splat %win : i64 -> {w}
      %match = arith.cmpi eq, %current, %wvec : {w}
      %next = arith.select %match, %empty, %current : {b}, {w}
      scf.yield %next : {w}
    }}
    tt.return
  }}
}}""")
    # -inf with INT_MAX and sign bit one is the exhausted local tuple.
    sentinel = ((-0x7F800001) << 32) | 1
    lines[-1] = (
        lines[-1]
        .replace("-9187343244130779135", str(sentinel))
        .replace("%sg = arith.muli", "%sgmask = arith.muli")
        .replace("%fpbits, %sg : i32", "%fpbits, %sgmask : i32")
    )
    anchor = "attributes {noinline = false} {\n"
    return parent.split(anchor, 1)[0] + anchor + "\n".join(lines) + "\n"
