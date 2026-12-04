"""Find the winner from summaries of short contiguous lists, refreshing only the winning list."""


def emit(ir, shape, width=32):
    _, n, k = shape
    chunks = (n + 1023) // 1024
    g = 1024 // width
    anchor = "attributes {noinline = false} {"
    I, F, B = [f"tensor<1024x{x}>" for x in ("i32", "f32", "i1")]
    GI, GF, GB = [f"tensor<{g}x{x}>" for x in ("i32", "f32", "i1")]
    WI, WF, WB = [f"tensor<{width}x{x}>" for x in ("i32", "f32", "i1")]
    MI, MF, MB = [f"tensor<{g}x{width}x{x}>" for x in ("i32", "f32", "i1")]

    def reduce(out, v, tensor, rty, axis, dt, op):
        return (
            f'    %{out} = "tt.reduce"(%{v}) <{{axis={axis} : i32}}> ({{\n'
            f"    ^bb0(%l:{dt},%r:{dt}):\n"
            f"      %reduced_{out} = arith.{op} %l,%r : {dt}\n"
            f"      tt.reduce.return %reduced_{out} : {dt}\n"
            f"    }}) : ({tensor}) -> {rty}\n"
            f""
        )

    body = f"""
    %row=tt.get_program_id x : i32
    %chunk=tt.get_program_id y : i32
    %k=arith.constant {k} : i32
    %n=arith.constant {n} : i32
    %d=arith.constant 1024 : i32
    %ng=arith.constant {chunks} : i32
    %w=arith.constant {width} : i32
    %one=arith.constant 1 : i32
    %z=arith.constant 0 : i32
    %imax=arith.constant 2147483647 : i32
    %signbit=arith.constant -2147483648 : i32
    %begin=arith.muli %chunk,%d : i32
    %readrow=arith.muli %row,%n : i32
    %start=arith.addi %readrow,%begin : i32
    %xp=tt.addptr %X,%start : !tt.ptr<f32>,i32
    %xps=tt.splat %xp : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %lanes=tt.make_range {{start=0 : i32,end=1024 : i32}} : {I}
    %src=tt.addptr %xps,%lanes : tensor<1024x!tt.ptr<f32>>,{I}
    %bv=tt.splat %begin : i32 -> {I}
    %end=tt.splat %n : i32 -> {I}
    %indices=arith.addi %bv,%lanes : {I}
    %mask=arith.cmpi slt,%indices,%end : {I}
    %nf=arith.constant dense<0xFF800000> : {F}
    %scores=tt.load %src,%mask,%nf : tensor<1024x!tt.ptr<f32>>
    %raw=tt.bitcast %scores : {F} -> {I}
    %zeros=arith.constant dense<0> : {I}
    %ones=arith.constant dense<1> : {I}
    %neg=arith.cmpi slt,%raw,%zeros : {I}
    %sign=arith.select %neg,%ones,%zeros : {B},{I}
    %dbl=arith.shli %lanes,%ones : {I}
    %code=arith.ori %dbl,%sign : {I}
    %mx=arith.constant dense<2147483647> : {I}
    %codes=arith.select %mask,%code,%mx : {B},{I}
    %smat=tt.reshape %scores : {F} -> {MF}
    %imat=tt.reshape %codes : {I} -> {MI}
"""
    body += reduce("top", "smat", MF, GF, 1, "f32", "maxnumf")
    body += f"""    %col=tt.expand_dims %top {{axis=1 : i32}} : {GF} -> tensor<{g}x1xf32>
    %topmat=tt.broadcast %col : tensor<{g}x1xf32> -> {MF}
    %match=arith.cmpf oeq,%topmat,%smat : {MF}
    %mmax=arith.constant dense<2147483647> : {MI}
    %candidates=arith.select %match,%imat,%mmax : {MB},{MI}
"""
    body += reduce("ids", "candidates", MI, GI, 1, "i32", "minsi")
    body += f"""    %gid=tt.make_range {{start=0 : i32,end={g} : i32}} : {GI}
    %within=tt.make_range {{start=0 : i32,end={width} : i32}} : {WI}
    %gmax=arith.constant dense<2147483647> : {GI}
    %wmax=arith.constant dense<2147483647> : {WI}
    %wnf=arith.constant dense<0xFF800000> : {WF}
    %outrow=arith.muli %row,%ng : i32
    %outgroup=arith.addi %outrow,%chunk : i32
    %outoff=arith.muli %outgroup,%k : i32
    %v=tt.addptr %V,%outoff : !tt.ptr<f32>,i32
    %o=tt.addptr %O,%outoff : !tt.ptr<i32>,i32
    %pend:2=scf.for %rank=%z to %k step %one iter_args(%heads=%top,%ties=%ids) -> ({GF},{GI}) : i32 {{
"""
    body += reduce("best", "heads", GF, "f32", 0, "f32", "maxnumf")
    body += f"""      %be=tt.splat %best : f32 -> {GF}
      %match2=arith.cmpf oeq,%heads,%be : {GF}
      %choices=arith.select %match2,%ties,%gmax : {GB},{GI}
"""
    body += reduce("win", "choices", GI, "i32", 0, "i32", "minsi")
    body += f"""      %valid=arith.cmpi ne,%win,%imax : i32
      %safe=arith.select %valid,%win,%z : i32
      %rel=arith.shrui %safe,%one : i32
      %idx=arith.addi %begin,%rel : i32
      %outid=arith.select %valid,%idx,%imax : i32
      %sg=arith.andi %win,%one : i32
      %sgbits=arith.muli %sg,%signbit : i32
      %bestbits=tt.bitcast %best : f32 -> i32
      %mag=arith.andi %bestbits,%imax : i32
      %bits=arith.ori %mag,%sgbits : i32
      %value=tt.bitcast %bits : i32 -> f32
      %vptr=tt.addptr %v,%rank : !tt.ptr<f32>,i32
      %optr=tt.addptr %o,%rank : !tt.ptr<i32>,i32
      tt.store %vptr,%value : !tt.ptr<f32>
      tt.store %optr,%outid : !tt.ptr<i32>
      %unit=arith.divsi %rel,%w : i32
      %unitbase=arith.muli %unit,%w : i32
      %uv=tt.splat %unitbase : i32 -> {WI}
      %look=arith.addi %uv,%within : {WI}
      %lval=tt.gather %scores[%look] {{axis=0 : i32}} : ({F},{WI}) -> {WF}
      %lid=tt.gather %codes[%look] {{axis=0 : i32}} : ({I},{WI}) -> {WI}
      %bw=tt.splat %best : f32 -> {WF}
      %iw=tt.splat %win : i32 -> {WI}
      %lower=arith.cmpf olt,%lval,%bw : {WF}
      %equal=arith.cmpf oeq,%lval,%bw : {WF}
      %after=arith.cmpi sgt,%lid,%iw : {WI}
      %tied=arith.andi %equal,%after : {WB}
      %rem=arith.ori %tied,%lower : {WB}
      %remainv=arith.select %rem,%lval,%wnf : {WB},{WF}
"""
    body += reduce("newbest", "remainv", WF, "f32", 0, "f32", "maxnumf")
    body += f"""      %nv=tt.splat %newbest : f32 -> {WF}
      %eq=arith.cmpf oeq,%nv,%lval : {WF}
      %legal=arith.andi %eq,%rem : {WB}
      %q=arith.select %legal,%lid,%wmax : {WB},{WI}
"""
    body += reduce("newid", "q", WI, "i32", 0, "i32", "minsi")
    body += f"""      %u=tt.splat %unit : i32 -> {GI}
      %active=arith.cmpi eq,%u,%gid : {GI}
      %newheads=tt.splat %newbest : f32 -> {GF}
      %newids=tt.splat %newid : i32 -> {GI}
      %hv=arith.select %active,%newheads,%heads : {GB},{GF}
      %ht=arith.select %active,%newids,%ties : {GB},{GI}
      scf.yield %hv,%ht : {GF},{GI}
    }}
    tt.return
  }}
}}
"""
    return ir.split(anchor)[0] + anchor + body
