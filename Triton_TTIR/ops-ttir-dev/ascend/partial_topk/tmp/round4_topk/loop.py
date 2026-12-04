"""Bound the compiled program size by keeping K selections in an scf loop."""

import re


def return_winner_bits(ir):
    # R3 local already finds a stable source ID. Retrieve the sign-exact bits
    # from that lane, with the exhausted tail retaining its original -inf.
    for slot in ("", "_u1"):
        fp = re.search(rf"tt.store (%\w+), %best{slot} : !tt.ptr<f32>", ir)
        if not fp:
            continue
        id_ = re.search(
            rf"tt.store %\w+, (%best_id_\d+{slot}) : !tt.ptr<i32>", ir[fp.start() :]
        )[1]
        prefix = f"%raw{slot}"
        lines = f"""  {prefix}_p = tt.addptr %values_5, {id_} : !tt.ptr<f32>, i32
      {prefix}_max = arith.constant 2147483647 : i32
      {prefix}_valid = arith.cmpi ne, {id_}, {prefix}_max : i32
      {prefix}_neg = arith.constant 0xFF800000 : f32
      {prefix}_score = tt.load {prefix}_p, {prefix}_valid, {prefix}_neg : !tt.ptr<f32>
      tt.store {fp[1]}, {prefix}_score : !tt.ptr<f32>"""
        ir = ir[: fp.start()] + lines + ir[fp.end() :]
    return ir


def heads(parent, shape):
    # Read only the head of each sorted K-list; retain its original FP32 bits
    # in the loop and use integer comparisons for the winner's bit-exact value.
    m, n, k = shape
    chunks = (n + 1023) // 1024
    b = 1 << (chunks - 1).bit_length()

    def t(v):
        return f"tensor<{b}x{v}>"

    iv, fv, bv, ip, fp = map(t, ("i32", "f32", "i1", "!tt.ptr<i32>", "!tt.ptr<f32>"))
    result_types = f"({fv}, {iv}, {iv})"
    initial = "%scores = %x0, %indices = %i0, %cursor = %zeros"
    text = f"""    %row = tt.get_program_id x : i32
    %stride = arith.constant {chunks*k} : i32
    %k = arith.constant {k} : i32
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %imax = arith.constant dense<2147483647> : {iv}
    %ninf = arith.constant dense<0xFF800000> : {fv}
    %zeros = arith.constant dense<0> : {iv}
    %ones = arith.constant dense<1> : {iv}
    %num = arith.constant dense<{chunks}> : {iv}
    %ks = arith.constant dense<{k}> : {iv}
    %rowoff = arith.muli %row, %stride : i32
    %outoff = arith.muli %row, %k : i32
    %xbase = tt.addptr %X, %rowoff : !tt.ptr<f32>, i32
    %ibase = tt.addptr %I, %rowoff : !tt.ptr<i32>, i32
    %vbase = tt.addptr %V, %outoff : !tt.ptr<f32>, i32
    %obase = tt.addptr %O, %outoff : !tt.ptr<i32>, i32
    %xx = tt.splat %xbase : !tt.ptr<f32> -> {fp}
    %ii = tt.splat %ibase : !tt.ptr<i32> -> {ip}
    %ids = tt.make_range {{end = {b} : i32, start = 0 : i32}} : {iv}
    %valid = arith.cmpi slt, %ids, %num : {iv}
    %off = arith.muli %ids, %ks : {iv}
    %xp = tt.addptr %xx, %off : {fp}, {iv}
    %ip = tt.addptr %ii, %off : {ip}, {iv}
    %x0 = tt.load %xp, %valid, %ninf : {fp}
    %i0 = tt.load %ip, %valid, %imax : {ip}
    %done:3 = scf.for %step = %zero to %k step %one iter_args({initial}) -> {result_types} : i32 {{
      %bits = tt.bitcast %scores : {fv} -> {iv}
      %mag = arith.andi %bits, %imax : {iv}
      %z = arith.cmpi eq, %mag, %zeros : {iv}
      %norm = arith.select %z, %zeros, %bits : {bv}, {iv}
      %neg = arith.cmpi slt, %norm, %zeros : {iv}
      %flip = arith.select %neg, %imax, %zeros : {bv}, {iv}
      %key = arith.xori %norm, %flip : {iv}
      %max = "tt.reduce"(%key) <{{axis = 0 : i32}}> ({{
      ^bb0(%a: i32, %b: i32):
        %c = arith.maxsi %a, %b : i32
        tt.reduce.return %c : i32
      }}) : ({iv}) -> i32
      %mx = tt.splat %max : i32 -> {iv}
      %match = arith.cmpi eq, %key, %mx : {iv}
      %choices = arith.select %match, %indices, %imax : {bv}, {iv}
      %id = "tt.reduce"(%choices) <{{axis = 0 : i32}}> ({{
      ^bb0(%a: i32, %b: i32):
        %c = arith.minsi %a, %b : i32
        tt.reduce.return %c : i32
      }}) : ({iv}) -> i32
      %win = tt.splat %id : i32 -> {iv}
      %chosen = arith.cmpi eq, %indices, %win : {iv}
      %outbits = arith.select %chosen, %bits, %zeros : {bv}, {iv}
      %selectedbits = "tt.reduce"(%outbits) <{{axis = 0 : i32}}> ({{
      ^bb0(%a: i32, %b: i32):
        %c = arith.ori %a, %b : i32
        tt.reduce.return %c : i32
      }}) : ({iv}) -> i32
      %value = tt.bitcast %selectedbits : i32 -> f32
      %vo = tt.addptr %vbase, %step : !tt.ptr<f32>, i32
      %io = tt.addptr %obase, %step : !tt.ptr<i32>, i32
      tt.store %vo, %value : !tt.ptr<f32>
      tt.store %io, %id : !tt.ptr<i32>
      %incr = arith.select %chosen, %ones, %zeros : {bv}, {iv}
      %next = arith.addi %cursor, %incr : {iv}
      %room = arith.cmpi slt, %next, %ks : {iv}
      %take = arith.andi %room, %chosen : {bv}
      %at = arith.addi %off, %next : {iv}
      %xptr = tt.addptr %xx, %at : {fp}, {iv}
      %iptr = tt.addptr %ii, %at : {ip}, {iv}
      %xnew = tt.load %xptr, %take, %ninf : {fp}
      %inew = tt.load %iptr, %take, %imax : {ip}
      %xstate = arith.select %chosen, %xnew, %scores : {bv}, {fv}
      %istate = arith.select %chosen, %inew, %indices : {bv}, {iv}
      scf.yield %xstate, %istate, %next : {fv}, {iv}, {iv}
    }}
    tt.return
  }}
}}
"""
    anchor = "attributes {noinline = false} {\n"
    return parent.split(anchor, 1)[0] + anchor + text
