"""Exercise the measured RNE instruction sequence on all clamped FP32 decision boundaries."""

import json
import os

import native
import torch
from baselines import write
from freeze import HERE, digest, freeze

ROOT = HERE / "round3_linear/rounding"
STEM = HERE / "round3/results/bounded_rne/main/norm_quant/01.json"


def main():
    stage = json.loads(STEM.read_text())["stages"][0]["candidate"]
    ir = (HERE / stage["file"]).read_text()
    assert digest(ir) == stage["ttir"]
    first = ir.index("    %rne_bias = ")
    stop = ir.index("\n", ir.index("    %q_53 = ", first))
    sequence = ir[first:stop].splitlines()
    sequence[-1] = sequence[-1].split(" loc(")[0]
    module = """module attributes {hacc.target = #hacc.target<"Ascend910_9382">} {
  tt.func public @test_bounded_rne(%X: !tt.ptr<f32>, %Q: !tt.ptr<i8>) {
    %offset = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %xbase = tt.splat %X : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %qbase = tt.splat %Q : !tt.ptr<i8> -> tensor<1024x!tt.ptr<i8>>
    %xptr = tt.addptr %xbase, %offset : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %qptr = tt.addptr %qbase, %offset : tensor<1024x!tt.ptr<i8>>, tensor<1024xi32>
    %q_35 = tt.load %xptr : tensor<1024x!tt.ptr<f32>>
"""
    module += "\n".join(sequence) + """
    tt.store %qptr, %q_53 : tensor<1024x!tt.ptr<i8>>
    tt.return
  }
}
"""
    path = ROOT / "probe.ttir"
    freeze(path, module)
    ck = native.from_file(path, {}, ["*fp32", "*i8"])
    ties = torch.arange(-127, 127, dtype=torch.float32) + 0.5
    below = torch.nextafter(ties, torch.full_like(ties, -float("inf")))
    above = torch.nextafter(ties, torch.full_like(ties, float("inf")))
    values = torch.cat(
        [
            below,
            ties,
            above,
            torch.arange(-127, 128, dtype=torch.float32),
            torch.tensor([-0.0]),
        ]
    )
    padded = torch.nn.functional.pad(values, (0, 1024 - len(values)))
    q = torch.empty(1024, device="npu", dtype=torch.int8)
    x = padded.npu()
    ck[(1, 1, 1)](x, q)
    actual = q.cpu()[: len(values)]
    oracle = values.double().round().to(torch.int8)
    bad = (actual != oracle).nonzero().flatten()
    write(
        ROOT / "result.json",
        dict(
            test_count=len(values),
            ties=len(ties),
            below=len(below),
            above=len(above),
            integers_and_negative_zero=256,
            mismatches=[
                dict(x=float(values[i]), expected=int(oracle[i]), actual=int(actual[i]))
                for i in bad
            ],
            passed=len(bad) == 0,
            source=stage,
            probe_ttir=digest(module),
            probe_npubin=digest(ck.kernel),
            device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        ),
    )
    assert not len(bad)


if __name__ == "__main__":
    torch.set_num_threads(4)
    native.init()
    main()
