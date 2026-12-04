"""Verify actual vector machine code against CPU FP32, including signed zero and special values."""

import argparse
import json
import os
import traceback
from functools import lru_cache

import native
import torch
from baselines import write
from freeze import HERE, digest, freeze
from round4_vector.edits import candidate_grid, rewrite

ROOT = HERE / "round4_vector"
VARIANT = os.environ.get("TTIR_VECTOR_VARIANT", "v4_general")
ABI = ["*fp32", "*fp32", "*fp32", "i32"]
SPECIAL_X = [
    0,
    -0.0,
    float("inf"),
    -float("inf"),
    float("nan"),
    1.0e-40,
    -1.0e-40,
    3.0e38,
    -3.0e38,
    1.0,
    -1.0,
    1.0e20,
    -1.0e20,
    1.0e-30,
    -1.0e-30,
    0.5,
]
SPECIAL_Y = [
    -0.0,
    -0.0,
    1.0,
    1.0,
    1.0,
    -1.0e-40,
    1.0e-40,
    3.0e38,
    -3.0e38,
    -1.0,
    1.0,
    -1.0e20,
    1.0e20,
    -1.0e-30,
    1.0e-30,
    0.25,
]


def equal_bits(got, ref):
    nan = torch.isnan(ref)
    assert torch.equal(nan, torch.isnan(got))
    assert torch.equal(got[~nan].view(torch.int32), ref[~nan].view(torch.int32))


@lru_cache
def candidate(n):
    # Reuse exact selection and option boundary from the performance entry.
    original_grid = ((n + 1023) // 1024, 1, 1)
    auto = original_grid[0] >= 65535
    i = 14 if auto else 0
    parent_rec = json.loads(
        (
            HERE / "round3/results/wide_auto_only/main/vector_add" / f"{i:02}.json"
        ).read_text()
    )
    (stage,) = parent_rec["stages"]
    parent = stage["candidate"]
    text = (HERE / parent["file"]).read_text()
    assert digest(text) == parent["ttir"]
    ir = rewrite("vector_add", i, [n], 0, text, VARIANT)
    path = (
        HERE / "round4/ir" / VARIANT / "vector_add" / digest(ir)[:20] / "candidate.ttir"
    )
    freeze(path, ir)
    ck = native.from_file(path, stage["options"], ABI)
    grid = candidate_grid("vector_add", i, [n], 0, original_grid, VARIANT)
    return (
        ck,
        grid,
        dict(
            file=str(path.relative_to(HERE)),
            ttir=digest(ir),
            npubin=digest(ck.kernel),
            options=stage["options"],
            grid=grid,
        ),
    )


def check(n, mode):
    torch.manual_seed(1234)
    storage = torch.full((n + 32,), 123456.0, device="npu", dtype=torch.float32)
    out = storage[16:-16]
    x = torch.randn(n, device="npu")
    y = torch.randn_like(x)
    if mode == "cancel":
        x.mul_(1e20)
        y.copy_(-x)
    elif mode == "constant":
        x.fill_(1.25)
        y.fill_(-0.125)
    elif mode == "special":
        for tensor, values in [(x, SPECIAL_X), (y, SPECIAL_Y)]:
            tensor.copy_(torch.tensor(values, device="npu").repeat((n + 15) // 16)[:n])
    before_x, before_y = x.cpu(), y.cpu()
    ck, grid, info = candidate(n)
    out.fill_(float("nan"))
    ck[grid](x, y, out, n)
    torch.npu.synchronize()
    assert (storage[:16].cpu() == 123456).all() and (
        storage[-16:].cpu() == 123456
    ).all()
    for first in range(0, n, 2**20):
        part = slice(first, first + 2**20)
        equal_bits(out[part].cpu(), before_x[part] + before_y[part])
        equal_bits(x[part].cpu(), before_x[part])
        equal_bits(y[part].cpu(), before_y[part])
    return info


def cases():
    # The top two points also straddle the automatic blockify option threshold.
    old_boundary = (65535 - 1) * 1024
    sizes = [
        1,
        15,
        16,
        17,
        31,
        32,
        63,
        64,
        65,
        1008,
        1023,
        1024,
        1025,
        1040,
        2032,
        2048,
        2064,
        8191,
        8192,
        8193,
        65520,
        65535,
        65536,
        65537,
        65552,
        131071,
        131073,
        262143,
        262145,
        524287,
        524289,
        1048575,
        1048577,
        1048576 + 8192 - 1,
        4194288,
        4194320,
        old_boundary - 1,
        old_boundary,
        old_boundary + 1,
        2**26 - 1,
        2**26 + 1,
    ]
    yield from (
        (n, "random") for n in sorted(set(sizes) | {2**i for i in range(12, 28)})
    )
    for n in [
        16,
        1025,
        65535,
        65537,
        131073,
        524289,
        1048577,
        2**21 + 8191,
        old_boundary + 1,
    ]:
        for mode in ("constant", "cancel", "special"):
            yield n, mode


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("stress", "one"))
    p.add_argument("n", type=int, nargs="?")
    a = p.parse_args()
    native.init()
    torch.set_num_threads(4)
    if a.action == "one":
        assert a.n is not None
        print(
            json.dumps(dict(n=a.n, accuracy=True, stage=check(a.n, "random"))),
            flush=True,
        )
    else:
        for i, (n, mode) in enumerate(cases()):
            dest = (
                ROOT
                / ("stress" if VARIANT == "v4_general" else "stress_" + VARIANT)
                / f"{i:03}.json"
            )
            if dest.exists():
                continue
            try:
                info = check(n, mode)
                result = dict(passed=True, stage=info)
            except Exception:
                result = dict(passed=False, error=traceback.format_exc())
            write(
                dest,
                dict(
                    n=n,
                    mode=mode,
                    device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                    **result,
                ),
            )
            print(i, n, mode, result["passed"], flush=True)
