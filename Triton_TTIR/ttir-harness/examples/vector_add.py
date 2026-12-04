"""Single-kernel example with a partial final tile and an independent CPU oracle."""

import torch
import triton
import triton.language as tl

from ttir_harness import Case


@triton.jit
def vector_add(x, y, out, n: tl.constexpr, block: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    valid = offsets < n
    first = tl.load(x + offsets, valid, other=0)
    second = tl.load(y + offsets, valid, other=0)
    tl.store(out + offsets, first + second, valid)


def build(shape, device, seed):
    (n,) = shape
    if n <= 0:
        raise ValueError("vector_add requires one positive dimension")
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(n, generator=rng, dtype=torch.float32)
    y = torch.randn(n, generator=rng, dtype=torch.float32)
    out = torch.empty_like(x, device=device)
    block = 256
    return Case(
        args=(x.to(device), y.to(device), out, n, block),
        grid=(triton.cdiv(n, block),),
        outputs={"sum": out},
        expected={"sum": x + y},
        tolerances={"sum": (1e-6, 1e-6)},
        reset=lambda: out.fill_(float("nan")),
    )
