"""Adapter for the contiguous FP16 forward LayerNorm matrix in ops-ttir-dev/H100."""

import torch

from ttir_harness import Case


def build(shape, device, seed):
    rows, cols = shape
    if device != "cuda" or rows != 4096 or cols not in range(1024, 15873, 512):
        raise ValueError("expected CUDA and an archived shape (4096, 1024..15872 in steps of 512)")
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=rng, dtype=torch.float16)
    w = torch.rand(cols, generator=rng, dtype=torch.float16)
    b = torch.rand(cols, generator=rng, dtype=torch.float16)
    eps = 1e-5
    var, mean = torch.var_mean(x.double(), dim=1, correction=0)
    rstd = torch.rsqrt(var + eps)
    y = torch.nn.functional.layer_norm(x, (cols,), w, b, eps)
    expected = {"Y": y, "Mean": mean.float(), "Rstd": rstd.float()}
    outputs = {key: torch.empty_like(value, device=device) for key, value in expected.items()}

    def reset():
        for buffer in outputs.values():
            buffer.fill_(float("nan"))

    return Case(
        args=(
            x.to(device),
            outputs["Y"],
            w.to(device),
            b.to(device),
            outputs["Mean"],
            outputs["Rstd"],
            cols,
            cols,
            eps,
            8192,
        ),
        grid=(rows,),
        outputs=outputs,
        expected=expected,
        tolerances={"Y": (0, 0.01), "Mean": (2e-5, 1e-5), "Rstd": (2e-4, 1e-5)},
        options=dict(num_warps=8, num_ctas=1, num_stages=3, enable_fp_fusion=True),
        reset=reset,
    )
