"""Source launch contracts for the frozen performance matrix. All buffers are allocated before timing."""

import functools
import importlib.util
import json
import math
import sys

import torch
import triton
import triton.language as tl
from freeze import H100_ROOT, HERE, digest

MATRIX = json.loads((HERE / "matrix.json").read_text())["operators"]
F16, F32, I32 = torch.float16, torch.float32, torch.int32


def load(op):
    record = MATRIX[op]
    raw = (H100_ROOT / op / "original_triton.py").resolve()
    assert digest(raw.read_bytes()) == record["source_sha256"]
    path = HERE / "source" / (op + ".py") if "ascend_source_sha256" in record else raw
    if path != raw:
        assert digest(path.read_bytes()) == record["ascend_source_sha256"]
    sys.path.insert(0, str(raw.parent))
    sys.modules.pop("frozen_extension", None)
    try:
        spec = importlib.util.spec_from_file_location("ascend_frozen_" + op, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.pop(0)


@functools.cache
def archived(op):
    return json.loads((H100_ROOT / op / "tmp/manifests/baseline.json").read_text())


def sample(shape, dtype=F16):
    return torch.randn(tuple(shape), device="npu", dtype=dtype)


class Case:
    def __init__(self):
        self.buffers = []
        self.steps = []

    def dest(self, shape, dtype=F16):
        value = torch.empty(math.prod(shape) + 32, dtype=dtype, device="npu")
        view = value[: math.prod(shape)].view(shape)
        self.buffers.append((view, value[math.prod(shape) :]))
        return view

    def clear(self):
        for view, guard in self.buffers:
            view.fill_(
                float("nan")
                if view.dtype.is_floating_point
                else torch.iinfo(view.dtype).min
            )
            guard.fill_(73)

    def add(self, fn, grid, args, options=None):
        options = dict(options or {})
        if math.prod(grid) >= 65535:
            options["enable_auto_blockify"] = True
        self.steps.append((fn, tuple(grid) + (1,) * (3 - len(grid)), args, options))


def large_row_opts(n, limit):
    return dict(multibuffer=False, enable_ubuf_saving=True) if n > limit else {}


def make(op, s, mod, mm_config=None, profile="baseline_v2"):
    c = Case()
    if op == "vector_add":
        (n,) = s
        x, y = sample(s, F32), sample(s, F32)
        out = c.dest(s, F32)
        c.add(mod.add_kernel, (triton.cdiv(n, 1024),), (x, y, out, n, 1024))
        c.inputs = (x, y)
    elif op in ("layer_norm", "layer_norm_backward_dx"):
        m, n = s
        x, w = sample(s), sample((n,))
        y = c.dest(s)
        if op == "layer_norm":
            b = sample((n,))
            mu, inv = c.dest((m,), F32), c.dest((m,), F32)
            c.add(
                mod._layer_norm_fwd_fused, (m,), (x, y, w, b, mu, inv, n, n, 1e-5, 8192)
            )
            c.inputs = (x, w, b)
        else:
            dy = sample(s)
            var, mu = torch.var_mean(x.float(), dim=1, correction=0)
            inv = (var + 1e-5).rsqrt()
            c.add(
                mod.layer_norm_bwd_dx,
                (m,),
                (y, dy, x, w, mu, inv, n, n, triton.next_power_of_2(n)),
                large_row_opts(n, 8192),
            )
            c.inputs = (x, w, dy, mu, inv)
    elif op == "var_mean":
        m, n = s
        x = sample(s, F32)
        v, mu = c.dest((m,), F32), c.dest((m,), F32)
        c.add(mod.var_mean_welford_kernel, (m,), (x, v, mu, m, n, 1, 1024))
        c.inputs = (x,)
    elif op in ("mean", "logsumexp"):
        m, n, k = s
        x = sample(s)
        y = c.dest((m, k))
        manifest = archived(op)
        entry = manifest["mapping"]["x".join(map(str, s))]
        meta = manifest["groups"][entry["group"]]["meta"]
        meta = dict(meta)
        limit = (
            2048
            if op == "logsumexp"
            and profile == "baseline_v3"
            and list(s)
            in [
                [1, 32768, 1],
                [64, 32768, 1],
                [1024, 32768, 1],
                [1, 128, 64],
                [1, 512, 64],
                [1, 2048, 64],
                [1, 8192, 64],
                [16, 2048, 64],
                [16, 8192, 64],
                [256, 512, 64],
                [256, 2048, 64],
                [256, 8192, 64],
            ]
            else 8192
        )
        if op == "logsumexp" and profile == "baseline_tile256" and s == [1, 8192, 64]:
            limit = 256
        if meta.get("TILE_N", 0) * meta.get("TILE_K", 1) > limit:
            meta["TILE_N"] = max(1, limit // meta.get("TILE_K", 1))
            meta["ONE_TILE_PER_CTA"] = meta["TILE_N"] >= n
        if k == 1:
            fn = (
                mod.mean_dim_kernel_inner
                if op == "mean"
                else mod.logsumexp_kernel_inner
            )
            args = (y, x, m, n, meta["TILE_N"], meta["ONE_TILE_PER_CTA"])
        elif "VEC_SIZE" in meta:
            fn = mod.mean_dim_kernel_non_inner_vec
            args = (y, x, m, n, k, meta["BLOCK_SIZE_K"], meta["VEC_SIZE"])
        else:
            fn = (
                mod.mean_dim_kernel_non_inner
                if op == "mean"
                else mod.logsumexp_kernel_non_inner
            )
            args = (
                y,
                x,
                m,
                n,
                k,
                meta["TILE_N"],
                meta["TILE_K"],
                meta["ONE_TILE_PER_CTA"],
            )
        c.add(fn, entry["grid"], args)
        c.inputs = (x,)
    elif op == "sum":
        (n,) = s
        x = sample(s, F32)
        block = triton.next_power_of_2(math.ceil(math.sqrt(n)))
        mid_size = triton.cdiv(n, block)
        mid, out = c.dest((mid_size,), F32), c.dest((1,), F32)
        c.add(mod.sum_kernel_1, (mid_size,), (x, mid, n, block))
        c.add(
            mod.sum_kernel_2,
            (1,),
            (mid, out, mid_size, triton.next_power_of_2(mid_size)),
        )
        c.inputs = (x,)
    elif op == "mm":
        m, n, k = s
        a, b = sample((m, k)), sample((k, n))
        y = c.dest((m, n))
        assert mm_config is not None
        bm, bn, bk, g, w, st = mm_config
        c.add(
            mod.matmul_kernel,
            (triton.cdiv(m, bm) * triton.cdiv(n, bn),),
            (
                a,
                b,
                y,
                m,
                n,
                k,
                *a.stride(),
                *b.stride(),
                *y.stride(),
                bm,
                bn,
                bk,
                g,
                "",
            ),
            dict(num_warps=w, num_stages=st),
        )
        c.inputs = (a, b)
    elif op == "int4_gemm":
        m, n, k = s
        a = sample((m, k))
        p = torch.randint(0, 256, (n, k // 2), device="npu", dtype=torch.int32).to(
            torch.uint8
        )
        scale = torch.rand((k // 128, n), device="npu", dtype=F16)
        z = torch.rand_like(scale) * 15
        y = c.dest((m, n))
        c.add(
            mod._weight_int4pack_mm_kernel,
            (triton.cdiv(m, 16) * triton.cdiv(n, 16),),
            (
                a,
                p,
                scale,
                z,
                y,
                m,
                n,
                k,
                k // 2,
                128,
                k // 128,
                *a.stride(),
                *p.stride(),
                *scale.stride(),
                *z.stride(),
                *y.stride(),
                16,
                16,
                16,
            ),
            dict(multibuffer=False, enable_ubuf_saving=True),
        )
        c.inputs = (a, p, scale, z)
    elif op == "norm_quant":
        m, n = s
        x, r, w = sample(s), sample(s), sample((n,))
        z, q, scale = c.dest(s, F32), c.dest(s, torch.int8), c.dest((m,), F32)
        c.add(
            mod.residual_rms_int8,
            (m,),
            (x, r, w, z, q, scale, n, triton.next_power_of_2(n)),
            large_row_opts(n, 4096),
        )
        c.inputs = (x, r, w)
    elif op == "partial_topk":
        m, n, k = s
        x = sample((m, n), F32)
        chunks = triton.cdiv(n, 1024)
        pv, pi = c.dest((m, chunks, k), F32), c.dest((m, chunks, k), I32)
        v, i = c.dest((m, k), F32), c.dest((m, k), I32)
        c.add(
            mod.partial_select, (m, chunks), (x, pi, pv, pi, n, k, 1024, chunks, False)
        )
        c.add(
            mod.partial_select,
            (m,),
            (pv, pi, v, i, chunks * k, k, triton.next_power_of_2(chunks * k), 1, True),
        )
        c.inputs = (x,)
    elif op == "moe_routing":
        m, e = s
        x, b = sample(s, F32), sample((e,), F32) * 0.05
        g, v, i = c.dest((m, 8), F32), c.dest((m, 8), F32), c.dest((m, 8), I32)
        c.add(
            mod.topk_with_k2_triton,
            (m * 8,),
            (x, b, g, e // 8, 8, e, 8, 1, e // 8, tl.float32),
        )
        c.add(
            mod.group_idx_and_topk_triton,
            (m,),
            (
                x,
                g,
                v,
                i,
                b,
                m,
                8,
                4,
                8,
                e,
                e // 8,
                1.0,
                1,
                e,
                8,
                8,
                8,
                4,
                8,
                8,
                e,
                tl.float32,
                1,
            ),
        )
        c.inputs = (x, b)
    elif op == "attention_dkdv":
        b, h, n, d, causal = s
        sh = (b, h, n, d)
        q, k, v, do = [sample(sh) * 0.5 for _ in range(4)]
        scale = 1 / math.sqrt(d)
        # CPU FP64 saved statistics, head by head to bound memory.
        stats, delta, refk, refv = [], [], [], []
        mask = torch.ones(n, n, dtype=torch.bool).triu(1) if causal else None
        for qq, kk, vv, gg in zip(
            *(t.flatten(0, 1).cpu().double() for t in [q, k, v, do])
        ):
            scores = qq @ kk.T * scale
            if causal:
                scores.masked_fill_(mask, -torch.inf)
            p = scores.softmax(1)
            dp = gg @ vv.T
            dd = (p * dp).sum(1)
            stats.append(scores.logsumexp(1) / math.log(2))
            delta.append(dd)
            refk.append((p * (dp - dd[:, None])).T @ qq * scale)
            refv.append(p.T @ gg)
        lse = torch.stack(stats).float().npu()
        delta = torch.stack(delta).float().npu()
        dk, dv = c.dest(sh), c.dest(sh)
        unused = torch.zeros_like(q)
        block_n = 64 if d == 128 else 128
        c.add(
            mod._attn_bwd_dkdv_only,
            (n // block_n, 1, b * h),
            (
                q,
                (k * (scale / math.log(2))).half(),
                v,
                scale,
                do,
                unused,
                dk,
                dv,
                lse,
                delta,
                *q.stride(),
                h,
                n,
                32,
                block_n,
                128,
                32,
                2,
                d,
                causal,
            ),
        )
        c.inputs = (torch.stack(refk).view(sh), torch.stack(refv).view(sh))
    else:
        raise KeyError(op)
    return c
