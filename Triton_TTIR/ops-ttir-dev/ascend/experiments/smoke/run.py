"""Run the archived Triton Python kernels on Ascend. See --help for individual cases."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import tempfile
import traceback
from importlib.metadata import version
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl
from triton.runtime import driver

H100_ROOT = Path(__file__).resolve().parents[3] / "H100"
F16, F32 = torch.float16, torch.float32


def sample(*shape, dtype=F16):
    return torch.randn(shape).to(dtype)


def output(*shape, dtype=F16):
    fill = float("nan") if dtype.is_floating_point else torch.iinfo(dtype).min
    return torch.full(shape, fill, dtype=dtype).npu()


def check(actual, expected, atol=0.0, rtol=0.0):
    torch.npu.synchronize()
    actual = actual.cpu()
    expected = expected.to(actual.dtype)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def vector_add(src):
    n = 4096
    x, y = sample(n, dtype=F32), sample(n, dtype=F32)
    out = output(n, dtype=F32)
    src.add_kernel[(4,)](x.npu(), y.npu(), out, n, 1024)
    check(out, x + y)


def layer_norm(src):
    m, n = 4096, 1024
    x, w, b = sample(m, n), sample(n), sample(n)
    y, mean, rstd = output(m, n), output(m, dtype=F32), output(m, dtype=F32)
    src._layer_norm_fwd_fused[(m,)](
        x.npu(), y, w.npu(), b.npu(), mean, rstd, n, n, 1e-5, 8192
    )
    var, mu = torch.var_mean(x.float(), dim=1, correction=0)
    inv = (var + 1e-5).rsqrt()
    check(mean, mu, 1e-5, 2e-5)
    check(rstd, inv, 1e-5, 2e-4)
    check(y, (x.float() - mu[:, None]) * inv[:, None] * w + b, 0.005, 0.001)


def layer_norm_backward_dx(src):
    m, n = 4096, 1024
    x, dy, w = sample(m, n), sample(m, n), sample(n)
    var, mu = torch.var_mean(x.float(), dim=1, correction=0)
    inv = (var + 1e-5).rsqrt()
    dx = output(m, n)
    src.layer_norm_bwd_dx[(m,)](
        dx, dy.npu(), x.npu(), w.npu(), mu.npu(), inv.npu(), n, n, 1024
    )
    xhat = (x.float() - mu[:, None]) * inv[:, None]
    wd = dy.float() * w
    ref = (
        wd - xhat * (xhat * wd).mean(1, keepdim=True) - wd.mean(1, keepdim=True)
    ) * inv[:, None]
    check(dx, ref, 0.004, 0.001)


def var_mean(src):
    m, n = 17, 1040
    x = sample(m, n, dtype=F32)
    var, mean = output(m, dtype=F32), output(m, dtype=F32)
    src.var_mean_welford_kernel[(m,)](x.npu(), var, mean, m, n, 1, 1024)
    ref_var, ref_mean = torch.var_mean(x.double(), dim=1, correction=1)
    check(var, ref_var, 1e-6, 1e-5)
    check(mean, ref_mean, 1e-6, 1e-5)


def mean(src):
    m, n = 64, 1008
    x = sample(m, n)
    out = output(m)
    src.mean_dim_kernel_inner[(m,)](out, x.npu(), m, n, 1024, True)
    check(out, x.float().mean(1), 6e-5, 0.001)
    for k in (64, 1024):
        m, n = 4, 32
        x = sample(m, n, k)
        out = output(m, k)
        if k == 64:
            src.mean_dim_kernel_non_inner[(m, 2)](out, x.npu(), m, n, k, 32, 32, True)
        else:
            src.mean_dim_kernel_non_inner_vec[(m, 1)](out, x.npu(), m, n, k, 128, 8)
        check(out, x.float().mean(1), 1e-4, 0.001)


def sum_op(src):
    n, block = 4096, 64
    x = sample(n, dtype=F32)
    mid, out = output(64, dtype=F32), output(1, dtype=F32)
    src.sum_kernel_1[(64,)](x.npu(), mid, n, block)
    src.sum_kernel_2[(1,)](mid, out, 64, 64)
    check(mid, x.double().view(-1, block).sum(1), 1e-5, 1e-5)
    check(out, x.double().sum().view(1), 3e-5, 1e-5)


def logsumexp(src):
    m, n = 64, 1008
    x = sample(m, n)
    out = output(m)
    src.logsumexp_kernel_inner[(m,)](out, x.npu(), m, n, 1024, True)
    check(out, x.float().logsumexp(1), 0.004, 0.0001)
    m, n, k = 4, 128, 64
    x = sample(m, n, k)
    out = output(m, k)
    src.logsumexp_kernel_non_inner[(m, 2)](out, x.npu(), m, n, k, 32, 32, False)
    check(out, x.float().logsumexp(1), 0.004, 0.0001)


def mm(src):
    n = 256
    a, b = sample(n, n), sample(n, n)
    out = output(n, n)
    src.matmul_kernel[(16,)](
        a.npu(), b.npu(), out, n, n, n, n, 1, n, 1, n, 1, 64, 64, 32, 8, ""
    )
    check(out, a.float() @ b.float(), 0.004, 0.001)


def int4_gemm(src):
    m, n, k, group = 16, 64, 256, 128
    a = sample(m, k)
    packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
    scale = torch.rand(k // group, n).half()
    zero = torch.rand(k // group, n).mul(15).half()
    out = output(m, n)
    src._weight_int4pack_mm_kernel[(triton.cdiv(m, 16) * triton.cdiv(n, 16),)](
        a.npu(),
        packed.npu(),
        scale.npu(),
        zero.npu(),
        out,
        m,
        n,
        k,
        k // 2,
        group,
        k // group,
        *a.stride(),
        *packed.stride(),
        *scale.stride(),
        *zero.stride(),
        *out.stride(),
        16,
        16,
        16,
        multibuffer=False,
        enable_ubuf_saving=True,
    )
    unpack = torch.stack([packed & 15, packed >> 4], dim=-1).reshape(n, k).T
    weight = (
        (unpack.float() - zero.float().repeat_interleave(group, 0))
        * scale.float().repeat_interleave(group, 0)
    ).half()
    check(out, a.double() @ weight.double(), 0.025, 0.002)


def partial_topk(src):
    m, n, k, block = 2, 4096, 8, 1024
    x = sample(m, n, dtype=F32)
    x[:, [1, 1024, 2049]] = 8.0  # equal winners span local blocks
    chunks = triton.cdiv(n, block)
    vals = output(m, chunks, k, dtype=F32)
    ids = output(m, chunks, k, dtype=torch.int32)
    out, idx = output(m, k, dtype=F32), output(m, k, dtype=torch.int32)
    src.partial_select[(m, chunks)](x.npu(), ids, vals, ids, n, k, block, chunks, False)
    src.partial_select[(m, 1)](vals, ids, out, idx, chunks * k, k, chunks * k, 1, True)
    order = x.argsort(dim=1, descending=True, stable=True)[:, :k]
    check(idx, order)
    check(out, x.gather(1, order))


def norm_quant(src):
    m, n = 8, 1024
    x, r, w = sample(m, n), sample(m, n), sample(n)
    x[0].zero_()
    r[0].zero_()
    x[1].fill_(1.0)
    r[1].zero_()
    # The third row has mean(z*z) + eps equal to 1 in FP32.
    # Its leading lanes exercise exact half-integer ties in both directions.
    x[2].fill_(1.0)
    r[2].zero_()
    r[2, -1] = -0.00513458251953125
    w[:5] = torch.tensor([0.5, -0.5, 2.5, -2.5, 127.0])
    z, q, s = (
        output(m, n, dtype=F32),
        output(m, n, dtype=torch.int8),
        output(m, dtype=F32),
    )
    src.residual_rms_int8[(m,)](x.npu(), r.npu(), w.npu(), z, q, s, n, n)
    ref_z = x.double() + r.double()
    y = ref_z * w * (ref_z.square().mean(1, keepdim=True) + 1e-5).rsqrt()
    amax = y.abs().amax(1)
    scales = torch.where(amax > 0, amax / 127.0, 1.0)
    check(z, ref_z)
    check(s, scales, 1e-9, 3e-5)
    codes = q.cpu()
    target = (y / scales[:, None]).round().clamp(-127, 127)
    diff = (codes.double() - target).abs()
    # These are the FP64 code and reconstruction bounds in the archived experiment.
    assert codes.min().item() >= -127 and diff.max().item() <= 1
    err = (codes.double() * s.cpu().double()[:, None] - y).abs()
    limit = 0.501 * scales[:, None] + 3e-5 * amax[:, None] + 1e-7
    assert torch.all(err <= limit)
    assert codes[2, :4].tolist() == [0, 0, 2, -2]
    return {
        "max_int8_code_error_vs_fp64": diff.max().item(),
        "different_codes_vs_fp64": int(diff.count_nonzero()),
        "exact_half_ties": codes[2, :4].tolist(),
    }


def moe_routing(src):
    m, e = 16, 256
    x, bias = sample(m, e, dtype=F32), 0.05 * sample(e, dtype=F32)
    xdev, bdev = x.npu(), bias.npu()
    groups, weights, ids = (
        output(m, 8, dtype=F32),
        output(m, 8, dtype=F32),
        output(m, 8, dtype=torch.int32),
    )
    src.topk_with_k2_triton[(m * 8,)](
        xdev, bdev, groups, e // 8, 8, e, 8, 1, e // 8, tl.float32
    )
    src.group_idx_and_topk_triton[(m,)](
        xdev,
        groups,
        weights,
        ids,
        bdev,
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
    )
    prob = x.sigmoid()
    score = prob + bias
    group_scores = score.view(m, 8, -1).topk(2).values.sum(-1)
    chosen = group_scores.argsort(dim=1, descending=True, stable=True)[:, :4]
    mask = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(1, chosen, True)
    ranking = score.masked_fill(~mask.repeat_interleave(e // 8, 1), -torch.inf)
    ref_ids = ranking.argsort(dim=1, descending=True, stable=True)[:, :8]
    ref_w = prob.gather(1, ref_ids)
    check(groups, group_scores, 2e-6, 1e-5)
    check(ids, ref_ids)
    check(weights, ref_w / ref_w.sum(1, keepdim=True), 2e-6, 1e-5)


def attention_dkdv(src):
    b, h, n, d = 1, 4, 128, 64
    shape = (b, h, n, d)
    q, k, v, do = (sample(*shape) * 0.5 for _ in range(4))
    scale = 1.0 / math.sqrt(d)
    for causal in (False, True):
        qk = (q.double() @ k.double().transpose(-1, -2)) * scale
        if causal:
            qk.masked_fill_(torch.ones(n, n, dtype=torch.bool).triu(1), -torch.inf)
        p = qk.softmax(-1)
        dp = do.double() @ v.double().transpose(-1, -2)
        delta = (p * dp).sum(-1)
        ds = p * (dp - delta[..., None])
        dq, dk, dv = (output(*shape) for _ in range(3))
        src._attn_bwd_dkdv_only[(n // 128, 1, b * h)](
            q.npu(),
            (k * (scale / math.log(2))).npu(),
            v.npu(),
            scale,
            do.npu(),
            dq,
            dk,
            dv,
            (qk.logsumexp(-1) / math.log(2)).float().npu(),
            delta.float().npu(),
            *q.stride(),
            h,
            n,
            32,
            128,
            128,
            32,
            2,
            d,
            causal,
        )
        check(dk, ds.transpose(-1, -2) @ q.double() * scale, 0.008, 0.03)
        check(dv, p.transpose(-1, -2) @ do.double(), 0.008, 0.03)


CASES = {
    fn.__name__: fn
    for fn in (
        vector_add,
        layer_norm,
        layer_norm_backward_dx,
        var_mean,
        mean,
        logsumexp,
        mm,
        int4_gemm,
        partial_topk,
        norm_quant,
        moe_routing,
        attention_dkdv,
    )
}
CASES["sum"] = sum_op


# Each edit redirects a single vendor math API in a temporary module.
MATH_PORTS = {
    "norm_quant": (
        "tl.extra.cuda.libdevice.nearbyint(q)",
        "tl.extra.cann.libdevice.rint(q)",
    ),
    "moe_routing": (
        "from triton.language.extra.cuda import libdevice",
        "from triton.language.extra.cann import libdevice",
    ),
}


def load_source(op, path, use_ascend_math, scratch, record):
    if use_ascend_math and op in MATH_PORTS:
        old, new = MATH_PORTS[op]
        content = path.read_text()
        if content.count(old) != 1:
            raise ValueError(f"Unexpected source for {op}: {old}")
        path = Path(scratch) / (op + "_ascend.py")
        path.write_text(content.replace(old, new))
        record.update(
            replacement=[old, new],
            port_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    spec = importlib.util.spec_from_file_location("smoke_" + op, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "ops", nargs="*", help=f"Default: all. Available: {', '.join(CASES)}"
    )
    parser.add_argument(
        "--ascend-math",
        action="store_true",
        help="Use Ascend math for norm_quant and moe_routing",
    )
    parser.add_argument(
        "--json", type=Path, help="Write results, including errors, after each operator"
    )
    args = parser.parse_args()
    ops = args.ops or list(CASES)
    if set(ops) - CASES.keys():
        parser.error("Unknown operator")
    torch.set_num_threads(4)
    report = dict(
        target=str(driver.active.get_current_target()),
        visible_devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        triton=triton.__version__,
        flagtree=version("flagtree"),
        cache="fresh temporary directory per invocation",
        seed=42,
        ascend_math=args.ascend_math,
        cases={},
    )
    print(report, flush=True)
    for op in ops:
        torch.manual_seed(42)
        path = (H100_ROOT / op / "original_triton.py").resolve()
        record = dict(
            file=str(path.relative_to(H100_ROOT)),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        sys.path.insert(0, str(path.parent))
        sys.modules.pop("frozen_extension", None)
        try:
            with tempfile.TemporaryDirectory() as scratch:
                mod = load_source(op, path, args.ascend_math, scratch, record)
                details = CASES[op](mod)
                if details:
                    record.update(details)
            record["status"] = "PASS"
        except Exception:
            record.update(status="FAIL", error=traceback.format_exc())
            print(record["error"], flush=True)
        finally:
            sys.path.pop(0)
        print(op, record["status"], flush=True)
        report["cases"][op] = record
        if args.json:
            args.json.write_text(json.dumps(report, indent=2) + "\n")
    return int(any(x["status"] != "PASS" for x in report["cases"].values()))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="ascend-smoke-cache-") as cache:
        os.environ["TRITON_CACHE_DIR"] = cache
        sys.exit(main())
