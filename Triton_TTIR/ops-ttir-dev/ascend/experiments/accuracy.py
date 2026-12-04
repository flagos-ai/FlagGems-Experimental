"""Independent CPU references for finite full-matrix inputs; inspect every output and guard."""

import torch


def verify(op, shape, c):
    torch.npu.synchronize()
    actual = [v.cpu() for v, g in c.buffers]
    assert all((g.cpu() == 73).all() for _, g in c.buffers)
    inputs = [v.cpu() for v in c.inputs]
    errors = []

    def close(got, ref, atol, rtol):
        got = got.double()
        ref = ref.double()
        torch.testing.assert_close(got, ref, atol=atol, rtol=rtol)
        errors.append(float((got - ref).abs().max()))

    if op == "vector_add":
        x, y = inputs
        # Stream chunks to avoid allocating several full FP64 arrays.
        for a, b, z in zip(
            x.split(1 << 20), y.split(1 << 20), actual[0].split(1 << 20)
        ):
            assert torch.equal(a + b, z)
        errors = [0.0]
    elif op in ("layer_norm", "layer_norm_backward_dx"):
        x, w = inputs[:2]
        for off in range(0, x.shape[0], 32):
            sl = slice(off, off + 32)
            xx = x[sl].double()
            if op == "layer_norm":
                var, mu = torch.var_mean(xx, dim=1, correction=0)
                inv = (var + 1e-5).rsqrt()
                close(actual[1][sl], mu, 1e-5, 2e-5)
                close(actual[2][sl], inv, 1e-5, 2e-4)
                close(
                    actual[0][sl],
                    (xx - mu[:, None]) * inv[:, None] * w + inputs[2],
                    0.01,
                    0,
                )
            else:
                dy, mu, inv = inputs[2:]
                xhat = (xx - mu[sl, None]) * inv[sl, None]
                wd = w * dy[sl].double()
                ref = (
                    wd
                    - xhat * (xhat * wd).mean(1, keepdim=True)
                    - wd.mean(1, keepdim=True)
                ) * inv[sl, None]
                close(actual[0][sl], ref, 0.01, 0.01)
                assert (
                    (actual[0][sl] - ref).square().mean()
                    / (ref.square().mean() + 1e-30)
                ).sqrt() < 0.003
    elif op == "var_mean":
        for off in range(0, shape[0], 32):
            sl = slice(off, off + 32)
            v, mu = torch.var_mean(inputs[0][sl].double(), dim=1, correction=1)
            close(actual[0][sl], v, 2e-6, 0.0002)
            close(actual[1][sl], mu, 2e-5, 2e-5)
    elif op in ("mean", "logsumexp"):
        x = inputs[0]
        rows = max(1, (2**20) // (shape[1] * shape[2]))
        for a, y in zip(x.split(rows), actual[0].split(rows)):
            ref = a.double().mean(1) if op == "mean" else a.double().logsumexp(1)
            close(y, ref, 0.002, 0.002 if op == "mean" else 0.001)
    elif op == "sum":
        x = inputs[0]
        block = c.steps[0][2][-1]
        total = l1 = 0.0
        for j in range(0, len(actual[0]), 1024):
            data = x[j * block : (j + 1024) * block].double()
            data = torch.nn.functional.pad(data, (0, (-len(data)) % block)).view(
                -1, block
            )
            ref = data.sum(1)
            abs_sum = data.abs().sum(1)
            delta = (actual[0][j : j + len(ref)].double() - ref).abs()
            assert (delta <= 2e-5 + 2e-6 * abs_sum).all()
            total += ref.sum().item()
            l1 += abs_sum.sum().item()
        close(actual[1], torch.tensor([total], dtype=torch.double), 2e-5 + 2e-6 * l1, 0)
    elif op == "mm":
        a, b = inputs
        close(actual[0], (a.float() @ b.float()).half(), 0.01, 0.001)
    elif op == "int4_gemm":
        a, packed, scale, zero = inputs
        for off in range(0, shape[1], 256):
            sl = slice(off, off + 256)
            p = packed[sl]
            weight = torch.stack([p & 15, p >> 4], dim=-1).flatten(1).T
            weight = (
                (weight.float() - zero[:, sl].float().repeat_interleave(128, 0))
                * scale[:, sl].float().repeat_interleave(128, 0)
            ).half()
            close(actual[0][:, sl], (a.double() @ weight.double()).half(), 0.035, 0.003)
    elif op == "attention_dkdv":
        for got, ref in zip(actual, inputs):
            close(got, ref, 0.008, 0.03)
    elif op == "moe_routing":
        x, bias = inputs
        z = 0.5 * torch.tanh(0.5 * x) + 0.5
        score = z + bias
        groups = score.view(shape[0], 8, -1).topk(2, dim=2).values.sum(2)
        gids = groups.argsort(dim=1, descending=True, stable=True)[:, :4]
        chosen = torch.zeros_like(groups, dtype=torch.bool).scatter_(1, gids, True)
        ids = score.masked_fill(
            ~chosen.repeat_interleave(shape[1] // 8, 1), -torch.inf
        ).argsort(dim=1, descending=True, stable=True)[:, :8]
        w = z.gather(1, ids)
        close(actual[0], groups, 2e-6, 1e-5)
        close(actual[1], w / w.sum(1, keepdim=True), 2e-6, 1e-5)
        assert torch.equal(actual[2].long(), ids)
    elif op == "norm_quant":
        x, r, w = inputs
        for off in range(0, shape[0], 32):
            sl = slice(off, off + 32)
            z = x[sl].double() + r[sl].double()
            y = z * w * (z.square().mean(1, keepdim=True) + 1e-5).rsqrt()
            a = y.abs().amax(1)
            scale = torch.where(a > 0, a / 127, 1.0)
            q = (y / scale[:, None]).clamp(-127, 127).round()
            close(actual[0][sl], z.float(), 0, 0)
            close(actual[2][sl], scale, 1e-9, 3e-5)
            close(actual[1][sl], q, 1, 0)
            err = (actual[1][sl].double() * actual[2][sl, None] - y).abs()
            assert (err <= 0.501 * scale[:, None] + 3e-5 * a[:, None] + 1e-7).all()
    elif op == "partial_topk":
        x = inputs[0]
        m, n, k = shape
        for row in range(m):
            xx = x[row]
            ids = xx.argsort(descending=True, stable=True)[:k]
            assert torch.equal(actual[3][row].long(), ids) and torch.equal(
                actual[2][row], xx[ids]
            )
            tiles = torch.nn.functional.pad(
                xx, (0, (-n) % 1024), value=-torch.inf
            ).view(-1, 1024)
            ii = tiles.argsort(dim=1, descending=True, stable=True)[:, :k]
            vv = tiles.gather(1, ii)
            ii += torch.arange(len(ii))[:, None] * 1024
            ii.masked_fill_(ii >= n, 2147483647)
            assert torch.equal(actual[0][row], vv) and torch.equal(
                actual[1][row].long(), ii
            )
        errors = [0.0]
    return dict(max_checked_abs_error=max(errors), guards=True)
