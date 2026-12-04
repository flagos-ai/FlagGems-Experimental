"""H100 precision protocol, reproduced on the frozen Ascend Sum and VarMean kernels."""

import argparse
import functools
import json
import traceback

import torch

import cases
import native
from baselines import write
from freeze import HERE, digest, freeze
from rewrites import narrow
from round3_reductions.checks import vary_variance
from round3_reductions.edits import rewrite as previous
from round4_reductions import kernels
from round4_reductions.sum import prepare
from stress import definitions

OUT = HERE / "round4_reductions/precision"
VAR = "rows_group_v2"


def ratios(actual, ref, bound, device_ref=None):
    actual = actual.double()
    finite = ref.isfinite()
    delta = (actual[finite] - ref[finite]).abs()
    out = dict(
        max_abs=float(delta.max()) if len(delta) else 0.0,
        max_fraction=float((delta / bound[finite]).max()) if len(delta) else 0.0,
        nonfinite_ref=int((~finite).sum()),
        nonfinite_masks_match=all(
            torch.equal(test(actual), test(ref))
            for test in (torch.isnan, torch.isposinf, torch.isneginf)
        ),
    )
    out["passed"] = (
        out["nonfinite_masks_match"]
        and out["max_fraction"] <= 1
        and torch.isfinite(delta).all().item()
    )
    if device_ref is not None:
        native_delta = (actual - device_ref.double()).abs()
        out["native_max_abs"] = float(native_delta.max())
    return out


@functools.cache
def var_compiled(m, n):
    op = "var_mean"
    base_stage = json.loads(
        (HERE / "round3/results/var_short_v2/main/var_mean/00.json").read_text()
    )["stages"][0]
    base = (HERE / base_stage["original"]["file"]).read_text()
    parent = previous(op, None, [m, n], 0, narrow(base), "var_short_v2")
    new = kernels.rewrite(op, None, [m, n], 0, parent, VAR)
    first = kernels.rewrite(op, None, [m, n], 0, parent, "rows_chan_v1")
    fs = {}
    for label, ir in [("parent", parent), ("grouped", new), ("chan_trial", first)]:
        src = OUT / "ir" / digest(ir)[:20] / "candidate.ttir"
        freeze(src, ir)
        ck = native.from_file(src, base_stage["options"], base_stage["abi"])
        grid = (
            (m, 1, 1)
            if label == "parent"
            else kernels.candidate_grid(
                op,
                None,
                [m, n],
                0,
                (m, 1, 1),
                VAR if label == "grouped" else "rows_chan_v1",
            )
        )
        fs[label] = (
            ck[grid],
            dict(
                shape=[m, n],
                grid=grid,
                file=str(src.relative_to(HERE)),
                ttir=digest(ir),
                npubin=digest(ck.kernel),
            ),
        )
    if [m, n] in cases.MATRIX[op]["shapes"]:
        index = cases.MATRIX[op]["shapes"].index([m, n])
        for key, v in [("grouped", VAR), ("chan_trial", "rows_chan_v1")]:
            stage = json.loads(
                (
                    HERE / "round4/results" / v / "main" / op / f"{index:02}.json"
                ).read_text()
            )["stages"][0]
            assert fs[key][1]["npubin"] == stage["candidate"]["npubin"]
            assert fs["parent"][1]["npubin"] == stage["parent"]["npubin"]
    return fs


def var_test(i, m, n, mode):
    torch.manual_seed(42 + i)
    fs = var_compiled(m, n)
    x = torch.randn((m, n), dtype=torch.float32, device="npu")
    vary_variance(x, mode)
    saved = x.cpu()
    outputs = [torch.empty(m + 32, device="npu") for _ in range(2)]
    rows = []
    for c in (0, 1):
        ref = torch.var_mean(saved.double(), dim=-1, correction=c)
        aten = [a.cpu() for a in torch.var_mean(x, dim=-1, correction=c)]
        for name, (fn, meta) in fs.items():
            for a in outputs:
                a.fill_(float("nan"))
            fn(x, outputs[0][16:-16], outputs[1][16:-16], m, n, c)
            torch.npu.synchronize()
            result = dict(name=name, correction=c, **meta)
            for key, z, y, nv, atol, rtol in zip(
                ("variance", "mean"), outputs, ref, aten, (2e-6, 2e-5), (2e-4, 2e-5)
            ):
                result[key] = ratios(
                    z[16:-16].cpu().double(), y, atol + rtol * y.abs(), nv
                )
            result["guards"] = all(
                a[:16].isnan().all().item() and a[-16:].isnan().all().item()
                for a in outputs
            )
            result["inputs"] = torch.equal(x.cpu(), saved)
            result["passed"] = (
                result["guards"]
                and result["inputs"]
                and all(result[k]["passed"] for k in ("variance", "mean"))
            )
            rows.append(result)
    return rows


def sum_test(i, n):
    c, seq, stages = prepare(i, n)
    h100 = definitions("sum", {"patterns", "prepare"})
    rows = []
    x = c.inputs[0]
    b = c.steps[0][2][-1]
    for j, mode in enumerate(h100["patterns"](n)):
        torch.manual_seed(42 + 17 * i + j)
        x.normal_()
        h100["prepare"](x, mode)
        saved = x.cpu()
        # Form FP64 partials and L1 bounds in chunks aligned with the original blocks.
        mid, l1 = [], []
        for a in saved.split(b * 1024):
            v = a.double()
            v = torch.nn.functional.pad(v, (0, (-len(v)) % b)).view(-1, b)
            mid.append(v.sum(1))
            l1.append(v.abs().sum(1))
        mid = torch.cat(mid)
        l1 = torch.cat(l1)
        ref = saved.double().sum().view(1)
        aten = torch.sum(x).cpu().double().view(1)
        for label in ("original", "parent", "candidate"):
            c.clear()
            for fn in seq[label]:
                fn()
            torch.npu.synchronize()
            partial = c.buffers[0][0].cpu().double()
            out = c.buffers[1][0].cpu().double()
            r = dict(
                mode=mode,
                label=label,
                partial=ratios(partial, mid, 2e-5 + 2e-6 * l1),
                output=ratios(out, ref, 2e-5 + 2e-6 * l1.sum().view(1)),
                native=ratios(out, aten, 2e-5 + 2e-6 * l1.sum().view(1)),
                inputs=torch.allclose(x.cpu(), saved, rtol=0, atol=0, equal_nan=True),
                guards=all((g.cpu() == 73).all().item() for _, g in c.buffers),
            )
            r["passed"] = (
                r["guards"]
                and r["inputs"]
                and all(r[k]["passed"] for k in ("output", "native", "partial"))
            )
            rows.append(r)
    return rows, stages


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("op", choices=["sum", "var_mean"])
    args = p.parse_args()
    native.init()
    torch.set_num_threads(4)
    if args.op == "sum":
        specs = [{"n": n} for (n,) in cases.MATRIX["sum"]["shapes"]]
    else:
        vd = definitions("var_mean", {"BOUNDARIES", "DISTRIBUTIONS"})
        specs = [
            dict(m=m, n=n, mode="normal") for m, n in cases.MATRIX["var_mean"]["shapes"]
        ]
        specs += [
            dict(m=m, n=n, mode=mode)
            for m in (1, 17)
            for n in vd["BOUNDARIES"]
            for mode in vd["DISTRIBUTIONS"]
        ]
    for i, spec in enumerate(specs):
        path = OUT / args.op / f"{i:03}.json"
        if path.exists():
            continue
        try:
            if args.op == "sum":
                rows, stages = sum_test(i, **spec)
            else:
                rows, stages = var_test(i, **spec), None
            data = dict(
                spec=spec,
                rows=rows,
                passed=all(x["passed"] for x in rows),
                stages=stages,
            )
        except Exception:
            data = dict(spec=spec, error=traceback.format_exc(), passed=False)
        write(path, data)
        print(i, spec, data["passed"], flush=True)
