"""Check all local and final INT32 IDs and raw FP32 value bits against CPU stable top-k."""

import argparse
import json
import os

import torch

import cases
import native
from baselines import write
from freeze import HERE, digest

DISTS = (
    "random",
    "all_equal",
    "integer_ties",
    "mixed_zero",
    "negative_subnormal",
    "positive_subnormal",
    "finite_extremes",
    "adjacent_float",
    "cross_chunk",
)


def test_values(x, name):
    m, n = x.shape
    col = torch.arange(n, dtype=torch.int32)
    if name == "random":
        return
    if name == "all_equal":
        bits = torch.full((n,), 0x3F800001, dtype=torch.int32)
    elif name == "integer_ties":
        bits = ((col * 13 + 7) % 23 - 11).float().view(torch.int32)
    elif name == "mixed_zero":
        bits = torch.where(col % 2 == 0, -2147483648, 0)
    elif name == "negative_subnormal":
        bits = ((col % 8388607) + 1).bitwise_or(-2147483648)
    elif name == "positive_subnormal":
        bits = (col % 8388607) + 1
    elif name == "finite_extremes":
        palette = torch.tensor(
            [
                0x7F7FFFFF,
                -8388609,
                0x00800000,
                -2139095040,
                0x007FFFFF,
                -2139095041,
                0,
                -2147483648,
            ],
            dtype=torch.int32,
        )
        bits = palette[col % len(palette)]
    elif name == "adjacent_float":
        bits = 0x3F800000 + col % 17
    else:
        bits = torch.where((col % 1024 < 8) | (col % 1024 >= 1016), 3.0, -1.0).view(
            torch.int32
        )
    x.copy_(bits.to(torch.int32).view(torch.float32).npu().expand(m, n))


def compare(case, shape):
    x = case.inputs[0].cpu()
    m, n, k = shape
    pv, pi, v, ids = [t.cpu() for t, g in case.buffers]
    metrics = {
        key: 0
        for key in (
            "local_bits",
            "final_bits",
            "local_value",
            "final_value",
            "local_ids",
            "final_ids",
            "sign_zero_bits",
        )
    }
    counts = {"local": pv.numel(), "final": v.numel()}
    for row in range(m):
        values = x[row]
        tiles = torch.nn.functional.pad(
            values, (0, (-n) % 1024), value=-torch.inf
        ).view(-1, 1024)
        lid = tiles.argsort(dim=1, descending=True, stable=True)[:, :k]
        lval = tiles.gather(1, lid)
        lid += 1024 * torch.arange(tiles.shape[0])[:, None]
        lid.masked_fill_(lid >= n, 2147483647)
        fid = values.argsort(descending=True, stable=True)[:k]
        for label, gotv, goti, wantv, wanti in [
            ("local", pv[row], pi[row], lval, lid),
            ("final", v[row], ids[row], values[fid], fid),
        ]:
            mismatch = gotv.view(torch.int32) != wantv.view(torch.int32)
            metrics[label + "_bits"] += int(mismatch.sum())
            metrics[label + "_ids"] += int((goti != wanti).sum())
            metrics[label + "_value"] += int((gotv != wantv).sum())
            metrics["sign_zero_bits"] += int(
                (mismatch & (gotv == 0) & (wantv == 0)).sum()
            )
    return dict(
        errors=metrics,
        counts=counts,
        guards=all((g.cpu() == 73).all().item() for _, g in case.buffers),
    )


def check(i, shape, variant):
    tag = "h100_selection_v1" if variant == "round3_parent" else variant
    folder = "round3" if variant == "round3_parent" else "round4"
    row = json.loads(
        (HERE / f"{folder}/results/{tag}/main/partial_topk/{i:02}.json").read_text()
    )
    entry = next(
        r
        for r in json.loads((HERE / "shape_results.json").read_text())
        if r["op"] == "partial_topk" and r["index"] == i
    )
    orig = json.loads((HERE / entry["baseline_record"]).read_text())
    torch.manual_seed(719 + i)
    case = cases.make("partial_topk", shape, cases.load("partial_topk"))
    kernels = []
    for stage, host, step in zip(
        row["stages"], orig["stages"], case.steps, strict=True
    ):
        path = HERE / stage["candidate"]["file"]
        assert digest(path.read_bytes()) == stage["candidate"]["ttir"]
        ck = native.from_file(path, stage["options"], stage["abi"])
        assert digest(ck.kernel) == stage["candidate"]["npubin"]
        step = (
            step[0],
            tuple(stage["candidate"].get("grid", stage["grid"])),
            step[2],
            step[3],
        )
        kernels.append(native.launcher(ck, step, host))
    for name in DISTS:
        dst = HERE / f"round4_topk/precision/{variant}/{i:02}-{name}.json"
        if dst.exists():
            continue
        test_values(case.inputs[0], name)
        orig_bits = case.inputs[0].cpu().view(torch.int32)
        case.clear()
        for fn in kernels:
            fn()
        torch.npu.synchronize()
        r = compare(case, shape)
        r["input_bits_unchanged"] = torch.equal(
            orig_bits, case.inputs[0].cpu().view(torch.int32)
        )
        r["passed"] = (
            all(v == 0 for v in r["errors"].values())
            and r["guards"]
            and r["input_bits_unchanged"]
        )
        write(
            dst,
            dict(
                op="partial_topk",
                shape=shape,
                index=i,
                distribution=name,
                variant=variant,
                seed=719 + i,
                device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                stages=[s["candidate"] for s in row["stages"]],
                **r,
            ),
        )
        print(variant, i, name, r["passed"], r["errors"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("variant")
    p.add_argument("--indices", nargs="+", type=int, default=list(range(6)))
    args = p.parse_args()
    torch.set_num_threads(4)
    native.init()
    shapes = cases.MATRIX["partial_topk"]["shapes"]
    for i in args.indices:
        check(i, shapes[i], args.variant)
