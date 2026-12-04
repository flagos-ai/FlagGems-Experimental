"""Exercise the prefix-tag sort proof at signed, adjacent-bucket and boundary cases."""

import argparse
import json
import os

import torch

import cases
import native
from baselines import write
from freeze import HERE, digest, freeze
from round4_topk.precision import compare
from topk_r5_local.edits import sorted_prefix


def fill(x, name, k):
    m, n = x.shape
    lane = torch.arange(n, dtype=torch.int64) % 1024
    group = torch.arange(n, dtype=torch.int64) // 1024
    perm = (lane * 461 + 17 + 31 * group) % 1024
    low = 1023 - ((lane * 193 + group) % 1024)
    if name == "negative_adjacent":
        # Largest score is the least-magnitude negative value.
        raw = -1082130432 + perm * 1024 + low
    elif name == "positive_adjacent":
        raw = 0x7F7FFFFF - perm * 1024 - low
    elif name == "cutoff_collision":
        prefix = torch.where(perm == k, k - 1, perm)
        raw = 0x3F800000 - prefix * 1024 + low
        # Reverse lane order within the cutoff collision via the true low bits.
        raw = torch.where(perm == k, raw.bitwise_and(-1024) + 1023, raw)
        raw = torch.where(perm == k - 1, raw.bitwise_and(-1024), raw)
    elif name == "one_zero_among_normals":
        raw = 0x3F800000 - perm * 1024 + low
        raw = torch.where(perm == 0, -2147483648, raw)
    elif name == "negative_subnormal_max":
        # Exactly K+1 scattered copies of the least negative subnormal per full tile.
        raw = torch.where(perm <= k, -2147483647, -2147483648 + 2 + perm)
    elif name.startswith("ties_"):
        delta = {"ties_below": -1, "ties_exact": 0, "ties_above": 1}[name]
        raw = torch.where(perm % 2 == 0, -2147483648, 0)
        raw = torch.where(perm < k + delta, raw, -1082130432 + perm * 1024 + low)
    else:
        assert name == "negative_cutoff_equal"
        raw = -1082130432 + perm * 1024 + low
        raw = torch.where(
            (perm == k) | (perm == k - 1), -1082130432 + (k - 1) * 1024, raw
        )
    x.copy_(raw.int().view(torch.float32).npu().view(1, n).expand(m, n))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--final",
        action="store_true",
        help="Check the exact archived tie_fast_v2 binaries",
    )
    args = parser.parse_args()
    outdir = "tie_witness" if args.final else "prefix_witness"
    torch.set_num_threads(4)
    native.init()
    rows = json.loads((HERE / "shape_results.json").read_text())
    for i in (0, 1, 4):
        rec = json.loads(
            (
                HERE / f"round4/results/tier_sign_v2/main/partial_topk/{i:02}.json"
            ).read_text()
        )
        if args.final:
            rec = json.loads(
                (HERE / f"topk_r5/results/tie_fast_v2/main/{i:02}.json").read_text()
            )
        shape = rec["shape"]
        row = next(r for r in rows if r["op"] == "partial_topk" and r["index"] == i)
        hosts = json.loads((HERE / row["baseline_record"]).read_text())["stages"]
        case = cases.make("partial_topk", shape, cases.load("partial_topk"))
        launches = []
        artifacts = []
        for j, (stage, step, host) in enumerate(
            zip(rec["stages"], case.steps, hosts, strict=True)
        ):
            src = HERE / stage["candidate"]["file"]
            if j == 0 and not args.final:
                ir = sorted_prefix(src.read_text(), shape)
                src = (
                    HERE
                    / "topk_r5_alt/prefix_witness/ir"
                    / digest(ir)[:20]
                    / "candidate.ttir"
                )
                freeze(src, ir)
            ck = native.from_file(src, stage["options"], stage["abi"])
            grid = (
                (shape[0], (shape[1] + 1023) // 1024, 1)
                if j == 0
                else stage["candidate"]["grid"]
            )
            if args.final:
                assert digest(src.read_bytes()) == stage["candidate"]["ttir"]
                assert digest(ck.kernel) == stage["candidate"]["npubin"]
                assert list(grid) == stage["candidate"]["grid"]
            launches.append(
                native.launcher(ck, (step[0], grid, step[2], step[3]), host)
            )
            artifacts.append(
                dict(
                    file=str(src.relative_to(HERE)),
                    sha256=digest(src.read_bytes()),
                    npubin=digest(ck.kernel),
                )
            )
        for name in (
            "negative_adjacent",
            "positive_adjacent",
            "cutoff_collision",
            "one_zero_among_normals",
            "negative_cutoff_equal",
            *(
                ("ties_below", "ties_exact", "ties_above", "negative_subnormal_max")
                if args.final
                else ()
            ),
        ):
            fill(case.inputs[0], name, shape[2])
            before = case.inputs[0].cpu().view(torch.int32)
            case.clear()
            for fn in launches:
                fn()
            result = compare(case, shape)
            unchanged = torch.equal(before, case.inputs[0].cpu().view(torch.int32))
            passed = (
                unchanged and result["guards"] and not any(result["errors"].values())
            )
            write(
                HERE / f"topk_r5_alt/{outdir}/{i:02}-{name}.json",
                dict(
                    index=i,
                    shape=shape,
                    distribution=name,
                    device=int(os.environ["ASCEND_RT_VISIBLE_DEVICES"]),
                    artifacts=artifacts,
                    **result,
                    inputs_unchanged=unchanged,
                    passed=passed,
                ),
            )
            print(i, name, passed, flush=True)
            assert passed, result
