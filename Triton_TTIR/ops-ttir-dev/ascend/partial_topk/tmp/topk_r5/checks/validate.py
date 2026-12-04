"""Validate both public stages of the candidate selected for each shape."""

import argparse
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import torch

import cases
import native
from baselines import write
from freeze import HERE, digest
from round4_topk.precision import DISTS, compare, test_values

PREFIX_DISTS = (
    "prefix_cutoff_collision",
    "negative_distinct_prefix",
    "subnormal_nonwinner",
)


TIE_DISTS = (
    "accepted_prefix_ties",
    "interior_prefix_reversal",
    "hidden_frontier_member",
)


def stress_values(x, name, k):
    if name not in (*PREFIX_DISTS, *TIE_DISTS):
        return test_values(x, name)
    n = x.shape[1]
    columns = torch.arange(n, dtype=torch.int32)
    lanes = columns % 1024
    # Positive normal FP32 scores with distinct 22-bit prefixes for the first K-1.
    # At the K boundary, the larger FP32 low bits belong to the later ID.
    if name == "prefix_cutoff_collision":
        scores = torch.where(
            lanes < k - 1, 0x40000000 + ((k - lanes) << 10), -1082130432
        )
        scores = torch.where(lanes == k - 1, 0x3F800001, scores)
        scores = torch.where(lanes == k, 0x3F8003FF, scores)
    elif name in ("accepted_prefix_ties", "interior_prefix_reversal"):
        # First K lanes share a prefix. The cutoff occupies a different prefix.
        # Descending groups of equal full scores should permit the tie fast path.
        low_bits = 900 - lanes // 2
        if name == "interior_prefix_reversal":
            # Tie-by-index ordering within the prefix disagrees with full-score order.
            low_bits = torch.where(lanes == 1, 950, low_bits)
        scores = torch.where(lanes < k, 0x3F800000 + low_bits, -1082130432)
    elif name == "hidden_frontier_member":
        # The first K+1 decoded values are already ordered, yet lane 800 in the
        # cutoff prefix outranks the Kth. Guarding just adjacent scores would fail.
        scores = torch.where(
            lanes < k - 1, 0x40000000 + ((k - lanes) << 10), 0x3F800001
        )
        scores = torch.where(lanes == 800, 0x3F8003FF, scores)
    elif name == "negative_distinct_prefix":
        # The largest (least negative) scores occupy the last columns in each tile.
        scores = -1082130432 + ((1023 - lanes) << 10) + (lanes % 257)
    else:
        scores = 0x3F800000 + (lanes << 10) + (lanes % 257)
        scores = torch.where(lanes == 0, 1, scores)
    x.copy_(scores.view(torch.float32).npu().expand_as(x))


def read(path):
    return json.loads(path.read_text())


def bitwise_check(case, shape, distribution):
    # Eight constructed distributions repeat the exact same input across rows.
    # Verify that precondition and every row's actual bits and IDs against row 0.
    # The random distribution must instead use a separate stable CPU sort per row.
    if shape[0] == 1 or distribution == "random":
        return compare(case, shape)
    assert torch.equal(
        case.inputs[0].view(torch.int32).cpu(),
        case.inputs[0][:1].view(torch.int32).cpu().expand(shape[0], -1),
    )
    first = SimpleNamespace(
        inputs=[case.inputs[0][:1]], buffers=[(v[:1], g) for v, g in case.buffers]
    )
    report = compare(first, [1, *shape[1:]])
    equal_bits = [
        torch.equal(
            v.view(torch.int32).cpu(), v[:1].view(torch.int32).cpu().expand_as(v)
        )
        for v, _ in case.buffers
    ]
    report["rows_identical_to_verified_first_row"] = equal_bits
    report["counts"] = {k: v * shape[0] for k, v in report["counts"].items()}
    return report


def load_stages(records, index):
    row = read(records / f"{index:02}.json")
    shape = cases.MATRIX["partial_topk"]["shapes"][index]
    assert row["shape"] == shape
    source = read(HERE / f"results/baseline_v2/partial_topk/{index:02}.json")
    stages = []
    for s, host in zip(row["stages"], source["stages"], strict=True):
        c = s["candidate"]
        path = HERE / c["file"]
        text = path.read_text()
        assert digest(text) == c["ttir"]
        assert s["abi"] == host["abi"]
        name = re.search(r"tt\.func public @(\w+)\(", text)[1]
        stages.append(
            dict(
                file=c["file"],
                ttir=c["ttir"],
                npubin=c.get("npubin"),
                abi=s["abi"],
                options=s["options"],
                grid=c["grid"],
                name=name,
                runtime_indices=host["runtime_indices"],
            )
        )
    assert len(stages) == 2
    return shape, stages


def seed_local_for_merge(case, shape):
    x = case.inputs[0].cpu()
    m, n, k = shape
    values, ids = (v for v, _ in case.buffers[:2])
    tiles = torch.nn.functional.pad(x, (0, (-n) % 1024), value=-torch.inf).view(
        m, -1, 1024
    )
    local = tiles.argsort(dim=-1, descending=True, stable=True)[:, :, :k]
    values.copy_(tiles.gather(2, local))
    local += 1024 * torch.arange(tiles.shape[1])[None, :, None]
    local.masked_fill_(local >= n, 2147483647)
    ids.copy_(local.int())


def check(index, records, output, stage=None, distributions=DISTS):
    shape, metadata = load_stages(records, index)
    seed = 1719 + index
    torch.manual_seed(seed)
    case = cases.make("partial_topk", shape, cases.load("partial_topk"))
    launches = []
    for j, (meta, step) in enumerate(zip(metadata, case.steps, strict=True)):
        if stage is not None and stage != j:
            continue
        ck = native.from_file(HERE / meta["file"], meta["options"], meta["abi"])
        binary = digest(ck.kernel)
        if stage is None and meta["npubin"] is not None:
            assert meta["npubin"] == binary
        meta["compiled_npubin"] = binary
        launches.append(
            native.launcher(ck, (step[0], tuple(meta["grid"]), step[2], step[3]), meta)
        )
    for distribution in distributions:
        path = None if output is None else output / f"{index:02}-{distribution}.json"
        if path is not None and path.exists():
            prior = read(path)
            assert [m["ttir"] for m in prior["stages"]] == [m["ttir"] for m in metadata]
            assert prior["passed"]
            continue
        stress_values(case.inputs[0], distribution, shape[2])
        original = case.inputs[0].cpu().view(torch.int32)
        case.clear()
        if stage == 1:
            seed_local_for_merge(case, shape)
        for launch in launches:
            launch()
        torch.npu.synchronize()
        metrics = bitwise_check(case, shape, distribution)
        if stage == 0:
            # Only the local kernel ran, so final outputs should still be their sentinels.
            for key in ("final_value", "final_ids", "final_bits", "sign_zero_bits"):
                metrics["errors"].pop(key)
            assert case.buffers[2][0].cpu().isnan().all()
            assert (case.buffers[3][0].cpu() == torch.iinfo(torch.int32).min).all()
        unchanged = torch.equal(original, case.inputs[0].cpu().view(torch.int32))
        passed = (
            metrics["guards"]
            and unchanged
            and not any(metrics["errors"].values())
            and all(metrics.get("rows_identical_to_verified_first_row", [True]))
        )
        row = dict(
            index=index,
            shape=shape,
            distribution=distribution,
            stages=metadata,
            selected_stage=stage,
            device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
            seed=seed,
            input_bits_unchanged=unchanged,
            **metrics,
            passed=passed,
        )
        if path is not None:
            write(path, row)
        else:
            print(json.dumps(row), flush=True)
        if not passed:
            raise RuntimeError(
                f"shape {index}, {distribution}, stage {stage}: {metrics}"
            )
    if output is not None:
        print(index, shape, "passed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--indices", nargs="+", type=int, default=list(range(30)))
    p.add_argument(
        "--distributions",
        nargs="+",
        choices=(*DISTS, *PREFIX_DISTS, *TIE_DISTS),
        default=DISTS,
    )
    a = p.parse_args()
    torch.set_num_threads(4)
    native.init()
    for index in a.indices:
        check(index, a.records, a.output, distributions=a.distributions)
