import argparse
import json
import os
import re
import statistics
import traceback

import cases
import native
import torch
import torch_npu  # noqa: F401 (register the NPU backend)
from accuracy import verify
from baselines import write
from freeze import HERE, digest, freeze
from rewrites import aligned_k, rewrite, round2
from timing import TimedGraph, paired


def run_shape(op, i, s, mode, tag, base_tag, mod):
    base = json.loads((HERE / "results" / base_tag / op / f"{i:02}.json").read_text())
    if base["status"] != "PASS":
        return dict(status="BASELINE_FAILED", source_record=base_tag)
    cfg = (
        json.loads((HERE / "results" / "mm_autotune_v1" / f"{i:02}.json").read_text())[
            "selected"
        ]
        if op == "mm"
        else None
    )
    seed = 42 if mode == "main" else 123
    torch.manual_seed(seed + i)
    c = cases.make(op, s, mod, mm_config=cfg, profile=base_tag)
    seq = {"baseline": [], "candidate": []}
    stages = []
    for step, r in zip(c.steps, base["stages"], strict=True):
        assert list(step[1]) == r["grid"] and step[3] == r["options"]
        path = native.path_for(op, r["key"], "baseline")
        assert digest(path.read_bytes()) == r["source"]["ttir"]
        source = path.read_text()
        if tag in ("mm_even_k_v1", "mm_even_k_single"):
            assert op == "mm" and s[2] % cfg[2] == 0
            candidate = aligned_k(source)
        elif tag == "flat_heads":
            assert op == "attention_dkdv"
            q = step[2][0]
            assert q.stride(0) == q.size(1) * q.stride(1)
            candidate, changes = re.subn(
                r"(    %adj_\d+ = )arith.addi %adj_\d+, %adj_\d+ : i32",
                r"\g<1>arith.muli %bhid, %stride_h : i32",
                source,
            )
            assert changes == 1
        elif tag == "topk_local":
            assert op == "partial_topk"
            candidate = source if step[2][-1] else round2(op, source)
        elif tag in ("round1", "lse_tile256", "dx_10ms", "sum_aa"):
            candidate = rewrite(op, source)
        elif tag in ("round2", "int4_single"):
            candidate = round2(op, source)
        else:
            raise ValueError(tag)
        dest = native.path_for(op, r["key"], tag)
        freeze(dest, candidate)
        b = native.from_file(path, step[3], r["abi"])
        k = native.from_file(dest, step[3], r["abi"])
        assert native.hashes(b)["npubin"] == r["baseline"]["npubin"]
        assert b.src.signature == k.src.signature
        seq["baseline"].append(native.launcher(b, step, r))
        seq["candidate"].append(native.launcher(k, step, r))
        stages.append(
            dict(
                group=r["key"],
                baseline=digest(source),
                candidate=digest(candidate),
                baseline_npubin=digest(b.kernel),
                candidate_npubin=digest(k.kernel),
                baseline_ub_bits=getattr(b.metadata, "required_ub_bits", None),
                candidate_ub_bits=getattr(k.metadata, "required_ub_bits", None),
            )
        )
    result = dict(stages=stages, accuracy={})
    for key, launches in seq.items():
        c.clear()
        for f in launches:
            f()
        result["accuracy"][key] = verify(op, s, c)
    rounds, rep = {
        "vector_add": (9, 20),
        "layer_norm": (5, 10),
        "layer_norm_backward_dx": (3, 20),
        "moe_routing": (5, 10),
    }.get(op, (7, 20))
    if tag == "dx_10ms":
        rounds, rep = 3, 10
    if tag != "sum_aa" and all(
        r["baseline_npubin"] == r["candidate_npubin"] for r in stages
    ):
        return dict(**result, status="IDENTICAL_BINARY", selection="baseline")
    count = 1 if tag in ("mm_even_k_single", "int4_single") else 16
    result["launches_per_graph"] = count
    g = {name: TimedGraph(ls, count=count) for name, ls in seq.items()}
    g["control"] = g["baseline"]
    raw = paired(g, rounds, rep, seed + i)
    speed = statistics.median(
        row["us"]["baseline"] / row["us"]["candidate"] for row in raw
    )
    aa = statistics.median(row["us"]["baseline"] / row["us"]["control"] for row in raw)
    return dict(
        **result,
        status="MEASURED",
        rounds=rounds,
        rep_ms=rep,
        raw=raw,
        speedup=speed,
        aa=aa,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["main", "repeat"])
    p.add_argument("ops", nargs="+")
    p.add_argument("--base-tag", default="baseline_v2")
    p.add_argument("--tag", default="round1")
    p.add_argument("--indices", nargs="*", type=int)
    args = p.parse_args()
    torch.set_num_threads(4)
    native.init()
    for op in args.ops:
        mod = cases.load(op)
        for i, s in enumerate(cases.MATRIX[op]["shapes"]):
            if args.indices is not None and i not in args.indices:
                continue
            path = HERE / "results" / args.tag / args.mode / op / f"{i:02}.json"
            if path.exists():
                continue
            if not (HERE / "results" / args.base_tag / op / f"{i:02}.json").exists():
                continue
            try:
                data = run_shape(op, i, s, args.mode, args.tag, args.base_tag, mod)
            except Exception:
                data = dict(status="FAIL", error=traceback.format_exc())
            write(
                path,
                dict(
                    op=op,
                    shape=s,
                    device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                    **data,
                ),
            )
            print(op, i, data["status"], data.get("speedup", ""), flush=True)


if __name__ == "__main__":
    main()
