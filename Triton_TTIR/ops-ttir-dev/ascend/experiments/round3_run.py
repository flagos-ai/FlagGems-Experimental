"""Paired Ascend TTIR comparison on the frozen H100 matrix."""

import argparse
import importlib
import json
import os
import statistics
import traceback
from pathlib import Path

import cases
import native
import torch
from accuracy import verify
from baselines import write
from freeze import HERE, digest, freeze
from timing import TimedGraph, paired

ROOT = HERE / "round3"


def read(path):
    return json.loads((HERE / path).read_text())


def run(row, mode, variant, rewrite, profile, *, round4=False, candidate_grid=None):
    root = HERE / "round4" if round4 else ROOT
    op, index, shape = row["op"], row["index"], row["shape"]
    seed = (42 if mode == "main" else 123) + index
    torch.manual_seed(seed)
    base = read(row["baseline_record"])
    tag = Path(row["baseline_record"]).parts[1]
    config = (
        read(f"results/mm_autotune_v1/{index:02}.json")["selected"]
        if op == "mm"
        else None
    )
    case = cases.make(op, shape, cases.load(op), mm_config=config, profile=tag)
    latest_path = HERE / "h100_port/main" / op / f"{index:02}.json"
    latest = read(latest_path) if latest_path.is_file() else None
    has_original = row["status"] == "paired"
    labels = (["original"] if has_original else []) + ["parent", "candidate"]
    seq = {label: [] for label in labels}
    stages = []
    for j, (step, paths) in enumerate(zip(case.steps, row["stages"], strict=True)):
        if has_original:
            rec = base["stages"][j]
            opts, abi, grid = rec["options"], rec["abi"], rec["grid"]
            assert opts == step[3]
            orig = (paths["baseline"], rec["source"]["ttir"], rec["baseline"]["npubin"])
        else:
            assert latest and len(case.steps) == 1
            opts, abi, grid = latest["options"], latest["abi"], latest["grid"]
            rec = {"runtime_indices": list(range(len(abi)))}
        assert list(step[1]) == grid
        if round4:
            from round3.summarize import VARIANTS

            prev = read(
                ROOT / "results" / VARIANTS[op] / "main" / op / f"{index:02}.json"
            )["stages"][j]["candidate"]
            parent = (prev["file"], prev["ttir"], prev["npubin"])
        elif latest:
            prev = latest["stages"]["candidate"]
            parent = (prev["file"], prev["ttir"], prev["npubin"])
        else:
            old = read(row["main"]["record"])["stages"][j]
            parent = (paths["candidate"], old["candidate"], old["candidate_npubin"])
        text = rewrite(op, index, shape, j, (HERE / parent[0]).read_text(), variant)
        dest = root / "ir" / variant / op / digest(text)[:20] / "candidate.ttir"
        freeze(dest, text)
        kernels = {
            "parent": parent,
            "candidate": (str(dest.relative_to(HERE)), digest(text), None),
        }
        if has_original:
            kernels["original"] = orig
        stage = dict(grid=grid, abi=abi, options=opts)
        for label in labels:
            path, sha, expected = kernels[label]
            assert digest((HERE / path).read_bytes()) == sha
            ck = native.from_file(HERE / path, opts, abi)
            binary = digest(ck.kernel)
            assert expected is None or binary == expected, (
                label,
                path,
                expected,
                binary,
            )
            launch_step = step
            if label == "candidate" and candidate_grid is not None:
                new_grid = tuple(
                    candidate_grid(
                        op, index, shape, j, original_grid=tuple(grid), variant=variant
                    )
                )
                assert len(new_grid) == 3 and all(
                    isinstance(v, int) and v > 0 for v in new_grid
                )
                launch_step = step[0], new_grid, step[2], step[3]
            seq[label].append(native.launcher(ck, launch_step, rec))
            stage[label] = dict(file=path, ttir=sha, npubin=binary)
            if round4:
                stage[label]["grid"] = list(launch_step[1])
        stages.append(stage)
    accuracy = {}
    for label, functions in seq.items():
        case.clear()
        for fn in functions:
            fn()
        accuracy[label] = verify(op, shape, case)
    if profile:
        from torch_npu import profiler

        out = root / "profiles" / variant / op / f"{index:02}" / profile
        out.mkdir(parents=True, exist_ok=True)
        with profiler.profile(
            activities=[profiler.ProfilerActivity.NPU],
            on_trace_ready=profiler.tensorboard_trace_handler(str(out)),
            experimental_config=profiler._ExperimentalConfig(
                profiler_level=profiler.ProfilerLevel.Level1,
                aic_metrics=profiler.AiCMetrics.PipeUtilization,
            ),
        ):
            for _ in range(5):
                for fn in seq[profile]:
                    fn()
            torch.npu.synchronize()
        return dict(status="PROFILED", stages=stages, accuracy=accuracy)
    rounds, rep = {
        "vector_add": (9, 20),
        "layer_norm": (5, 10),
        "layer_norm_backward_dx": (3, 10),
        "moe_routing": (5, 10),
    }.get(op, (7, 20))
    count = 1 if op in ("mm", "int4_gemm") else 16
    graphs = {k: TimedGraph(v, count=count) for k, v in seq.items()}
    graphs["control"] = graphs["parent"]
    raw = paired(graphs, rounds, rep, seed)

    def ratio(a, b):
        return statistics.median(v["us"][a] / v["us"][b] for v in raw)

    return dict(
        status="MEASURED",
        seed=seed,
        stages=stages,
        accuracy=accuracy,
        rounds=rounds,
        rep_ms=rep,
        launches_per_graph=count,
        raw=raw,
        increment=ratio("parent", "candidate"),
        aa=ratio("parent", "control"),
        total=ratio("original", "candidate") if has_original else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["main", "repeat"])
    p.add_argument("op", choices=cases.MATRIX)
    p.add_argument("module")
    p.add_argument("variant")
    p.add_argument("--indices", type=int, nargs="+")
    p.add_argument("--profile", choices=["parent", "candidate"])
    p.add_argument("--output", type=Path)
    p.add_argument("--round4", action="store_true")
    args = p.parse_args()
    module = importlib.import_module(args.module)
    root = HERE / "round4" if args.round4 else ROOT
    args.output = args.output or root / "results"
    torch.set_num_threads(4)
    native.init()
    for row in read("shape_results.json"):
        i = row["index"]
        if row["op"] != args.op or (args.indices is not None and i not in args.indices):
            continue
        mode = "profile_" + args.profile if args.profile else args.mode
        dst = args.output / args.variant / mode / args.op / f"{i:02}.json"
        if dst.exists():
            continue
        try:
            result = run(
                row,
                args.mode,
                args.variant,
                module.rewrite,
                args.profile,
                round4=args.round4,
                candidate_grid=(
                    getattr(module, "candidate_grid", None) if args.round4 else None
                ),
            )
        except Exception:
            result = dict(status="FAIL", error=traceback.format_exc())
        write(
            dst,
            dict(
                op=args.op,
                index=i,
                shape=row["shape"],
                device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                **result,
            ),
        )
        print(args.op, i, result["status"], result.get("increment"), flush=True)
