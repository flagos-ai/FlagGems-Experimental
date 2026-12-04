"""Paired 910C MM and VectorAdd ablations. Run as a module from ascend/experiments/."""

import argparse
import json
import os
from pathlib import Path

import cases
import native
import torch
from accuracy import verify
from baselines import write
from freeze import HERE, digest, freeze
from mm_repaired_v1 import repaired_triton
from mm_tiles_v1.measure import parent as repaired_record
from round4_vector.edits import candidate_grid, rewrite
from timing import TimedGraph, paired

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def archived(path, sha, binary, grid):
    assert digest(path.read_bytes()) == sha
    return path, binary, tuple(grid)


def mm_cases(index):
    rec = repaired_record(index)
    shape, cfg = rec["shape"], rec["config"]
    case = cases.make("mm", shape, cases.load("mm"), mm_config=cfg)
    step = case.steps[0]
    fn, grid, args, options = step
    assert list(grid) == rec["grid"] and options == rec["options"]
    saved = read(HERE / f"mm_tiles_v1/results/main/k256/{index:02}.json")["artifacts"]
    paths = {}
    for label, name in [("base", "baseline"), ("k256", "candidate")]:
        art = saved[name]
        paths[label] = archived(HERE / art["file"], art["sha256"], art["npubin"], grid)
    paths["k128"] = (paths["k256"][0].with_name("k128.ttir"), None, grid)
    # Directly express exactly the same BK choice using the frozen repaired source.
    src_fn = repaired_triton.matmul_kernel
    assert digest(Path(repaired_triton.__file__).read_bytes()) == rec["source_sha256"]
    bk = src_fn.arg_names.index("BLOCK_SIZE_K")
    assert args[bk] == cfg[2]
    src = src_fn[grid](*args[:bk], 256, *args[bk + 1 :], **options)
    ir = src.asm["ttir"]
    source_path = ROOT / "ir" / digest(ir)[:20] / "k256_from_source.ttir"
    freeze(source_path, ir)
    paths["src256"] = source_path, digest(src.kernel), grid
    return case, rec, paths


def vector_cases(index, row):
    op = "vector_add"
    record = read(HERE / row["baseline_record"])["stages"][0]
    case = cases.make(op, row["shape"], cases.load(op))
    previous = read(
        HERE / f"round4/results/v4_aligned/main/vector_add/{index:02}.json"
    )["stages"][0]
    shape, grid = row["shape"], tuple(record["grid"])
    assert tuple(case.steps[0][1]) == grid and case.steps[0][3] == record["options"]
    paths = {}
    for name, label in [
        ("original", "base"),
        ("parent", "parent"),
        ("candidate", "selected"),
    ]:
        art = previous[name]
        paths[label] = archived(
            HERE / art["file"], art["ttir"], art["npubin"], art["grid"]
        )
    for label in ("v4_compact", "v4_stream64"):
        ir = rewrite(op, index, shape, 0, paths["parent"][0].read_text(), label)
        path = ROOT / "ir" / digest(ir)[:20] / (label + ".ttir")
        freeze(path, ir)
        paths[label] = path, None, candidate_grid(op, index, shape, 0, grid, label)
    return case, record, paths


def measure(op, index, row, mode):
    seed = {"main": 3189, "repeat": 6911, "confirm": 12073}[mode] + index
    torch.manual_seed(seed)
    shape = row["shape"]
    case, rec, paths = mm_cases(index) if op == "mm" else vector_cases(index, row)
    fn, _, args, opts = case.steps[0]
    artifacts, funcs, checks = {}, {}, {}
    for label, (path, expected, grid) in paths.items():
        kernel = native.from_file(path, opts, rec["abi"])
        binary = digest(kernel.kernel)
        assert expected is None or binary == expected, label
        funcs[label] = native.launcher(kernel, (fn, grid, args, opts), rec)
        artifacts[label] = dict(
            file=str(path.relative_to(HERE)),
            ttir=digest(path.read_bytes()),
            npubin=binary,
            grid=grid,
        )
        if op == "mm":
            lowering = kernel.asm["ttadapter"]
            artifacts[label]["block_copies"] = lowering.count("memref.copy")
    # Validate all graph replays on full CPU references before recording times.
    count = 16 if op == "vector_add" or shape[0] < 1024 else 1
    graphs = {label: TimedGraph([launch], count) for label, launch in funcs.items()}
    graphs["control"] = TimedGraph([funcs["base"]], count)
    for label, graph in graphs.items():
        case.clear()
        graph.elapsed(1)
        checks[label] = verify(op, shape, case)
        if op == "mm":
            output = case.buffers[0][0].cpu()
            if label == "base":
                baseline_output = output
            assert torch.equal(baseline_output, output), label
            checks[label]["equal_to_baseline"] = True
    raw = paired(graphs, 7, 15, seed)
    return dict(
        op=op,
        index=index,
        shape=shape,
        seed=seed,
        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        config=rec.get("config"),
        options=opts,
        abi=rec["abi"],
        runtime_indices=rec["runtime_indices"],
        mode=mode,
        rounds=7,
        rep_ms=15,
        launches_per_graph=count,
        artifacts=artifacts,
        checks=checks,
        raw=raw,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=["mm", "vector_add"])
    parser.add_argument("mode", choices=["main", "repeat", "confirm"])
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    torch.set_num_threads(4)
    native.init()
    rows = [r for r in read(HERE / "shape_results.json") if r["op"] == args.op]
    for i in args.indices if args.indices else range(len(rows)):
        assert rows[i]["index"] == i
        target = args.output / args.op / args.mode / f"{i:02}.json"
        if target.exists():
            raise FileExistsError(target)
        write(target, measure(args.op, i, rows[i], args.mode))
        print(args.op, i, args.mode, flush=True)


if __name__ == "__main__":
    main()
