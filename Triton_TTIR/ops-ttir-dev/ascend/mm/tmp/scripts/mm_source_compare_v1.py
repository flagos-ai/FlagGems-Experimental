"""Compare a Triton source block-pointer kernel to frozen TTIR and tutorial artifacts."""

# A direct CLI launch can resolve this operator-local script outside the engine.
if __name__ == "__main__" and __package__ is None:
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments"))

import argparse
import os
import statistics

import cases
import mm_block_ptr_source_v1 as source
import native
import torch
from accuracy import verify
from baselines import write
from freeze import HERE, digest, freeze
from round3_run import read
from timing import TimedGraph, paired


def run(index, seed, output, graph_count=1):
    row = next(
        r for r in read("shape_results.json") if r["op"] == "mm" and r["index"] == index
    )
    rec = read(f"round3/results/block_loads_v2/repeat/mm/{index:02}.json")
    base = read(row["baseline_record"])["stages"][0]
    cfg = read(f"results/mm_autotune_v1/{index:02}.json")["selected"]
    torch.manual_seed(seed + index)
    case = cases.make("mm", rec["shape"], cases.load("mm"), mm_config=cfg)
    step = case.steps[0]
    args, opts, grid = step[2], step[3], step[1]
    assert args[7] == 1 and args[9] == 1
    snapshot = [x.cpu().clone() for x in case.inputs]
    case.clear()
    compiled = source.matmul_kernel[grid](*args, **opts)
    source_artifacts = {}
    for stage in ("ttir", "ttadapter", "bcmlir"):
        artifact = compiled.asm[stage]
        path = output / "artifacts" / f"{index:02}" / f"source.{stage}.mlir"
        freeze(path, artifact)
        source_artifacts[stage] = dict(
            file=str(path.relative_to(HERE)), sha256=digest(artifact)
        )
    source_artifacts["npubin"] = digest(compiled.kernel)
    funcs = {"source": lambda: source.matmul_kernel[grid](*args, **opts)}
    labels = ["candidate"] + (
        ["original"] if graph_count == 1 and index in (0, 14, 30) else []
    )
    for label in labels:
        artifact = rec["stages"][0][label]
        kernel = native.from_file(HERE / artifact["file"], opts, base["abi"])
        assert digest(kernel.kernel) == artifact["npubin"]
        funcs[label] = native.launcher(kernel, step, base)
    correctness = {}
    candidate_output = None
    for label, fn in funcs.items():
        case.clear()
        fn()
        correctness[label] = verify("mm", rec["shape"], case)
        got = case.buffers[0][0].cpu()
        if label == "source":
            candidate_output = got.clone()
        elif label == "candidate":
            assert torch.equal(got, candidate_output), "source/TTIR output mismatch"
        assert all(torch.equal(x.cpu(), old) for x, old in zip(case.inputs, snapshot))
    graphs = {label: TimedGraph([fn], count=graph_count) for label, fn in funcs.items()}
    graphs["source_control"] = TimedGraph([funcs["source"]], count=graph_count)
    for graph in graphs.values():
        case.clear()
        graph.elapsed(1)
        verify("mm", rec["shape"], case)
    raw = paired(graphs, 7, 20, seed + index)

    def ratio(a, b):
        return statistics.median(r["us"][a] / r["us"][b] for r in raw)

    ir = compiled.asm["ttadapter"]
    return dict(
        shape=rec["shape"],
        index=index,
        seed=seed,
        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        launches_per_graph=graph_count,
        config=cfg,
        source_file="mm_block_ptr_source_v1.py",
        source_sha256=digest((HERE / "mm_block_ptr_source_v1.py").read_bytes()),
        source_artifacts=source_artifacts,
        frozen_stage=rec["stages"][0],
        correctness=correctness,
        source_candidate_equal=True,
        source_candidate_binary_equal=source_artifacts["npubin"]
        == rec["stages"][0]["candidate"]["npubin"],
        lowering=dict(
            discrete=ir.count("DiscreteMemAccess"),
            single_load=ir.count("memref.load"),
            block_copy=ir.count("memref.copy"),
        ),
        raw=raw,
        us={k: statistics.median(r["us"][k] for r in raw) for k in graphs},
        candidate_over_source=ratio("candidate", "source"),
        aa=ratio("source", "source_control"),
        original_over_source=(
            ratio("original", "source") if "original" in funcs else None
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--graph-count", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(4)
    native.init()
    output = HERE / args.output
    for i in args.indices if args.indices is not None else range(31):
        dest = output / f"{i:02}.json"
        assert not dest.exists(), dest
        result = run(i, args.seed, output, args.graph_count)
        write(dest, result)
        print(
            i,
            result["us"],
            result["candidate_over_source"],
            result["source_candidate_binary_equal"],
            flush=True,
        )
