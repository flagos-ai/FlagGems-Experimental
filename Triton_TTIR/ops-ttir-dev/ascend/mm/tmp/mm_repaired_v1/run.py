"""Export repaired source, verify file pipeline, and measure guarded interior TTIR loads."""

import argparse
import json
import os
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments"))
import cases  # noqa: E402
import native  # noqa: E402
import repaired_triton as source  # noqa: E402
import torch  # noqa: E402
from accuracy import verify  # noqa: E402
from baselines import write  # noqa: E402
from freeze import HERE, digest, freeze  # noqa: E402
from timing import TimedGraph, paired  # noqa: E402

ROOT = HERE / "mm_repaired_v1"
SOURCE_ROOT = ROOT


def read(path):
    return json.loads((HERE / path).read_text())


def rewrite(text, cfg):
    pattern = r"(    (%\w+) = scf.for (%\w+) = (%\w+) to (%\w+) step (%\w+) iter_args\((%\w+) = (%\w+)\) -> \((tensor<[^>]+>)\)  : i32 \{\n)(.*?)(    \}[^\n]*)"  # noqa: E501
    m = re.search(pattern, text, re.S)
    assert m
    head, result, iv, start, end, step, acc, initial, ty, body, tail = m.groups()
    ym = re.search(r"      scf.yield (%\w+) :", body)
    assert ym
    first_out = ym.group(1)
    core = body[: ym.start()]
    definitions = re.findall(r"(%\w+) =", core)
    names = {name: name + "_second" for name in definitions}
    names[iv] = "%next_k"
    names[acc] = first_out
    second = re.sub(r"%\w+", lambda x: names.get(x.group(), x.group()), core)
    second_out = names[first_out]
    new_head = head.replace("to " + end, "to %unroll_count")
    core = re.sub(r"%\w+", lambda x: "%base_k" if x.group() == iv else x.group(), core)
    new_body = (
        f"      %base_k = arith.muli {iv}, %unroll_two : i32\n"
        + core
        + f"      %next_k = arith.addi %base_k, {step} : i32\n"
        + second
        + f"      scf.yield {second_out} : {ty}\n"
    )
    setup = f"    %unroll_two = arith.constant 2 : i32\n    %unroll_plus = arith.addi {end}, {step} : i32\n    %unroll_count = arith.divsi %unroll_plus, %unroll_two : i32\n"  # noqa: E501
    start_position = m.start()
    end_position = m.end()
    return (
        text[:start_position] + setup + new_head + new_body + tail + text[end_position:]
    )


def run(i, mode, screen=False):
    destination = ROOT / "results" / ("screen" if screen else mode) / f"{i:02}.json"
    assert not destination.exists(), destination
    row = next(
        r for r in read("shape_results.json") if r["op"] == "mm" and r["index"] == i
    )
    cfg = read(f"results/mm_autotune_v1/{i:02}.json")["selected"]
    shape = row["shape"]
    seed = (42 if mode == "main" else 123) + i
    torch.manual_seed(seed)
    case = cases.make("mm", shape, cases.load("mm"), mm_config=cfg)
    _, grid, args, opts = case.steps[0]
    assert args[7] == 1 and args[9] == 1, "unit inner strides required"
    step = (source.matmul_kernel, grid, args, opts)
    case.clear()
    src = source.matmul_kernel[grid](*args, **opts)
    types = src.src.signature
    positions = [
        j
        for j, n in enumerate(source.matmul_kernel.arg_names)
        if types[n] != "constexpr"
    ]
    abi = [types[source.matmul_kernel.arg_names[j]] for j in positions]
    rec = {"runtime_indices": positions}
    folder = ROOT / "ttir" / digest(src.asm["ttir"])[:20]
    freeze(folder / "baseline.ttir", src.asm["ttir"])
    candidate = rewrite(src.asm["ttir"], cfg)
    freeze(folder / "unroll2_padded_v3.ttir", candidate)
    kernels = {
        label: native.from_file(folder / name, opts, abi)
        for label, name in [
            ("baseline", "baseline.ttir"),
            ("candidate", "unroll2_padded_v3.ttir"),
        ]
    }
    for stage in ("ttadapter", "bcmlir", "npubin"):
        assert (
            native.hashes(src)[stage] == native.hashes(kernels["baseline"])[stage]
        ), stage
    funcs = {label: native.launcher(ck, step, rec) for label, ck in kernels.items()}
    correctness = {}
    snapshot = [x.cpu().clone() for x in case.inputs]
    outputs = []
    for label, fn in funcs.items():
        case.clear()
        fn()
        correctness[label] = verify("mm", shape, case)
        outputs.append(case.buffers[0][0].cpu().clone())
        assert all(torch.equal(x.cpu(), old) for x, old in zip(case.inputs, snapshot))
    assert torch.equal(*outputs)
    artifacts = {}
    for label, ck in kernels.items():
        for stage in ("ttadapter", "bcmlir"):
            freeze(folder / f"{label}.{stage}.mlir", ck.asm[stage])
        ir = ck.asm["ttadapter"]
        artifacts[label] = {
            "file": str(
                (
                    folder
                    / (
                        "baseline.ttir"
                        if label == "baseline"
                        else "unroll2_padded_v3.ttir"
                    )
                ).relative_to(HERE)
            ),
            "hashes": native.hashes(ck),
            "lowering": {
                "block_copy": ir.count("memref.copy"),
                "single_load": ir.count("memref.load"),
                "discrete": ir.count("DiscreteMemAccess"),
            },
        }
    graphs = {label: TimedGraph([fn], count=1) for label, fn in funcs.items()}
    graphs["control"] = TimedGraph([funcs["baseline"]], count=1)
    for graph in graphs.values():
        case.clear()
        graph.elapsed(1)
        verify("mm", shape, case)
    raw = paired(graphs, 7, 20, seed)

    def ratio(a, b):
        return statistics.median(r["us"][a] / r["us"][b] for r in raw)

    result = dict(
        index=i,
        shape=shape,
        config=cfg,
        options=opts,
        abi=abi,
        runtime_indices=positions,
        grid=grid,
        source_sha256=digest((SOURCE_ROOT / "repaired_triton.py").read_bytes()),
        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        pipeline_equal=True,
        outputs_equal=True,
        correctness=correctness,
        artifacts=artifacts,
        raw=raw,
        us={k: statistics.median(r["us"][k] for r in raw) for k in graphs},
        speedup=ratio("baseline", "candidate"),
        aa=ratio("baseline", "control"),
    )
    write(ROOT / "results" / ("screen" if screen else mode) / f"{i:02}.json", result)
    print(i, result["us"], result["speedup"], result["aa"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["main", "repeat"])
    p.add_argument("--indices", nargs="+", type=int)
    p.add_argument("--screen", action="store_true")
    p.add_argument("--output-root", type=Path)
    a = p.parse_args()
    if a.output_root is not None:
        ROOT = a.output_root.resolve()
    torch.set_num_threads(4)
    native.init()
    for i in a.indices if a.indices else range(31):
        run(i, a.mode, a.screen)
