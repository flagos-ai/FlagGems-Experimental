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


def read(path):
    return json.loads((HERE / path).read_text())


def rewrite(text, cfg):
    # Runtime divisibility guard preserves the full boundary path for irregular shapes.
    bm, bn, bk = cfg[:3]
    guard = ""
    for dim, tile in zip(("M", "N", "K"), (bm, bn, bk)):
        guard += f"    %fast_tile_{dim} = arith.constant {tile} : i32\n    %fast_rem_{dim} = arith.remsi %{dim}, %fast_tile_{dim} : i32\n    %fast_ok_{dim} = arith.cmpi eq, %fast_rem_{dim}, %fast_zero : i32\n"  # noqa: E501
    guard = (
        "    %fast_zero = arith.constant 0 : i32\n"
        + guard
        + "    %fast_mn = arith.andi %fast_ok_M, %fast_ok_N : i1\n    %fast_all = arith.andi %fast_mn, %fast_ok_K : i1\n"  # noqa: E501
    )
    pos = text.index("    %")
    text = text[:pos] + guard + text[pos:]
    pattern = r"^(\s+)(%\w+) = tt.load (%\w+) \{boundaryCheck = array<i32: 0, 1>, padding = 1 : i32\} : !tt.ptr<(tensor<[^>]+>)>(.*)$"  # noqa: E501
    count = 0

    def replace(m):
        nonlocal count
        count += 1
        indent, val, ptr, ty, loc = m.groups()
        return f"{indent}{val} = scf.if %fast_all -> ({ty}) {{\n{indent}  %fast_load_{count} = tt.load {ptr} : !tt.ptr<{ty}>\n{indent}  scf.yield %fast_load_{count} : {ty}\n{indent}}} else {{\n{indent}  %safe_load_{count} = tt.load {ptr} {{boundaryCheck = array<i32: 0, 1>, padding = 1 : i32}} : !tt.ptr<{ty}>\n{indent}  scf.yield %safe_load_{count} : {ty}\n{indent}}}{loc}"  # noqa: E501

    text = re.sub(pattern, replace, text, flags=re.M)
    assert count == 2, count
    return text


def run(i, mode, screen=False):
    row = next(
        r for r in read("shape_results.json") if r["op"] == "mm" and r["index"] == i
    )
    cfg = read(f"results/mm_autotune_v1/{i:02}.json")["selected"]
    shape = row["shape"]
    seed = (42 if mode == "main" else 123) + i
    torch.manual_seed(seed)
    case = cases.make("mm", shape, cases.load("mm"), mm_config=cfg)
    _, grid, args, opts = case.steps[0]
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
    freeze(folder / "guarded_loads_v1.ttir", candidate)
    kernels = {
        label: native.from_file(folder / name, opts, abi)
        for label, name in [
            ("baseline", "baseline.ttir"),
            ("candidate", "guarded_loads_v1.ttir"),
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
        print("VERIFY", label, flush=True)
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
                        else "guarded_loads_v1.ttir"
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
        source_sha256=digest((ROOT / "repaired_triton.py").read_bytes()),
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
    a = p.parse_args()
    torch.set_num_threads(4)
    native.init()
    for i in a.indices if a.indices else range(31):
        run(i, a.mode, a.screen)
