"""Compile unmodified extracted FlagGems kernel bodies with explicit frozen configs."""

import ast
import importlib.util
import os
import statistics
from pathlib import Path

import native
import torch
import triton.language as tl
from baselines import write
from freeze import HERE, digest, freeze
from timing import TimedGraph

REPO = Path("/root/FlagGems")
OPS = REPO / "src/flag_gems/runtime/backend/_ascend/ops"
OUT = HERE / "audit_results/flaggems_load_v1"


def extract(file, names):
    raw = (OPS / file).read_text()
    tree = ast.parse(raw)
    bodies = [
        "@triton.jit\n" + ast.get_source_segment(raw, n)
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    assert len(bodies) == len(names)
    text = (
        "import triton\nimport triton.language as tl\n"
        "import triton.language.extra.cann.extension as al\n\n"
        + "\n\n".join(bodies)
        + "\n"
    )
    path = OUT / (file.removesuffix(".py") + "_extracted.py")
    freeze(path, text)
    spec = importlib.util.spec_from_file_location("probe_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, dict(
        file=str(OPS / file), sha256=digest(raw), extracted_sha256=digest(text)
    )


def record(name, compiled, launch, provenance):
    artifacts = {}
    for stage in ["ttir", "ttadapter", "bcmlir"]:
        text = compiled.asm[stage]
        path = OUT / name / (stage + ".mlir")
        freeze(path, text)
        artifacts[stage] = dict(file=str(path.relative_to(HERE)), sha256=digest(text))
    ir = compiled.asm["ttadapter"]
    graph = TimedGraph([launch], count=16)
    raw = [graph.sample(20) for _ in range(5)]
    return dict(
        name=name,
        device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        provenance=provenance,
        artifacts=artifacts,
        npubin=digest(compiled.kernel),
        raw_us=raw,
        median_us=statistics.median(raw),
        lowering=dict(
            discrete=ir.count("DiscreteMemAccess"),
            single_load=ir.count("memref.load"),
            block_copy=ir.count("memref.copy"),
            matmul=ir.count("linalg.matmul"),
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(20261209)
    native.init()
    mm, provenance = extract("mm.py", ["mm_kernel", "_mm_rectangular_kernel"])
    results = []
    for n in [512, 2048]:
        a, b = (
            torch.randn((n, n), device="npu", dtype=torch.float16) for _ in range(2)
        )
        c = torch.empty_like(a)
        grid = ((n // 128) ** 2,)
        common_opts = dict(
            multibuffer=True,
            unit_flag=True,
            sync_solver=False,
            num_warps=4,
            num_stages=4,
        )
        args = (a, b, c, n, n, n, n, 1, n, 1, n, 1)
        opts = dict(
            dot_out_dtype=tl.float32,
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=32,
            GROUP_M=1,
            SPLIT_K=1,
            EVEN_K=True,
            DIVISIBLE_M=True,
            DIVISIBLE_N=True,
            **common_opts,
        )
        funcs = dict(
            mm_kernel=(mm.mm_kernel, args, opts),
            rectangular=(
                mm._mm_rectangular_kernel,
                (a, b, c, n, n, n, 128, 128, 32),
                common_opts,
            ),
        )
        ref = (a.cpu().float() @ b.cpu().float()).half()
        for label, (fn, fn_args, fn_opts) in funcs.items():
            c.fill_(float("nan"))
            compiled = fn[grid](*fn_args, **fn_opts)
            torch.testing.assert_close(c.cpu(), ref, atol=0.01, rtol=0.001)

            def launch(fn=fn, fn_args=fn_args, fn_opts=fn_opts):
                return fn[grid](*fn_args, **fn_opts)

            result = record(f"{label}_{n}", compiled, launch, provenance)
            result.update(shape=[n, n, n], options=fn_opts, correctness=True)
            # dtype objects are serialized by their spelling, not Python identity.
            result["options"] = {
                k: str(v) if k == "dot_out_dtype" else v for k, v in fn_opts.items()
            }
            results.append(result)
            write(OUT / (result["name"] + ".json"), result)
            print(result["name"], result["lowering"], result["median_us"], flush=True)
    clamp, provenance = extract("clamp_max_.py", ["clamp_max_gs", "clamp_max_bp"])
    for label, dtype in [
        ("clamp_max_gs", torch.float32),
        ("clamp_max_bp", torch.float16),
    ]:
        x = torch.randn((131073,), device="npu", dtype=dtype)
        original = x.cpu().clone()
        fn = getattr(clamp, label)
        block = 4096 if dtype == torch.float32 else 8192

        def launch():
            return fn[(32,)](x, x.numel(), 0.5, BLOCK=block, num_warps=8)

        compiled = launch()
        torch.testing.assert_close(x.cpu(), original.clamp_max(0.5), atol=0, rtol=0)
        result = record(label, compiled, launch, provenance)
        result.update(correctness=True, shape=[131073], dtype=str(dtype))
        results.append(result)
        write(OUT / (label + ".json"), result)
        print(label, result["lowering"], result["median_us"], flush=True)
    write(OUT / "summary.json", results)
