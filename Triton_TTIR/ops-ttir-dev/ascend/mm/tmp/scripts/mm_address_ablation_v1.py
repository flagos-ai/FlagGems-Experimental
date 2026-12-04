"""Factorial source-expression audit of the frozen tutorial's load lowering."""

# A direct CLI launch can resolve this operator-local script outside the engine.
if __name__ == "__main__" and __package__ is None:
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments"))

import ast
import importlib.util
import itertools
import re
import statistics
import sys

import native
import torch
from baselines import write
from freeze import H100_ROOT, HERE, digest, freeze
from timing import TimedGraph

OUT = HERE / "audit_results/mm_address_ablation_v1"


def make_source(shape_static, stride_static, no_wrap, recompute):
    raw = (H100_ROOT / "mm/original_triton.py").read_text()
    tree = ast.parse(raw)
    functions = {
        n.name: ast.get_source_segment(raw, n)
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
    }
    body = functions["matmul_kernel"]
    end = body.index("):")
    header = body[:end]
    names = (["M", "N", "K"] if shape_static else []) + (
        ["stride_am", "stride_ak", "stride_bk", "stride_bn", "stride_cm", "stride_cn"]
        if stride_static
        else []
    )
    for name in names:
        header = re.sub(r"\b" + name + r"(?=,)", name + ": tl.constexpr", header)
    body = header + body[end:]
    if no_wrap:
        body = body.replace(") % M", ")").replace(") % N", ")")
    if recompute:
        body = body.replace(
            "tl.load(a_ptrs,",
            "tl.load(a_ptr + offs_am[:, None] * stride_am + (offs_k[None, :] + k * BLOCK_SIZE_K) * stride_ak,",
        )
        body = body.replace(
            "tl.load(b_ptrs,",
            "tl.load(b_ptr + (offs_k[:, None] + k * BLOCK_SIZE_K) * stride_bk + offs_bn[None, :] * stride_bn,",
        )
        body = body.replace("        a_ptrs += BLOCK_SIZE_K * stride_ak\n", "")
        body = body.replace("        b_ptrs += BLOCK_SIZE_K * stride_bk\n", "")
    return (
        "import triton\nimport triton.language as tl\n\n@triton.jit\n"
        + functions["leaky_relu"]
        + "\n\n@triton.jit\n"
        + body
        + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(20261210)
    native.init()
    n = 512
    a, b = (torch.randn((n, n), device="npu", dtype=torch.float16) for _ in range(2))
    c = torch.empty_like(a)
    ref = (a.cpu().float() @ b.cpu().float()).half()
    config = (128, 128, 32, 8)
    args = (a, b, c, n, n, n, n, 1, n, 1, n, 1, *config, "")
    options = dict(num_warps=4, num_stages=4)
    results = []
    for flags in itertools.product([False, True], repeat=4):
        name = "s%d_t%d_w%d_r%d" % flags
        text = make_source(*flags)
        path = OUT / name / "source.py"
        freeze(path, text)
        spec = importlib.util.spec_from_file_location("address_" + name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        c.fill_(float("nan"))
        compiled = module.matmul_kernel[(16,)](*args, **options)
        torch.testing.assert_close(c.cpu(), ref, atol=0.01, rtol=0.001)
        for stage in ["ttir", "ttadapter", "bcmlir"]:
            freeze(OUT / name / (stage + ".mlir"), compiled.asm[stage])
        ir = compiled.asm["ttadapter"]

        def launch():
            return module.matmul_kernel[(16,)](*args, **options)

        graph = TimedGraph([launch], count=16)
        raw = [graph.sample(5) for _ in range(3)]
        result = dict(
            name=name,
            shape_static=flags[0],
            stride_static=flags[1],
            no_wrap=flags[2],
            recompute=flags[3],
            shape=[n, n, n],
            config=config,
            options=options,
            source_sha256=digest(text),
            npubin=digest(compiled.kernel),
            lowering=dict(
                discrete=ir.count("DiscreteMemAccess"),
                single_load=ir.count("memref.load"),
                block_copy=ir.count("memref.copy"),
            ),
            correctness=True,
            raw_us=raw,
            median_us=statistics.median(raw),
        )
        results.append(result)
        write(OUT / name / "result.json", result)
        print(name, result["lowering"], result["median_us"], flush=True)
    write(OUT / "summary.json", results)
