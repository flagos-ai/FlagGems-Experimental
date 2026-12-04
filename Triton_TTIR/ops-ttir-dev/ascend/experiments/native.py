"""File-entry glue for the installed FlagTree 0.7.0 Ascend backend."""

import dataclasses
import json
import os
import re

import triton
from freeze import HERE, digest, freeze
from triton._C.libtriton import ascend
from triton.backends.ascend.compiler import AscendBackend
from triton.runtime import driver


def init():
    assert driver.active.get_current_target().arch == "Ascend910_9382"
    assert not triton.knobs.compilation.override
    assert getattr(triton.knobs.runtime, "add_stages_inspection_hook", None) is None
    assert not os.environ.get("TRITON_KERNEL_OVERRIDE")
    orig = AscendBackend.load_dialects

    # The source CodeGenerator also invokes parse_attr on a fresh context. It enables
    # parsing the exact same opaque target attribute, without modifying any IR or pass.
    def load(self, ctx):
        orig(self, ctx)
        ascend.ir.ascendnpu_ir_builder(ctx, self.target.arch).parse_attr(
            f'#hacc.target<"{self.target.arch}">'
        )

    AscendBackend.load_dialects = load


def hashes(ck):
    return {k: digest(v) for k, v in ck.asm.items() if k != "source"}


def path_for(op, key, name):
    return HERE / "ir" / op / key / (name + ".ttir")


def from_file(path, options, expected_types):
    ck = triton.compile(str(path), options=options)
    assert ck.src.ext == "ttir" and digest(ck.src.src) == digest(path.read_bytes())

    # Signless IR integers and f16/f32/f64 are encoded differently in the host launcher.
    # Verify each normalized type before supplying the source ABI spelling to the native launcher.
    def ir_type(t):
        return re.sub(r"(?<=\*)?u(?=\d)", "i", t.replace("fp", "f"))

    assert [ir_type(v) for v in expected_types] == [
        ir_type(v) for v in ck.src.signature.values()
    ], (ck.src.signature, expected_types)
    ck.src.signature = dict(enumerate(expected_types))
    return ck


def baseline(op, step):
    fn, grid, args, opts = step
    src = fn[grid](*args, **opts)
    ir = src.asm["ttir"]
    backend = AscendBackend(src.metadata.target)
    parsed = dataclasses.asdict(backend.parse_options(opts))
    key = digest(ir + json.dumps(parsed, sort_keys=True, default=str))[:20]
    path = path_for(op, key, "baseline")
    freeze(path, ir)
    typ = src.src.signature
    positions = [j for j, n in enumerate(fn.arg_names) if typ[n] != "constexpr"]
    abi = [typ[fn.arg_names[j]] for j in positions]
    base = from_file(path, opts, abi)
    sh, bh = hashes(src), hashes(base)
    meta_base = base.metadata._asdict()
    assert all(
        getattr(src.metadata, k) == v for k, v in meta_base.items() if k != "hash"
    ), "source/file metadata mismatch"
    # mlirbc embeds serialization metadata; compare its decoded text separately.
    assert digest(path.read_bytes()) == sh["ttir"]
    for stage in ("ttadapter", "bcmlir", "npubin"):
        assert (
            sh[stage] == bh[stage]
        ), f"source/file mismatch at {stage}: {sh[stage]} vs {bh[stage]}"
    record = dict(
        key=key,
        name=fn.__name__,
        options=opts,
        parsed_options=parsed,
        source=sh,
        baseline=bh,
        abi=abi,
        runtime_indices=positions,
        grid=grid,
    )
    return base, record


def launcher(ck, step, rec):
    _, grid, args, _ = step
    runner = ck[grid]
    runtime = tuple(args[i] for i in rec["runtime_indices"])
    return lambda: runner(*runtime)
