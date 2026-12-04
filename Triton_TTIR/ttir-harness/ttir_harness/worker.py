"""One fresh device process per measurement block. Only init and port import a kernel source."""

import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import subprocess
import sys
from importlib import metadata
from statistics import median

import torch
import triton
from triton.runtime import driver

from .common import digest, implementation_sha256, module_at, read, save, write


def configure(device):
    if device == "npu":
        import torch_npu
        from triton._C.libtriton import ascend
        from triton.backends.ascend.compiler import AscendBackend

        original = AscendBackend.load_dialects

        def load(backend, context):
            original(backend, context)
            ascend.ir.ascendnpu_ir_builder(context, backend.target.arch).parse_attr(
                f'#hacc.target<"{backend.target.arch}">'
            )

        AscendBackend.load_dialects = load
    if (
        triton.knobs.compilation.override
        or os.getenv("TRITON_KERNEL_OVERRIDE")
        or getattr(triton.knobs.runtime, "add_stages_inspection_hook", None)
    ):
        raise ValueError("Compiler overrides conflict with frozen file inputs")
    torch.set_num_threads(2)
    return getattr(torch, device)


def environment(device):
    target = driver.active.get_current_target()
    package = "flagtree" if device == "npu" else "triton"
    from triton._C import libtriton

    envkey = "ASCEND_RT_VISIBLE_DEVICES" if device == "npu" else "CUDA_VISIBLE_DEVICES"
    env = dict(
        target=str(target),
        device=device,
        visible=os.getenv(envkey, "default"),
        device_name=getattr(torch, device).get_device_name(0),
        host=platform.node(),
        system=platform.platform(),
        python=sys.version.split()[0],
        torch=str(torch.__version__),
        triton=triton.__version__,
        compiler_distribution=metadata.version(package),
        libtriton=digest(Path(libtriton.__file__)),
    )
    if device == "npu":
        env["torch_npu"] = metadata.version("torch-npu")
        env["runtime_path"] = os.getenv("ASCEND_HOME_PATH")
    else:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        if getattr(props, "uuid", None) is not None:
            env["device_uuid"] = str(props.uuid)
    tool = shutil.which("npu-smi" if device == "npu" else "nvidia-smi")
    if tool:
        command = [tool, "info"] if device == "npu" else [tool]
        info = subprocess.run(command, capture_output=True, text=True, timeout=20)
        env["device_snapshot"] = info.stdout
    return env


def contract(case, *, include_bindings=True):
    if (
        not case.outputs
        or case.outputs.keys() != case.expected.keys()
        or case.outputs.keys() != case.tolerances.keys()
    ):
        raise ValueError("provide a reference and (rtol, atol) for every output")
    for name, (rtol, atol) in case.tolerances.items():
        if not all(math.isfinite(v) and v >= 0 for v in (rtol, atol)):
            raise ValueError(f"invalid numerical tolerance for {name}")
    if case.options.get("ir_override"):
        raise ValueError("ir_override would replace a frozen compilation stage")
    args = []
    storages = {}
    bindings = {}
    for arg in case.args:
        if isinstance(arg, torch.Tensor):
            storage = (arg.device, arg.untyped_storage().data_ptr())
            group = storages.setdefault(storage, len(args))
            bindings[str(len(args))] = [group, arg.storage_offset()]
            args.append(
                dict(
                    dtype=str(arg.dtype),
                    shape=list(arg.shape),
                    stride=list(arg.stride()),
                    device=str(arg.device),
                    aligned16=arg.data_ptr() % 16 == 0,
                )
            )
        else:
            args.append(arg)
    grid = list(case.grid)
    if not 1 <= len(grid) <= 3 or any(type(n) is not int or n <= 0 for n in grid):
        raise ValueError("invalid launch grid")
    spec = dict(
        grid=grid + [1] * (3 - len(grid)),
        args=args,
        options=case.options,
        outputs=list(case.outputs),
        tolerances={k: list(v) for k, v in case.tolerances.items()},
        repeat_safe=case.repeat_safe,
    )
    if include_bindings:
        # Absolute addresses change between processes. Record the storage group
        # and view instead, so checks remain attached to the actual launch buffers.
        outputs = {}
        for name, tensor in case.outputs.items():
            storage = (tensor.device, tensor.untyped_storage().data_ptr())
            if storage not in storages:
                raise ValueError(f"output {name} does not share storage with a kernel argument")
            outputs[name] = dict(
                group=storages[storage], offset=tensor.storage_offset(), dtype=str(tensor.dtype),
                shape=list(tensor.shape), stride=list(tensor.stride()),
            )
        spec["bindings"] = dict(args=bindings, outputs=outputs)
    return spec


def tensor_hash(tensor):
    host = tensor.detach().cpu().contiguous()
    return digest(memoryview(host.reshape(-1).view(torch.uint8).numpy()))


def prepare_case(case):
    case.expected = {name: value.detach().cpu().clone() for name, value in case.expected.items()}
    tensors = {i: arg for i, arg in enumerate(case.args) if isinstance(arg, torch.Tensor)}
    writable = list(case.outputs.values()) if case.repeat_safe else [*case.outputs.values(), *tensors.values()]
    snapshots = {}
    for tensor in writable:
        storage = tensor.untyped_storage()
        key = (tensor.device, storage.data_ptr())
        if key not in snapshots:
            # A single flat byte view preserves aliases, padding, and overlapping
            # logical output views. Device-to-host copies occur before warmup.
            raw = torch.empty(0, device=tensor.device, dtype=torch.uint8)
            raw.set_(storage, 0, (storage.nbytes(),), (1,))
            snapshots[key] = (raw, raw.to(device="cpu", copy=True))
    adapter_reset = case.reset

    def reset():
        # Preserve in-place inputs and keep partially written outputs from
        # inheriting the previous arm's answer. Copies precede timing events.
        with torch.no_grad():
            for raw, initial in snapshots.values():
                raw.copy_(initial)
        adapter_reset()

    case.reset = reset
    case.reset()
    readonly = {
        i: arg for i, arg in tensors.items()
        if (arg.device, arg.untyped_storage().data_ptr()) not in snapshots
    }
    input_hashes = {str(i): tensor_hash(arg) for i, arg in readonly.items()}
    adapter_check = case.check_extra

    def check():
        for i, arg in readonly.items():
            if tensor_hash(arg) != input_hashes[str(i)]:
                raise ValueError(f"repeat-safe launch modified read-only argument {i}")
        adapter_check()

    case.check_extra = check
    return dict(
        readonly_input_sha256=input_hashes,
        reference_sha256={name: tensor_hash(v) for name, v in case.expected.items()},
    )


def verify(case, launch, api):
    case.reset()
    launch()
    api.synchronize()
    outputs = {}
    for name, tensor in case.outputs.items():
        actual = tensor.detach().cpu()
        expected = case.expected[name].detach().cpu()
        rtol, atol = case.tolerances[name]
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, equal_nan=True)
        outputs[name] = tensor_hash(actual)
    case.check_extra()
    return outputs


def ir_type(s):
    return re.sub(r"(?<=\*)?u(?=\d)", "i", s.replace("fp", "f"))


def compile_file(path, sig, case):
    options = sig.get("compile_options", case.options)
    if options.get("ir_override"):
        raise ValueError("ir_override would replace a frozen compilation stage")
    ck = triton.compile(str(path.resolve()), options=options)
    if ck.src.ext != "ttir" or digest(ck.src.src) != digest(path):
        raise ValueError("backend did not compile the requested TTIR file")
    if list(map(ir_type, ck.src.signature.values())) != list(map(ir_type, sig["abi"])):
        raise ValueError("candidate ABI differs from source ABI")
    if ck.name != sig["entry"]:
        raise ValueError("candidate entry symbol changed")
    ck.src.signature = dict(enumerate(sig["abi"]))
    args = tuple(case.args[i] for i in sig["indices"])
    launch = ck[tuple(sig["contract"]["grid"])]
    return ck, lambda: launch(*args)


def describe(ck, device):
    stages = ("ttadapter", "bcmlir", "npubin") if device == "npu" else ("llir", "ptx", "cubin")
    return dict(
        stages={k: digest(ck.asm[k]) for k in stages},
        binary=digest(ck.asm[stages[-1]]),
        target=str(ck.metadata.target),
        resources={
            n: getattr(ck.metadata, n, None) for n in ("required_ub_bits", "shared", "num_warps")
        },
        registers=getattr(ck, "n_regs", None),
        spills=getattr(ck, "n_spills", None),
    )


def check_compilation(ck, init):
    if str(ck.metadata.target) != init["baseline"]["target"]:
        raise ValueError("compiler target differs from frozen baseline")
    for opt, expected in init["resolved_options"].items():
        if str(getattr(ck.metadata, opt)) != expected:
            raise ValueError(f"backend option differs from frozen baseline: {opt}")


class Timer:
    def __init__(self, launch, case, api):
        self.api, self.case, self.launch = api, case, launch
        self.count = 8 if case.repeat_safe else 1
        self.stream = api.Stream()
        case.reset()
        launch()
        api.synchronize()
        if case.repeat_safe:
            graph_type = api.NPUGraph if hasattr(api, "NPUGraph") else api.CUDAGraph
            self.graph = graph_type()
            with api.stream(self.stream):
                with api.graph(self.graph, stream=self.stream):
                    for _ in range(self.count):
                        launch()
                self.graph.replay()
            api.synchronize()
        self.us = self.elapsed(2)

    def elapsed(self, reps):
        total = 0.0
        with self.api.stream(self.stream):
            if self.case.repeat_safe:
                a, b = (self.api.Event(enable_timing=True) for _ in range(2))
                a.record()
                for _ in range(reps):
                    self.graph.replay()
                b.record()
                b.synchronize()
                return a.elapsed_time(b) * 1000 / (reps * self.count)
            for _ in range(reps):
                self.case.reset()
                a, b = (self.api.Event(enable_timing=True) for _ in range(2))
                a.record()
                self.launch()
                b.record()
                b.synchronize()
                total += a.elapsed_time(b) * 1000
        return total / reps

    def repetitions(self, ms):
        return max(1, min(1000, math.ceil(ms * 1000 / max(self.us * self.count, 1))))


def measure(callables, case, api, policy, seed, *, legacy=False):
    timers = {k: Timer(v, case, api) for k, v in callables.items()}
    timers["control"] = timers["baseline"] if legacy else Timer(callables["baseline"], case, api)
    repetitions = {
        arm: timer.repetitions(policy["sample_ms"])
        for arm, timer in timers.items()
    }
    if not legacy:
        repetitions = dict.fromkeys(timers, min(repetitions.values()))
    rng = random.Random(seed)
    rows = []
    for _ in range(policy["pairs"]):
        order = list(timers)
        rng.shuffle(order)
        values = {k: timers[k].elapsed(repetitions[k]) for k in order}
        if not all(v > 0 and math.isfinite(v) for v in values.values()):
            raise ValueError("invalid event timing")
        rows.append(dict(order=order, us=values))
    return dict(
        seed=seed,
        pid=os.getpid(),
        rows=rows,
        protocol="per_arm_v1" if legacy else "matched_repetitions_v2",
        mode="graph" if case.repeat_safe else "reset_per_launch",
        launches_per_repetition=timers["baseline"].count,
        repetitions_per_sample=repetitions,
        median_us={k: median(row["us"][k] for row in rows) for k in timers},
    )


def execute(run, mode, outfile, seed, paths):
    failure = dict(
        arm="unclassified", mode=mode, seed=seed, implementation_sha256=implementation_sha256()
    )
    try:
        execute_block(run, mode, outfile, seed, paths, failure)
    except Exception as exc:
        save(
            outfile.with_suffix(".error.json"),
            {**failure, "exception": type(exc).__name__, "reason": str(exc)},
        )
        raise


def execute_block(run, mode, outfile, seed, paths, failure):
    task = read(run / "task.json")
    device = task["device"]
    api = configure(device)
    env = environment(device)
    init = {} if mode == "init" else read(run / "init.json")
    if mode != "init":
        frozen = init["environment"]
        if any(env[k] != frozen[k] for k in frozen if k != "device_snapshot"):
            raise ValueError("device/compiler environment differs from frozen run")
    frozen_case = run / "case_snapshot.py"
    if digest(frozen_case) != task["case_hash"]:
        raise ValueError("frozen case adapter changed")
    frozen_source = run / "original_triton.py"
    if mode == "init" and digest(frozen_source) != task["source_hash"]:
        raise ValueError("frozen Triton source changed")
    from triton.runtime.jit import JITFunction

    original_jit_run = JITFunction.run

    def prohibit_source_launch(*args, **kwargs):
        raise RuntimeError(
            "a TTIR worker cannot launch a Python JIT kernel; use an independent case oracle"
        )

    JITFunction.run = prohibit_source_launch
    case = module_at(frozen_case, task["case_file"]).build(tuple(task["shape"]), device, seed)
    spec = contract(case, include_bindings=mode == "init" or "bindings" in init["signature"]["contract"])
    result = dict(
        seed=seed, implementation_sha256=failure["implementation_sha256"], case_evidence=prepare_case(case)
    )
    if mode == "init":
        JITFunction.run = original_jit_run
        fn = getattr(module_at(frozen_source, task["source"], source_location=True), task["kernel"])

        def original():
            return fn[tuple(spec["grid"])](*case.args, **case.options)

        case.reset()
        source = original()
        if getattr(source.metadata, "ir_override", None):
            raise ValueError("source configuration overrides a frozen compilation stage")
        oracle = verify(case, original, api)
        write(run / "baseline.ttir", source.asm["ttir"])
        # Keep the original device result even when importing a file on a new backend fails.
        source_block = measure(dict(baseline=original), case, api, task["policy"], seed)
        save(
            run / "source_baseline.json",
            dict(
                environment=env,
                implementation_sha256=result["implementation_sha256"],
                outputs=oracle,
                case_evidence=result["case_evidence"],
                ttir_sha256=digest(run / "baseline.ttir"),
                timing=source_block,
                arm="Triton source",
            ),
        )
        indices = [i for i, k in enumerate(fn.arg_names) if source.src.signature[k] != "constexpr"]
        # An autotuner may choose backend options that the caller never passed.
        tuned = getattr(fn, "best_config", None)
        from triton.compiler.compiler import make_backend

        backend = make_backend(source.metadata.target)
        fields = vars(backend.parse_options(case.options))
        compile_options = dict(case.options)
        if tuned is not None:
            compile_options.update({k: v for k, v in tuned.all_kwargs().items() if k in fields})
        sig = dict(
            contract=spec,
            indices=indices,
            compile_options=compile_options,
            abi=[source.src.signature[fn.arg_names[i]] for i in indices],
            entry=source.name,
        )
        rebuilt, launch = compile_file(run / "baseline.ttir", sig, case)
        fdesc = describe(rebuilt, device)
        sdesc = describe(source, device)
        if fdesc["target"] != sdesc["target"]:
            raise ValueError("source and file compiler targets differ")
        for stage, sha256 in sdesc["stages"].items():
            if fdesc["stages"][stage] != sha256:
                raise ValueError(f"source and file identity comparison failed at {stage}")
        if verify(case, launch, api) != oracle:
            raise ValueError("source and file output digests differ")
        for opt in fields:
            if getattr(source.metadata, opt) != getattr(rebuilt.metadata, opt):
                raise ValueError(f"backend option differs: {opt}")
        result.update(
            signature=sig,
            environment=env,
            baseline=fdesc,
            source=sdesc,
            outputs=oracle,
            resolved_options={k: str(getattr(source.metadata, k)) for k in fields},
            timing=measure(dict(source=original, baseline=launch), case, api, task["policy"], seed),
        )
    else:
        sig = init["signature"]
        if spec != sig["contract"] or digest(run / "baseline.ttir") != task["baseline_hash"]:
            raise ValueError("frozen case or baseline mismatch")
        calls, descs, checked = {}, {}, {}
        result["ttir_inputs"] = {}
        for key, path in dict(baseline=run / "baseline.ttir", **paths).items():
            failure["arm"] = key
            ck, invoke = compile_file(Path(path), sig, case)
            result["ttir_inputs"][key] = digest(Path(path))
            descs[key] = describe(ck, device)
            check_compilation(ck, init)
            if key == "baseline" and descs[key]["binary"] != init["baseline"]["binary"]:
                raise ValueError("file baseline no longer reproduces original binary")
            checked[key] = verify(case, invoke, api)
            calls[key] = invoke
        if mode == "port":
            failure["arm"] = "port"
            JITFunction.run = original_jit_run
            result["source_sha256"] = digest(outfile.parent / "source_port.py")
            failure["source_sha256"] = result["source_sha256"]
            fn = getattr(module_at(outfile.parent / "source_port.py", task["source"]), task["kernel"])

            def port():
                return fn[tuple(spec["grid"])](*case.args, **case.options)

            case.reset()
            ck = port()
            check_compilation(ck, init)
            checked["port"] = verify(case, port, api)
            descs["port"] = describe(ck, device)
            calls["port"] = port
        failure["arm"] = "unclassified"  # subsequent timing interleaves all arms
        result.update(programs=descs, outputs=checked)
        if mode != "verify":
            result["timing"] = measure(
                calls, case, api, task["policy"], seed,
                legacy=init["timing"].get("protocol") != "matched_repetitions_v2",
            )
    save(outfile, result)


if __name__ == "__main__":
    run, mode, output, seed, paths = sys.argv[1:]
    execute(Path(run), mode, Path(output), int(seed), json.loads(paths))
