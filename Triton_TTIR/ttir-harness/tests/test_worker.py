import importlib.util
import inspect
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ttir_harness import Case
from ttir_harness.common import digest, implementation_sha256, module_at, read, save


class FrozenSourceTests(unittest.TestCase):
    def test_snapshot_supplies_executable_and_inspected_kernel_text(self):
        with tempfile.TemporaryDirectory() as d:
            snapshot = Path(d) / "snapshot.py"
            original = Path(d) / "source.py"
            frozen = "def kernel():\n    return 'frozen'\n"
            snapshot.write_text(frozen)
            original.write_text(frozen.replace("frozen", "changed"))
            fn = module_at(snapshot, original, source_location=True).kernel
            self.assertEqual(fn(), "frozen")
            self.assertEqual(inspect.getsource(fn), frozen)
            self.assertEqual(fn.__code__.co_filename, str(original))


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("triton"),
    "worker dependencies are optional",
)
class WorkerTests(unittest.TestCase):
    def test_worker_setup_exception_retains_diagnosis_without_blame_on_candidate(self):
        from ttir_harness.worker import execute

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaises(FileNotFoundError):
                execute(root, "trial", root / "screen.json", 7, {})
            error = read(root / "screen.error.json")
        self.assertEqual(error["implementation_sha256"], implementation_sha256())
        self.assertEqual(error["arm"], "unclassified")
        self.assertEqual(error["exception"], "FileNotFoundError")
        self.assertIn("task.json", error["reason"])

    def test_unwritten_output_does_not_inherit_baseline_answer(self):
        import torch
        from ttir_harness.worker import prepare_case, verify

        out = torch.tensor([-1, -1])
        ref = torch.tensor([2, 3])
        case = Case((out,), (1,), {"out": out}, {"out": ref}, {"out": (0, 0)})
        prepare_case(case)
        api = SimpleNamespace(synchronize=lambda: None)
        verify(case, lambda: out.copy_(ref), api)
        with self.assertRaises(AssertionError):
            verify(case, lambda: out[:1].copy_(ref[:1]), api)

    def test_in_place_output_restored_before_custom_reset(self):
        import torch
        from ttir_harness.worker import prepare_case, verify

        out = torch.tensor([1, 2])
        case = Case(
            (out,),
            (1,),
            {"out": out},
            {"out": torch.tensor([3, 4])},
            {"out": (0, 0)},
            reset=lambda: out.add_(1),
            repeat_safe=False,
        )
        prepare_case(case)
        api = SimpleNamespace(synchronize=lambda: None)
        first = verify(case, lambda: out.add_(1), api)
        self.assertEqual(first, verify(case, lambda: out.add_(1), api))

    def test_repeat_safe_rejects_input_store_and_stateful_resets_workspace(self):
        import torch
        from ttir_harness.worker import prepare_case, verify

        x, out = torch.tensor([7]), torch.tensor([0])
        case = Case((x, out), (1,), {"out": out}, {"out": torch.tensor([7])}, {"out": (0, 0)})
        api = SimpleNamespace(synchronize=lambda: None)
        prepare_case(case)

        def write_input():
            out.copy_(x)
            x.zero_()

        with self.assertRaisesRegex(ValueError, "read-only argument 0"):
            verify(case, write_input, api)
        x.fill_(7)
        case = Case(
            (x, out),
            (1,),
            {"out": out},
            {"out": torch.tensor([7])},
            {"out": (0, 0)},
            repeat_safe=False,
        )
        prepare_case(case)
        verify(case, write_input, api)
        self.assertEqual(x.item(), 0)
        case.reset()  # the same callback runs before each stateful timing event
        self.assertEqual(x.item(), 7)
        verify(case, write_input, api)

    def test_contract_binds_verified_output_to_argument_storage_and_view(self):
        import torch
        from ttir_harness.worker import contract

        def build():
            storage = torch.empty(12)
            return Case(
                (storage[4:], storage[:8]),
                (1,),
                {"out": storage[8:]},
                {"out": torch.zeros(4)},
                {"out": (0, 0)},
            )

        case = build()
        spec = contract(case)
        self.assertEqual(spec, contract(build()))
        self.assertEqual(spec["bindings"]["args"]["1"], [0, 0])
        self.assertEqual(spec["bindings"]["outputs"]["out"]["offset"], 8)
        case.outputs["out"] = case.args[1][:4]
        self.assertNotEqual(spec, contract(case))
        case.outputs["out"] = case.expected["out"]
        with self.assertRaisesRegex(ValueError, "kernel argument"):
            contract(case)
        case.tolerances["out"] = (float("inf"), 0)
        with self.assertRaisesRegex(ValueError, "tolerance"):
            contract(case)

    def test_frozen_compiler_options_include_settings_absent_from_adapter(self):
        from ttir_harness.worker import check_compilation

        init = {"baseline": {"target": "sm90"}, "resolved_options": {"enable_fp_fusion": "True"}}
        ck = SimpleNamespace(metadata=SimpleNamespace(target="sm90", enable_fp_fusion=False))
        with self.assertRaisesRegex(ValueError, "enable_fp_fusion"):
            check_compilation(ck, init)
        ck.metadata.enable_fp_fusion = True
        check_compilation(ck, init)
        ck.metadata.target = "sm80"
        with self.assertRaisesRegex(ValueError, "target"):
            check_compilation(ck, init)

    def test_matched_repetitions_and_independently_prepared_control(self):
        from ttir_harness.worker import measure

        class StubTimer:
            def __init__(self, launch, case, api):
                self.count = 8
                self.reps = launch

            def repetitions(self, ms):
                return self.reps

            def elapsed(self, reps):
                return reps

        with patch("ttir_harness.worker.Timer", side_effect=StubTimer) as timer:
            block = measure(
                {"baseline": 13, "candidate": 3},
                SimpleNamespace(repeat_safe=True),
                None,
                {"pairs": 3, "sample_ms": 2},
                33,
            )
        self.assertEqual(timer.call_count, 3)
        self.assertEqual(
            block["repetitions_per_sample"], {"baseline": 3, "control": 3, "candidate": 3}
        )
        for row in block["rows"]:
            self.assertEqual(set(row["order"]), set(block["median_us"]))
            self.assertEqual(set(row["us"].values()), {3})


@unittest.skipUnless(os.getenv("TTIR_RUN_DEVICE_TEST") == "1", "requires an idle accelerator")
class MissingStoreDeviceTests(unittest.TestCase):
    def test_wrong_source_port_preserves_valid_ttir_evidence(self):
        from test_device import SOURCE
        from ttir_harness.control import finalize
        from ttir_harness.matrix import summarize
        from ttir_harness.session import initialize, submit
        import torch

        device = "cuda" if torch.cuda.is_available() else "npu"
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source, run = root / "add.py", root / "run"
            source.write_text(SOURCE)
            initialize(
                run,
                source,
                "plus",
                source,
                [4097],
                device,
                dict(pairs=3, sample_ms=1, min_gain=10.0),
                root / "kb",
            )
            candidate = root / "comment.ttir"
            baseline = run / "baseline.ttir"
            candidate.write_text(baseline.read_text() + "\n// same arithmetic\n")
            port = root / "subtract.py"
            port.write_text(SOURCE.replace("x + y, i < N", "x - y, i < N"))
            method = root / "method.json"
            save(
                method,
                dict(
                    name="port negative control",
                    parent_sha256=digest(baseline),
                    hypothesis="comment preserves the computation",
                    mechanism="comment-only edit",
                    source_support="yes",
                    source_explanation="intentionally incorrect source port",
                    source_file=port.name,
                ),
            )
            attempt = submit(run, candidate, method)
            evidence = run / attempt["path"]
            self.assertIn(attempt["status"], {"identical_binary", "no_stable_gain"})
            self.assertEqual(attempt["source_port"]["status"], "failed")
            self.assertEqual(attempt["implementation_status"], "consistent")
            screen = read(evidence / "screen.json")
            self.assertEqual(screen["ttir_inputs"]["candidate"], digest(candidate))
            error = read(evidence / "port.error.json")
            self.assertEqual(error["arm"], "port")
            self.assertEqual(error["source_sha256"], digest(port))
            self.assertEqual(error["implementation_sha256"], implementation_sha256())
            self.assertEqual(error["exception"], "AssertionError")
            self.assertIn("Mismatched elements", error["reason"])
            self.assertEqual(finalize(run, "port control")["implementation_status"], "consistent")
            manifest = root / "matrix.json"
            save(manifest, {"cases": [dict(kernel="plus", shape=[4097], device=device, run="run")]})
            summary = summarize(manifest)
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["cohorts"][0]["implementation_status"], "consistent")

    def test_in_place_stateful_timing(self):
        source = """import torch, triton
import triton.language as tl
from ttir_harness import Case

@triton.jit
def increment(ptr, N: tl.constexpr):
    i = tl.arange(0, N)
    tl.store(ptr + i, tl.load(ptr + i) + 1.)

def build(shape, device, seed):
    x = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
    buf = x.to(device)
    return Case((buf, shape[0]), (1,), {"x": buf}, {"x": x + 1},
                {"x": (0, 0)}, repeat_safe=False)
"""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src, run = root / "inplace.py", root / "run"
            src.write_text(source)
            cli = [sys.executable, "-m", "ttir_harness"]
            subprocess.run(
                [
                    *cli,
                    "init",
                    "--run",
                    str(run),
                    "--source",
                    str(src),
                    "--shape",
                    "256",
                    "--pairs",
                    "3",
                    "--sample-ms",
                    "0.1",
                    "--knowledge-dir",
                    str(root / "kb"),
                ],
                capture_output=True,
                check=True,
            )
            result = read(run / "init.json")
            self.assertEqual(result["outputs"], result["case_evidence"]["reference_sha256"])
            timing = result["timing"]
            self.assertEqual(timing["mode"], "reset_per_launch")
            self.assertEqual(timing["launches_per_repetition"], 1)
            self.assertEqual(len(set(timing["repetitions_per_sample"].values())), 1)

    def test_missing_store_with_default_case_reset(self):
        from test_device import SOURCE

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src, run = root / "add.py", root / "run"
            src.write_text(
                SOURCE.replace(
                    "torch.empty(n, device=device)", "torch.full((n,), -999., device=device)"
                ).replace(', reset=lambda:out.fill_(float("nan"))', "")
            )
            cli = [sys.executable, "-m", "ttir_harness"]
            subprocess.run(
                [
                    *cli,
                    "init",
                    "--run",
                    str(run),
                    "--source",
                    str(src),
                    "--shape",
                    "4097",
                    "--pairs",
                    "3",
                    "--sample-ms",
                    "1",
                    "--knowledge-dir",
                    str(root / "kb"),
                ],
                capture_output=True,
                check=True,
            )
            baseline = (run / "baseline.ttir").read_text()
            self.assertIn("tt.store ", baseline)
            candidate = root / "missing.ttir"
            candidate.write_text(
                "".join(line for line in baseline.splitlines(True) if "tt.store " not in line)
            )
            result = subprocess.run(
                [*cli, "verify", "--run", str(run), "--ttir", str(candidate)],
                capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            error = read(next(run.glob("verifies/*/result.error.json")))
            self.assertEqual(error["arm"], "candidate")
            self.assertIn("4097 / 4097", error["reason"])
