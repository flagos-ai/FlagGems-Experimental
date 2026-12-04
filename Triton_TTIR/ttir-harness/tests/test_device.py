"""Optional live integration test with a second, independent Triton input and a tail tile."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ttir_harness.common import read, save

SOURCE = """import torch, triton
import triton.language as tl
from ttir_harness import Case

@triton.jit
def plus(X, Y, Z, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + i, i < N, 0)
    y = tl.load(Y + i, i < N, 0)
    tl.store(Z + i, x + y, i < N)

def build(shape, device, seed):
    n, = shape
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(n, generator=rng)
    y = torch.randn(n, generator=rng)
    out = torch.empty(n, device=device)
    return Case((x.to(device), y.to(device), out, n, 256), (triton.cdiv(n,256),),
                {"Z":out}, {"Z":x+y}, {"Z":(1e-6,1e-6)}, reset=lambda:out.fill_(float("nan")))
"""


@unittest.skipUnless(
    os.getenv("TTIR_RUN_DEVICE_TEST") == "1", "set TTIR_RUN_DEVICE_TEST=1 on an idle accelerator"
)
class DeviceTests(unittest.TestCase):
    def test_source_and_shape_contract_generation(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            source, adapter = SOURCE.split("def build", 1)
            src = d / "bare.py"
            src.write_text(source)
            answer = dict(
                status="ready",
                assumptions="连续 FP32，独立输入和输出",
                case_source="import torch,triton\nfrom ttir_harness import Case\n\ndef build" + adapter,
            )
            exe = d / "codex"
            exe.write_text(
                "#!/usr/bin/env python3\nimport sys,json\nfrom pathlib import Path\n"
                "request=sys.stdin.read()\n"
                "case='Construct a standalone Python call adapter' in request\n"
                "reply="
                + repr(answer)
                + " if case else {'action':'finish','reason':'test exhaustion'}\n"
                "Path(sys.argv[sys.argv.index('--output-last-message')+1]).write_text(json.dumps(reply))\n"
            )
            exe.chmod(0o755)
            r = d / "run"
            with patch.dict(os.environ, PATH=str(d) + os.pathsep + os.environ["PATH"]):
                output = subprocess.check_output(
                    [
                        sys.executable,
                        "-m",
                        "ttir_harness",
                        "optimize",
                        "--run",
                        str(r),
                        "--source",
                        str(src),
                        "--shape",
                        "4097",
                        "--pairs",
                        "3",
                        "--sample-ms",
                        "2",
                        "--knowledge-dir",
                        str(d / "kb"),
                    ],
                    text=True,
                )
            self.assertEqual(json.loads(output)["selected_round"], 0)
            self.assertEqual(read(r / "task.json")["case_file"], str(r / "case_snapshot.py"))
            self.assertIn(answer["assumptions"], (r / "report.md").read_text())
            self.assertEqual(read(r / "state.json")["events"][0]["event"], "stalled")

    def test_tail_and_wrong_arithmetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            r = d / "run"
            src = d / "input.py"
            src.write_text(SOURCE)

            def call(action, *args):
                out = subprocess.check_output(
                    [sys.executable, "-m", "ttir_harness", action, "--run", str(r), *map(str, args)],
                    text=True,
                )
                return json.loads(out)

            ctx = call(
                "init",
                "--source",
                src,
                "--shape",
                "4097",
                "--pairs",
                "3",
                "--sample-ms",
                "2",
                "--knowledge-dir",
                d / "kb",
            )
            self.assertTrue((r / "source_baseline.json").is_file())
            ir = (r / "baseline.ttir").read_text()
            self.assertIn("arith.addf", ir)
            (d / "bad.ttir").write_text(ir.replace("arith.addf", "arith.subf"))
            (d / "port.py").write_text(SOURCE.replace("x + y, i < N", "x - y, i < N"))
            save(
                d / "method.json",
                dict(
                    name="oracle negative control",
                    hypothesis="intentional wrong sign",
                    mechanism="subtract",
                    source_support="yes",
                    source_explanation="subtract in source",
                    source_file="port.py",
                    parent_sha256=ctx["parent_sha256"],
                ),
            )
            result = call("try", "--ttir", d / "bad.ttir", "--method", d / "method.json")
            self.assertEqual(result["status"], "failed")
            self.assertEqual(read(next((r / "rounds").glob("*/screen.error.json")))["arm"], "candidate")
            self.assertEqual(call("finish", "--reason", "negative control")["selected_round"], 0)
            self.assertEqual((r / "baseline.ttir").read_bytes(), (r / "optimized.ttir").read_bytes())
            self.assertTrue((r / "report.md").is_file())
