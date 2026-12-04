"""Exercise partial-result publication on CPU with a simulated NPU worker failure."""

import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import ascend as runner

sys.path.insert(0, str(runner.EXPERIMENTS))
import final_replay  # noqa: E402


class CheckpointTest(unittest.TestCase):
    def test_second_case_failure_keeps_first_case(self):
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch)
            root = runner.EXPERIMENTS.parents[1]
            with (root / "reference/cases.csv").open() as stream:
                fixture = next(
                    r
                    for r in csv.DictReader(stream)
                    if r["platform"] == "ascend" and r["operator"] == "layer_norm"
                )
            # The synthetic device result differs from the paper. Its raw ratios must survive the failure.
            record = json.loads((root / fixture["timing_record"]).read_text())
            for sample in record["raw"]:
                sample["us"]["candidate"] *= 2

            modules = {
                "torch": SimpleNamespace(
                    set_num_threads=lambda n: None, __version__="mock"
                ),
                "torch_npu": SimpleNamespace(__version__="mock"),
                "triton": SimpleNamespace(__version__="mock"),
                "native": SimpleNamespace(
                    init=lambda: None,
                    driver=SimpleNamespace(
                        active=SimpleNamespace(
                            get_current_target=lambda: SimpleNamespace(arch="mock")
                        )
                    ),
                ),
            }

            def simulate_worker(command, **kwargs):
                if command[command.index("--mode") + 1] == "ir":
                    return subprocess.CompletedProcess(command, 0)
                with patch.object(sys, "argv", command[1:]), patch.dict(
                    sys.modules, modules
                ), patch.object(
                    final_replay,
                    "measure",
                    side_effect=[record, RuntimeError("synthetic case failure")],
                ):
                    with self.assertRaisesRegex(RuntimeError, "synthetic case failure"):
                        final_replay.main()
                return subprocess.CompletedProcess(command, 1)

            with patch.dict(
                os.environ,
                {"ASCEND_RT_VISIBLE_DEVICES": "0", "TTIR_REPRO_RUN_ID": "mock-run"},
            ), patch.object(
                sys,
                "argv",
                ["ascend", "--operator", "layer_norm", "--output-dir", str(out)],
            ), patch.object(
                runner.importlib.util, "find_spec", return_value=object()
            ), patch.object(
                runner.subprocess, "run", side_effect=simulate_worker
            ):
                with self.assertRaises(subprocess.CalledProcessError):
                    runner.main()
            worker = out / "raw/main/layer_norm"
            with (out / "measurements.csv").open() as stream:
                (row,) = csv.DictReader(stream)
            self.assertEqual((row["case_index"], row["run_id"]), ("0", "mock-run"))
            self.assertAlmostEqual(
                float(row["speedup"]), float(fixture["speedup"]) / 2, places=6
            )
            self.assertEqual(
                (out / "measurements.csv").read_bytes(),
                (worker / "measurements.csv").read_bytes(),
            )
            self.assertTrue((worker / "00.json").is_file())
            self.assertFalse((worker / "01.json").exists())

    def test_archive_validation_requires_assertions(self):
        root = runner.EXPERIMENTS.parents[1]
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch) / "run"
            result = subprocess.run(
                [
                    sys.executable,
                    "-O",
                    str(root / "reproduce.py"),
                    "--archive-only",
                    "--output-dir",
                    str(out),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Python assertions", result.stderr)
            self.assertFalse(out.exists())
