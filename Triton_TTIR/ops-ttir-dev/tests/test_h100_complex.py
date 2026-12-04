"""The H100 attention worker checkpoints each fully measured shape before its A/A gate."""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from h100_complex import measurements  # noqa: E402


class PartialTimingTest(unittest.TestCase):
    def test_keep_observed_control_failure_and_leave_unmeasured_shapes_missing(self):
        evidence = ROOT / "H100/attention_dkdv/tmp/results/ablation_v2/main/measurement"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            shutil.copy2(evidence / "resources.json", out)
            data = json.loads((evidence / "benchmark.json").read_text())
            data.pop("passed")
            data["points"] = data["points"][:2]
            data["points"][1]["aa"] = 1.08
            checkpoint = out / "benchmark.json"
            checkpoint.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                list(measurements("attention_dkdv", checkpoint))
            rows = list(measurements("attention_dkdv", checkpoint, partial=True))
            self.assertEqual([row["case_index"] for row in rows], [0, 1])
            self.assertEqual([row["aa_valid"] for row in rows], [1, 0])
            data["points"].append(data["points"][0])
            checkpoint.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                list(measurements("attention_dkdv", checkpoint, partial=True))
