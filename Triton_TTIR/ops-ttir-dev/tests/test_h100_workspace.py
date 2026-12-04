"""Verify the H100 workers consume the bundle produced by baseline replay."""

import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from h100_workspace import prepare  # noqa: E402


class HardwareInputsTest(unittest.TestCase):
    def test_corrupt_regenerated_file_stops_workspace_preparation(self):
        with (ROOT / "reference/h100_ir.csv").open(newline="") as stream:
            selection = {
                row["sha256"]: ROOT / row["ttir"]
                for row in csv.DictReader(stream)
                if row["operator"] == "layer_norm"
            }
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            bundle = work / "bundle"
            directory = bundle / "ttir"
            directory.mkdir(parents=True)
            for digest, source in selection.items():
                (directory / (digest + ".ttir")).write_bytes(source.read_bytes())
            (directory / (digest + ".ttir")).write_text("corrupted IR\n")
            with patch.dict(os.environ, TTIR_REPLAY_IR_BUNDLE=str(bundle)):
                with self.assertRaisesRegex(ValueError, "Regenerated TTIR differs"):
                    prepare(work / "view", ["layer_norm"])
