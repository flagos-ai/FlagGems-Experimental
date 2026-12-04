"""Regression tests for H100 reconstruction from baselines alone."""

import csv
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference"))
from h100_edits import EDIT_ROOT, edit_path, regenerate  # noqa: E402


class TTIREdits(unittest.TestCase):
    def setUp(self):
        with (ROOT / "reference/h100_ir.csv").open() as stream:
            self.rows = list(csv.DictReader(stream))

    def test_baseline_only_checkout(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for r in self.rows:
                if r["version"] == "baseline":
                    path = root / r["ttir"]
                    if not path.exists():
                        path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(ROOT / r["ttir"], path)
            contents, used = regenerate(self.rows, root)
            self.assertEqual(len(used), 91)
            for r in self.rows:
                self.assertEqual(contents[r["sha256"]], (ROOT / r["ttir"]).read_bytes())
            sequences = [
                r["version"]
                for r in self.rows
                if r["operator"] == "sum" and r["case_index"] == "0"
            ]
            self.assertEqual(sequences, ["baseline", "baseline", "optimized"])

    def test_corrupt_replacement(self):
        rows = [
            r
            for r in self.rows
            if r["operator"] == "vector_add" and r["case_index"] == "0"
        ]
        before, after = (r["sha256"] for r in rows)
        patch = edit_path(EDIT_ROOT, "vector_add", before, after)
        data = patch.read_bytes().splitlines(keepends=True)
        replacement = next(i for i, line in enumerate(data[2:], 2) if line[:1] == b"+")
        data[replacement] = b"+  // incorrect candidate\n"
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            dest = edit_path(directory, "vector_add", before, after)
            dest.parent.mkdir()
            dest.write_bytes(b"".join(data))
            with self.assertRaisesRegex(ValueError, "Reconstructed TTIR differs"):
                regenerate(rows, ROOT, directory)
            with self.assertRaisesRegex(ValueError, "Baseline SHA256 mismatch"):
                (directory / rows[0]["ttir"]).parent.mkdir(parents=True)
                (directory / rows[0]["ttir"]).write_bytes(b"bad baseline\n")
                regenerate(rows, directory, EDIT_ROOT)
