"""Integrity and historical acceptance rules for the H100 basic-operator controls."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import h100  # noqa: E402


class TimingControlsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT / "reference/cases.csv").open(newline="") as f:
            cls.reference = [r for r in csv.DictReader(f) if r["platform"] == "h100"]

    def test_missing_duplicate_and_invalid_per_shape_probe(self):
        key = (2, 3)
        ref = {
            "shape": key,
            "passed": True,
            "pairs": [{"round": 0, "baseline_us": 2.0, "candidate_us": 2.0}],
        }
        data = {"controls": [ref], "rounds": 1}
        self.assertEqual(
            h100.timing_controls("mean", data, None, [key])[key], (1, True)
        )
        with self.assertRaisesRegex(ValueError, "missing"):
            h100.timing_controls("mean", data, None, [key, (3, 4)])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            h100.timing_controls("mean", dict(data, controls=[ref, ref]), None, [key])
        ref["pairs"][0]["candidate_us"] = 1
        self.assertEqual(
            h100.timing_controls("mean", data, None, [key])[key], (2, False)
        )
        ref["pairs"][0]["baseline_us"] = float("nan")
        with self.assertRaisesRegex(ValueError, "Invalid raw"):
            h100.timing_controls("mean", data, None, [key])

    def test_basic_archive_decodes_to_published_validity(self):
        # Test just the measurement and control schemas against historical records.
        # The live device runner verifies kernel identities separately.
        for op in h100.BASIC:
            with self.subTest(op=op), tempfile.TemporaryDirectory() as temp:
                rows = [r for r in self.reference if r["operator"] == op]
                raw = Path(temp)
                primary = next(
                    ROOT / r["timing_record"]
                    for r in rows
                    if "repair_main" not in r["timing_record"]
                )
                (raw / "main.json").symlink_to(primary)
                if op == "var_mean":
                    (raw / "controls.json").symlink_to(
                        primary.with_name("controls.json")
                    )
                if op == "mm":
                    (raw / "repair_main.json").symlink_to(
                        primary.with_name("repair_main.json")
                    )
                with patch.object(h100, "confirm", return_value={}):
                    decoded = list(h100.rows(op, raw, "test-schema", {}))
                self.assertEqual(
                    [int(r["timer_valid"]) for r in rows],
                    [r["aa_valid"] for r in decoded],
                )
                self.assertTrue(all(r["aa_ratio"] > 0 for r in decoded))
                for ref, measured in zip(rows, decoded):
                    self.assertEqual(ref["speedup"], f'{measured["speedup"]:.6f}')
