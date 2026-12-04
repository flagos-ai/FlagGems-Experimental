"""Regression tests for publishing failed runs and rejecting inconsistent tables."""

import json
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from compare import compare  # noqa: E402
from export_verification import OPS, export, rows, timing_evidence  # noqa: E402


class ExportTest(unittest.TestCase):
    def test_checkpoint_with_unmeasured_shapes(self):
        doc = dict(
            rounds=1,
            records=[
                dict(
                    shape=[1, 257],
                    timing=dict(samples=[dict(us=dict(baseline=2, final=1))]),
                ),
                dict(shape=[2, 257]),
            ],
        )
        for op in ("norm_quant", "partial_topk"):
            with self.subTest(op=op):
                blob, measured = timing_evidence(op, doc, partial=True)
                self.assertEqual(measured, {(1, 257): (2, 1, 2)})
                self.assertEqual(json.loads(blob)["records"][1]["status"], "unmeasured")
                with self.assertRaisesRegex(ValueError, "missing raw timing pairs"):
                    timing_evidence(op, doc)
                with self.assertRaisesRegex(ValueError, "duplicate timing shape"):
                    timing_evidence(
                        op, dict(doc, records=doc["records"] * 2), partial=True
                    )

    def test_full_failure_export_checks_exact_counts_flags_and_references(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "run"
            ref = run / "reference"
            ref.mkdir(parents=True)
            for name in ("cases.csv", "summary.csv"):
                shutil.copyfile(ROOT / "reference" / name, ref / name)
            stats = compare(
                "h100",
                rows((ref / "cases.csv").read_bytes()),
                rows((ref / "summary.csv").read_bytes()),
                [],
                0.05,
                run,
            )
            state = dict(
                platform="h100",
                mode="device",
                run_id="a" * 32,
                tolerance=0.05,
                finished="2026-12-01T00:00:00+00:00",
                status="did_not_match",
                comparison=stats,
                worker_errors=dict.fromkeys(OPS, 1),
            )
            state_path = run / "run.json"
            state_path.write_text(json.dumps(state))
            export(run, root / "public")
            with zipfile.ZipFile(root / "public/evidence.zip") as published:
                self.assertEqual(published.namelist(), [])
            state_path.write_text(json.dumps(dict(state, status="matched")))
            with self.assertRaisesRegex(ValueError, "status differs"):
                export(run, root / "bad")
            state_path.write_text(
                json.dumps(dict(state, comparison=dict(stats, speedups_in_tolerance=3)))
            )
            with self.assertRaisesRegex(ValueError, "comparison counts"):
                export(run, root / "bad")
            state_path.write_text(json.dumps(state))
            summary = run / "summary.csv"
            summary.write_bytes(
                summary.read_bytes().replace(b"1.439264", b"1.539264", 1)
            )
            with self.assertRaisesRegex(ValueError, "summary.csv differs"):
                export(run, root / "bad")
            # Fail before publishing any partial directory on verification errors.
            self.assertFalse((root / "bad").exists())


if __name__ == "__main__":
    unittest.main()
