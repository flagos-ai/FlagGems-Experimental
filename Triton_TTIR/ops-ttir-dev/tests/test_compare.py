"""Regression cases for full-denominator comparisons against the paper tables."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare import compare  # noqa: E402


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)
        self.refs = [
            dict(
                platform="ascend",
                operator="example",
                case_index=str(i),
                shape=shape,
                baseline_us="4",
                optimized_us="2",
                speedup="2",
                in_summary=str(int(i == 0)),
                timer_valid=str(i),
                baseline_kind="previous" if i else "original",
            )
            for i, shape in enumerate(("[3,true]", "[4,false]"))
        ]
        self.stats = [
            dict(
                platform="ascend",
                operator="example",
                included_cases="1",
                total_cases="2",
                arithmetic_speedup="2",
                speedup="2",
            )
        ]
        self.live = [
            dict(r, correctness="pass", aa_valid="1", run_id="test") for r in self.refs
        ]

    def check(self):
        return compare("ascend", self.refs, self.stats, self.live, 0.05, self.out)

    def output(self, filename):
        with (self.out / filename).open(newline="") as stream:
            return list(csv.DictReader(stream))

    def test_point_and_denominator(self):
        self.live[1]["speedup"] = "2.1"  # Inclusive 5% threshold, outside the averages.
        result = self.check()
        self.assertTrue(result["passed"])
        (summary,) = self.output("summary.csv")
        self.assertEqual(float(summary["measured_arithmetic_speedup"]), 2)
        self.assertEqual(self.output("comparison.csv")[0]["report_timer_valid"], "0")

    def test_bad_control_keeps_full_mean_and_fails(self):
        self.live[0]["aa_valid"] = "0"
        result = self.check()
        self.assertFalse(result["passed"])
        self.assertEqual(result["passed_cases"], 1)
        (summary,) = self.output("summary.csv")
        self.assertEqual(float(summary["measured_geometric_speedup"]), 2)
        self.assertEqual(summary["passed"], "0")

    def test_missing_run_id_cannot_contribute_to_mean(self):
        self.live[0].pop("run_id")
        self.live[1]["run_id"] = " "
        self.assertFalse(self.check()["passed"])
        rows = self.output("comparison.csv")
        self.assertTrue(all("missing run ID" in r["reason"] for r in rows))
        self.assertEqual(
            self.output("summary.csv")[0]["measured_geometric_speedup"], ""
        )

    def test_ratio_outside_control_band_cannot_be_overridden_by_flag(self):
        self.live[0].update(aa_ratio="1.05", aa_valid="1")
        self.assertFalse(self.check()["passed"])
        row = self.output("comparison.csv")[0]
        self.assertEqual(row["timing_valid"], "0")
        self.assertIn("control band", row["reason"])

    def test_duplicate_missing_and_unexpected(self):
        self.live = [self.live[0], self.live[0], dict(self.live[0], case_index="9")]
        result = self.check()
        for key in ("missing_cases", "duplicate_cases", "unexpected_cases"):
            self.assertEqual(result[key], 1)
        self.assertEqual(len(self.output("comparison.csv")), 3)
        self.assertEqual(
            self.output("summary.csv")[0]["measured_geometric_speedup"], ""
        )

    def test_nan_wrong_typed_shape_wrong_output_and_mixed_runs(self):
        self.live[0].update(shape="[3,1]", speedup="nan", correctness="fail")
        self.live[1].update(run_id="other", baseline_us="5")
        self.assertEqual(self.check()["passed_cases"], 0)
        first, second = self.output("comparison.csv")
        for reason in (
            "shape mismatch",
            "different run IDs",
            "invalid speedup",
            "numerical",
        ):
            self.assertIn(reason, first["reason"])
        self.assertIn("baseline_us outside tolerance", second["reason"])

    def test_cannot_pass_by_matching_only_averages_or_only_points(self):
        self.live[0].update(baseline_us="7", optimized_us="3.5")
        self.assertFalse(self.check()["passed"])
        self.live[0].update(baseline_us="4", optimized_us="2")
        self.stats[0].update(arithmetic_speedup="1.5")
        self.assertEqual(self.check()["passed_cases"], 2)
        self.assertEqual(self.output("summary.csv")[0]["passed"], "0")


if __name__ == "__main__":
    unittest.main()
