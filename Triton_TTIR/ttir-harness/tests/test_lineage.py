from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ttir_harness.common import digest, implementation_sha256, read, save, write
from ttir_harness.control import finalize, replay
from ttir_harness.session import assess, frozen, initialize, submit


def timed(parent, candidate, parent_us, candidate_us, baseline_us=10):
    us = dict(parent=parent_us, candidate=candidate_us, baseline=baseline_us, control=baseline_us)
    return dict(
        programs={"parent": {"binary": parent}, "candidate": {"binary": candidate}},
        timing={"rows": [{"us": us.copy()} for _ in range(9)], "median_us": us},
    )


class LineageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        self.base = self.run / "baseline.ttir"
        write(self.base, "baseline")
        save(self.run / "init.json", {"baseline": {"binary": "baseline"}})
        save(
            self.run / "task.json",
            dict(
                baseline_hash=digest(self.base),
                policy={"pairs": 9, "min_gain": 0.02},
            ),
        )
        save(
            self.run / "state.json",
            dict(
                current=self.base.name,
                current_hash=digest(self.base),
                phase="independent",
                attempts=[],
                events=[],
                misses=0,
                final=None,
            ),
        )
        for target in (
            "ttir_harness.control.render",
            "ttir_harness.control.knowledge_review",
            "ttir_harness.report.knowledge_review",
        ):
            mock = patch(target)
            mock.start()
            self.addCleanup(mock.stop)

    def propose(self, name, blocks):
        file, method = self.run / "edit.ttir", self.run / "proposal.json"
        write(file, name)
        save(
            method,
            dict(
                name=name,
                parent_sha256=read(self.run / "state.json")["current_hash"],
                hypothesis="h",
                mechanism="m",
                source_explanation="e",
                source_support="no",
            ),
        )
        calls = iter(blocks)

        def measure(run, mode, out, seed, **paths):
            data = next(calls)
            if isinstance(data, str):
                save(out.with_suffix(".error.json"), {"arm": data})
                raise RuntimeError("worker failure")
            save(out, data)
            return data

        with patch("ttir_harness.session.worker", side_effect=measure):
            return submit(self.run, file, method)

    def test_final_rolls_back_only_last_edit_and_keeps_shared_holdout(self):
        self.propose("first", [timed("baseline", "first", 10, 5)] * 2)
        self.propose("second", [timed("first", "second", 5, 3)] * 2)
        final_seeds = []

        def measure(run, mode, out, seed, parent, candidate):
            final_seeds.append(seed)
            p, c = parent.read_text(), candidate.read_text()
            # Still beats the original (10 us), but regresses from first (5 us) to 6 us.
            times = {"baseline": 10, "first": 5, "second": 6}
            data = timed(p, c, times[p], times[c])
            save(out, data)
            return data

        with patch("ttir_harness.control.worker", side_effect=measure):
            result = finalize(self.run, "done")
        self.assertEqual(result["selected_round"], 1)
        self.assertEqual(set(final_seeds), {result["seed"]})
        self.assertEqual((self.run / "optimized.ttir").read_text(), "first")
        failed = result["fallbacks"][0]["decision"]
        self.assertGreater(failed["cumulative"], 1.5)
        self.assertLess(failed["marginal"], 1)
        self.assertTrue(result["decision"]["passed"])
        # Raw evidence is still used by the report on a subsequent finish.
        write(self.run / result["fallbacks"][0]["record"], "{}")
        with self.assertRaisesRegex(ValueError, "digest"):
            finalize(self.run, "rerender")

    def test_final_requires_cumulative_floor_and_win_fraction(self):
        block = timed("p", "c", 12, 9.9)
        self.assertTrue(assess(block, 0.02)["passed"])
        self.assertFalse(assess(block, 0.02, comparison="parent_and_baseline")["passed"])
        block = timed("p", "c", 15, 8)
        for row in block["timing"]["rows"][:3]:
            row["us"].update(candidate=11)
        self.assertFalse(assess(block, 0.02, comparison="parent_and_baseline")["passed"])

    def test_missing_and_nonfinite_pairs_cannot_pass(self):
        block = timed("baseline", "same", 10, 5)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            assess(block, 0.02, 10)
        block["timing"]["rows"][0]["us"]["baseline"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            assess(block, 0.02)

    def test_heldout_parent_failure_and_baseline_failure_are_distinct(self):
        self.propose("first", [timed("baseline", "first", 10, 5)] * 2)
        self.propose("second", [timed("first", "second", 5, 3)] * 2)

        def measure(run, mode, out, seed, parent, candidate):
            if "first" in (parent.read_text(), candidate.read_text()):
                arm = "parent" if parent.read_text() == "first" else "candidate"
                save(out.with_suffix(".error.json"), dict(arm=arm, reason="wrong held-out output"))
                raise RuntimeError("oracle mismatch")
            data = timed("baseline", "baseline", 10, 10)
            save(out, data)
            return data

        def failed_baseline(run, mode, out, seed, **paths):
            save(out.with_suffix(".error.json"), dict(arm="baseline", reason="oracle failed"))
            raise RuntimeError("baseline invalid")

        with patch("ttir_harness.control.worker", side_effect=failed_baseline):
            with self.assertRaisesRegex(RuntimeError, "baseline invalid"):
                finalize(self.run, "done")
        self.assertIsNone(read(self.run / "state.json")["final"])
        with patch("ttir_harness.control.worker", side_effect=measure):
            result = finalize(self.run, "retry")
        self.assertEqual(result["selected_round"], 0)
        self.assertEqual([e["round"] for e in result["fallbacks"]], [2, 1])

    def test_candidate_binaries_must_reproduce_across_processes(self):
        a = self.propose(
            "child", [timed("baseline", "bin1", 10, 8), timed("baseline", "bin2", 10, 8)]
        )
        self.assertEqual(a["status"], "unstable_binary")
        self.assertEqual((self.run / "optimized.ttir").read_text(), "baseline")

    def test_final_flags_an_implementation_change_in_an_earlier_worker(self):
        stamp = implementation_sha256()
        for name in ("task.json", "init.json"):
            data = read(self.run / name)
            save(self.run / name, {**data, "implementation_sha256": stamp})
        screen = timed("baseline", "child", 10, 8)
        screen["implementation_sha256"] = stamp
        confirm = {**screen, "implementation_sha256": {**stamp, "worker.py": "another-worker"}}
        attempt = self.propose("child", [screen, confirm])
        self.assertEqual(attempt["implementation_status"], "changed")

        def measure(run, mode, out, seed, **paths):
            save(out, screen)
            return screen

        with patch("ttir_harness.control.worker", side_effect=measure):
            result = finalize(self.run, "done")
        self.assertEqual(result["implementation_sha256"], stamp)
        self.assertEqual(result["implementation_status"], "changed")

    def test_infrastructure_failure_leaves_same_proposal_retryable(self):
        with self.assertRaisesRegex(RuntimeError, "worker failure"):
            self.propose("child", ["baseline"])
        self.assertEqual(read(self.run / "state.json")["attempts"], [])
        a = self.propose("child", ["candidate"])
        self.assertEqual(a["index"], 1)
        self.assertEqual(a["status"], "failed")
        write(self.run / a["path"] / "method.json", "{}")
        with self.assertRaisesRegex(ValueError, "digest"):
            frozen(self.run)

    def test_replay_self_comparison_is_labeled_and_drift_is_detected(self):
        def measure(run, mode, out, seed, **paths):
            self.assertIsNone(read(out.with_name("request.json"))["final_record_sha256"])
            data = timed("baseline", "baseline", 10, 8)
            save(out, data)
            return data

        with patch("ttir_harness.control.worker", side_effect=measure):
            result = replay(self.run, 200)
        self.assertEqual(result["speedup"], 1)
        self.assertEqual(result["observed_ratio"], 1.25)
        self.assertIsNone(result["decision"]["passed"])
        self.assertEqual(result["result_sha256"], digest(Path(result["path"])))
        self.assertEqual(read(Path(result["path"]).with_name("summary.json")), result)

        self.propose("first", [timed("baseline", "first", 10, 8)] * 2)
        with patch("ttir_harness.control.worker", side_effect=measure):
            with self.assertRaisesRegex(ValueError, "binaries"):
                replay(self.run, 201)

    def test_postselection_replay_request_is_retained_when_worker_fails(self):
        def finish(run, mode, out, seed, **paths):
            data = timed("baseline", "baseline", 10, 10)
            save(out, data)
            return data

        with patch("ttir_harness.control.worker", side_effect=finish):
            final = finalize(self.run, "done")
        expected = dict(seed=203, selected_sha256=digest(self.base),
                        final_record_sha256=digest(self.run / final["record"]))

        def fail(run, mode, out, seed, **paths):
            self.assertEqual(read(out.with_name("request.json")), expected)
            raise RuntimeError("incomplete replication")

        with patch("ttir_harness.control.worker", side_effect=fail):
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "incomplete replication"):
                    replay(self.run, 203)
        receipts = list((self.run / "replays").glob("seed-203-*/request.json"))
        self.assertEqual([read(path) for path in receipts], [expected, expected])

    def test_read_only_integrity_check_does_not_repair_evidence(self):
        optimized = self.run / "optimized.ttir"
        write(optimized, "damaged")
        with self.assertRaisesRegex(ValueError, "published"):
            frozen(self.run, repair=False)
        self.assertEqual(optimized.read_text(), "damaged")
        frozen(self.run)
        self.assertEqual(optimized.read_text(), self.base.read_text())

    def test_init_failure_is_preserved_and_rotated_on_retry(self):
        src = self.run / "kernel.py"
        write(src, "pass")
        run = self.run / "session"
        policy = dict(pairs=9, min_gain=0.02, sample_ms=1)
        with patch(
            "ttir_harness.session.worker", side_effect=RuntimeError("toolchain unavailable")
        ):
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "toolchain"):
                    initialize(run, src, "op", src, [2], "cuda", policy)
        self.assertIn("toolchain unavailable", read(run / "init.error.json")["reason"])
        self.assertEqual(len(list(run.glob("init-retry-*/init.error.json"))), 1)
        self.assertFalse((run / "state.json").exists())


if __name__ == "__main__":
    unittest.main()
