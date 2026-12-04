import tempfile
import unittest
from pathlib import Path

from ttir_harness.common import digest, read, save, write
from ttir_harness.matrix import summarize


class MatrixTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "matrix.json"

    def case(self, n):
        return dict(kernel="plus", shape=[n], device="cuda", run=f"runs/{n}")

    def finished(self, n, *, selected=True, knowledge_mode="adaptive"):
        case = self.case(n)
        run = self.root / case["run"]
        run.mkdir(parents=True)
        write(run / "baseline.ttir", "baseline-ir")
        baseline = digest(run / "baseline.ttir")
        task = {k: case[k] for k in ("kernel", "shape", "device")}
        save(
            run / "task.json",
            dict(
                **task,
                baseline_hash=baseline,
                knowledge_mode=knowledge_mode,
                policy=dict(min_gain=0.02, pairs=3, sample_ms=5),
            ),
        )
        init = dict(
            seed=41,
            environment=dict(
                device_name="H100",
                target="sm90",
                triton="3.7",
                compiler_distribution="3.7",
                libtriton="compiler-hash",
                torch="2.12",
            ),
            baseline=dict(binary="base-bin"),
            signature=dict(contract=dict(repeat_safe=True, outputs=["sum"])),
        )
        save(run / "init.json", init)
        if selected:
            d = run / "rounds/1"
            d.mkdir(parents=True)
            current = "rounds/1/candidate.ttir"
            write(run / current, "edit-ir")
            child = digest(run / current)
            attempts = [
                dict(
                    index=1,
                    path="rounds/1",
                    parent_hash=baseline,
                    child_hash=child,
                    status="accepted",
                    submission="manual",
                )
            ]
        else:
            current, child, attempts = "baseline.ttir", baseline, []
        write(run / "optimized.ttir", (run / current).read_bytes())
        record = "final.json"
        save(
            run / record,
            dict(
                seed=175,
                programs={
                    arm: dict(
                        binary=(
                            "child-bin"
                            if arm == "candidate" and selected
                            else "base-bin"
                        )
                    )
                    for arm in ("candidate", "parent", "baseline")
                },
                ttir_inputs=dict(baseline=baseline, parent=baseline, candidate=child),
                outputs={
                    arm: {"sum": "output-hash"}
                    for arm in ("candidate", "parent", "baseline")
                },
                timing=dict(
                    rows=[
                        dict(
                            us=dict(
                                baseline=10.0,
                                parent=10.0,
                                control=10.0,
                                candidate=5.0 if selected else 8.0,
                            )
                        )
                        for _ in range(3)
                    ]
                ),
            ),
        )
        decision = dict(
            comparison="parent_and_baseline" if selected else "baseline_control",
            passed=True if selected else None,
        )
        if selected:
            for seed, label in enumerate(("screen", "confirm"), 112):
                save(
                    run / "rounds/1" / (label + ".json"),
                    dict(read(run / record), seed=seed),
                )
        save(
            run / "state.json",
            dict(
                current=current,
                current_hash=child,
                attempts=attempts,
                final=dict(
                    record=record,
                    selected_round=int(selected),
                    seed=175,
                    fallbacks=[],
                    decision=decision,
                    implementation_status="consistent",
                    implementation_sha256={"worker.py": "worker-v1"},
                    artifacts={record: digest(run / record)},
                ),
            ),
        )
        return case

    def summary(self, *cases, **policy):
        save(self.manifest, {"cases": cases, **policy})
        return summarize(self.manifest)

    def test_complete_matrix_counts_baseline_at_unity(self):
        selected, baseline = self.finished(1), self.finished(2, selected=False)
        result = self.summary(selected, baseline)
        self.assertTrue(result["complete"])
        self.assertEqual(result["counts"], {"selected": 1, "baseline": 1})
        self.assertEqual(result["cases"][1]["observed_ratio"], 1.25)
        self.assertEqual(result["cases"][1]["speedup"], 1)
        self.assertAlmostEqual(result["geometric_mean_speedup"], 2**0.5)

    def test_missing_unfinished_failed_and_invalid_cases_preserve_denominator(self):
        valid, unfinished = self.finished(1), self.finished(2)
        path = self.root / unfinished["run"] / "state.json"
        state = read(path)
        state["final"] = None
        save(path, state)
        failed = self.case(3)
        fail_dir = self.root / failed["run"]
        fail_dir.mkdir()
        save(fail_dir / "task.json", failed)
        save(fail_dir / "init.error.json", {"reason": "file compilation failed"})
        invalid = self.finished(4)
        write(self.root / invalid["run"] / "optimized.ttir", "corrupt")
        result = self.summary(valid, unfinished, failed, invalid, self.case(5))
        self.assertFalse(result["complete"])
        self.assertIsNone(result["geometric_mean_speedup"])
        self.assertEqual(result["scored_cases"], 1)
        self.assertEqual(
            [r["status"] for r in result["cases"]],
            ["selected", "unfinished", "init_failed", "invalid", "missing"],
        )
        self.assertEqual(
            (self.root / invalid["run"] / "optimized.ttir").read_text(), "corrupt"
        )

    def test_artifact_tampering_pin_and_legacy_gate(self):
        case = self.finished(1)
        record = self.root / case["run"] / "final.json"
        data = read(record)
        data["timing"]["rows"][0]["us"]["candidate"] = 0
        save(record, data)
        self.assertIn("digest", self.summary(case)["cases"][0]["reason"])
        with self.subTest("task identity"):
            result = self.summary(dict(case, task_sha256="0" * 64))
            self.assertIn("pinned", result["cases"][0]["reason"])
        state_file = record.parent / "state.json"
        state = read(state_file)
        state["final"].pop("artifacts")
        state["final"]["decision"].pop("comparison")
        save(state_file, state)
        result = self.summary(case)
        self.assertEqual(result["counts"], {"invalid": 1})
        self.assertIn("positive finite", result["cases"][0]["reason"])

    def test_incomparable_conditions_and_duplicate_weight(self):
        one, two = self.finished(1), self.finished(2, knowledge_mode="off")
        result = self.summary(one, two)
        self.assertEqual(len(result["cohorts"]), 2)
        self.assertIsNone(result["geometric_mean_speedup"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.summary(one, dict(one, run="another"))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.summary(one, dict(one, shape=[3]))
        with self.assertRaisesRegex(ValueError, "optional replay_seed"):
            self.summary(one, reaply_seed=1091)
        with self.assertRaisesRegex(ValueError, "integer"):
            self.summary(one, replay_seed=True)

    def test_same_shape_distinct_pinned_launch_contracts(self):
        one, two = self.finished(1), self.finished(2)
        task_path = self.root / two["run"] / "task.json"
        task = read(task_path)
        two["shape"] = task["shape"] = one["shape"]
        save(task_path, task)
        init_path = task_path.parent / "init.json"
        init = read(init_path)
        init["signature"]["abi"] = ["*bf16"]
        save(init_path, init)
        for case in (one, two):
            case["contract_sha256"] = self.summary(case)["cases"][0]["contract_sha256"]
        self.assertTrue(self.summary(one, two)["complete"])
        self.assertEqual(
            self.summary(dict(two, contract_sha256="0" * 64))["counts"], {"invalid": 1}
        )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.summary(one, dict(two, contract_sha256=one["contract_sha256"]))

    def test_binary_search_and_release_identity(self):
        one, two = self.finished(1), self.finished(2)
        two_dir = self.root / two["run"]
        trace = two_dir / "planner/turn-0"
        trace.mkdir(parents=True)
        save(trace / "invocation.json", dict(argv_sha256="proposer", max_rounds=4))
        self.assertEqual(len(self.summary(one, two)["cohorts"]), 2)
        (trace / "invocation.json").unlink()
        confirm = two_dir / "rounds/1/confirm.json"
        block = read(confirm)
        block["programs"]["candidate"]["binary"] = "different"
        save(confirm, block)
        self.assertEqual(self.summary(two)["counts"], {"invalid": 1})
        for case in (one, two):
            state_file = self.root / case["run"] / "state.json"
            state = read(state_file)
            state["final"].pop("implementation_status")
            save(state_file, state)
        save(confirm, read(two_dir / "final.json"))
        result = self.summary(one, two)
        self.assertEqual(result["scored_cases"], 2)
        self.assertIsNone(result["geometric_mean_speedup"])

    def test_post_selection_replay_keeps_losses_and_requires_one_bound_receipt(self):
        case = self.finished(1)
        run = self.root / case["run"]
        replay = run / "replays/seed-700-a"
        result_file = replay / "result.json"
        seed = 700

        def score():
            return self.summary(case, replay_seed=seed)

        self.assertEqual(score()["counts"], {"replay_missing": 1})
        replay.mkdir(parents=True)
        final = read(run / "final.json")
        request = dict(
            seed=seed,
            selected_sha256=final["ttir_inputs"]["candidate"],
            final_record_sha256=digest(run / "final.json"),
        )
        save(replay / "request.json", request)
        self.assertEqual(score()["counts"], {"replay_unfinished": 1})
        save(replay / "result.error.json", {"reason": "oracle mismatch"})
        self.assertEqual(score()["counts"], {"replay_failed": 1})
        (replay / "result.error.json").unlink()
        final.update(seed=seed, implementation_sha256={"worker.py": "worker-v1"})
        final["timing"]["seed"] = seed
        for row in final["timing"]["rows"]:
            row["us"]["candidate"] = 20
        summary = dict(
            sha256=request["selected_sha256"], implementation_status="consistent"
        )

        def publish():
            save(result_file, final)
            save(
                replay / "summary.json",
                dict(summary, result_sha256=digest(result_file)),
            )

        publish()
        result = score()
        self.assertTrue(result["complete"])
        self.assertEqual(result["metric_source"], "post_selection_replay")
        self.assertAlmostEqual(result["geometric_mean_speedup"], 0.5)
        self.assertFalse(result["cases"][0]["passed_gain_policy"])
        self.assertEqual(result["cases"][0]["record"], "replays/seed-700-a/result.json")
        with self.subTest("used search seed"):
            self.assertIn(
                "already used",
                self.summary(case, replay_seed=113)["cases"][0]["reason"],
            )
        retry = replay.with_name("seed-700-b")
        retry.mkdir()
        self.assertIn("multiple replay", score()["cases"][0]["reason"])
        retry.rmdir()
        save(replay / "request.json", dict(request, final_record_sha256=None))
        self.assertIn("bind", score()["cases"][0]["reason"])
        save(replay / "request.json", request)
        final["timing"]["rows"][0]["us"]["control"] = 20
        save(result_file, final)
        self.assertIn("digest", score()["cases"][0]["reason"])
        final["timing"]["rows"][1]["us"]["control"] = 20
        publish()
        self.assertIn("noise", score()["cases"][0]["reason"])


if __name__ == "__main__":
    unittest.main()
