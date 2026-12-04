import tempfile
import unittest
from pathlib import Path

from ttir_harness.common import save
from ttir_harness.report import knowledge_review, render


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.task = dict(
            kernel="plus",
            shape=[16],
            source="original.py",
            baseline_hash="baseline",
            knowledge_dir=str(self.run / "kb"),
            knowledge_mode="off",
            policy=dict(min_gain=0.02, pairs=3, sample_ms=10),
        )
        save(self.run / "task.json", self.task)
        init = dict(
            environment=dict(
                host="machine",
                system="Linux",
                python="3.12",
                torch="2",
                triton="3",
                compiler_distribution="3",
                device_name="H100",
                target="sm90",
                visible="0",
            ),
            signature=dict(
                contract=dict(
                    grid=[1, 1, 1], repeat_safe=True, tolerances=dict(sum=[0, 0])
                )
            ),
            timing=dict(
                median_us=dict(source=10, baseline=10),
                rows=[dict(us=dict(source=10, baseline=10)) for _ in range(3)],
            ),
        )
        save(self.run / "init.json", init)
        self.final = dict(
            selected_round=0,
            record="final.json",
            stop_reason="done",
            decision={"aa_noise": 0.01},
            fallbacks=[],
        )
        self.state = dict(
            current="baseline.ttir",
            current_hash="baseline",
            attempts=[],
            final=self.final,
        )
        save(
            self.run / "final.json",
            dict(
                seed=97,
                timing=dict(
                    median_us=dict(baseline=10, candidate=8),
                    rows=[dict(us=dict(baseline=10, candidate=8)) for _ in range(3)],
                ),
            ),
        )

    def attempt(self, index, parent, *, status="accepted"):
        path = f"rounds/{index}"
        directory = self.run / path
        directory.mkdir(parents=True)
        m = dict(
            name=f"edit-{index}",
            hypothesis="fewer loads",
            mechanism="lower memory pressure",
            source_support="no",
            source_explanation="source port unavailable",
        )
        save(directory / "method.json", m)
        attempt = dict(
            index=index,
            name=m["name"],
            parent=parent,
            path=path,
            blocks=[],
            knowledge=[],
            parent_hash=f"p{index}",
            child_hash=f"c{index}",
            phase="independent",
            reason="worker exited in confirm",
            status=status,
        )
        self.state["attempts"].append(attempt)
        return attempt

    def test_baseline_jitter_fallback_and_failed_confirmation(self):
        a = self.attempt(1, "baseline.ttir", status="failed")
        a["knowledge"] = [
            dict(path="/original/card.md", snapshot="rounds/1/card.md", sha256="abc")
        ]
        a["blocks"].append(
            dict(marginal=1.1, cumulative=1.1, win_fraction=1, aa_noise=0)
        )
        save(
            self.run / a["path"] / "screen.json",
            dict(
                programs=dict(parent={"binary": "old"}, candidate={"binary": "new"}),
                timing=dict(median_us=dict(parent=11, candidate=10)),
            ),
        )
        self.final["fallbacks"] = [
            dict(
                round=2,
                record="final/r2.error.json",
                decision={"arm": "candidate", "exception": "AssertionError"},
            )
        ]
        render(self.run, self.task, self.state)
        report = (self.run / "report.md").read_text()
        self.assertIn("**1.0000×**", report)
        self.assertIn("相同基线的两次计时（A/A） | 10.000 | 8.000 | 1.2500×", report)
        self.assertIn("worker exited in confirm", report)
        self.assertIn("[复测记录](final/r2.error.json)", report)
        self.assertIn("提交渠道 `未记录`", report)
        self.assertIn("[card.md](rounds/1/card.md)", report)
        self.assertIn("rtol=0, atol=0", report)
        self.assertIn("未提供 Triton 源码改写", report)

    def test_knowledge_case_scopes_ancestor_evidence(self):
        a = self.attempt(1, "baseline.ttir")
        child = self.attempt(2, a["path"] + "/candidate.ttir")
        rejected = self.attempt(
            3, child["path"] + "/candidate.ttir", status="no_stable_gain"
        )
        for attempt in (a, child):
            attempt["blocks"] = [dict(marginal=1.2), dict(marginal=1.1)]
        self.state["current"] = child["path"] + "/candidate.ttir"
        self.state["final"]["selected_round"] = 2
        knowledge_review(self.run, self.state)
        notes = sorted(p.read_text() for p in (self.run / "kb/learned").glob("*.md"))
        self.assertEqual(len(notes), 2)
        self.assertIn("最终第 2 轮的祖先", notes[0])
        self.assertIn("此候选获最终采用", notes[1])
        self.assertIn("机制假设", notes[0])
        self.assertIn(str(self.run / "final.json"), notes[1])
        self.assertIn(
            "回退记录", (self.run / rejected["path"] / "knowledge.md").read_text()
        )


if __name__ == "__main__":
    unittest.main()
