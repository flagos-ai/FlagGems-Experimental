import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ttir_harness.common import digest, read, save
from ttir_harness.control import context, drive
from ttir_harness.session import initialize, stall, submit


class KnowledgeModeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "run"
        self.source = self.root / "source.py"
        self.source.write_text("def kernel(): pass\n")
        self.method = self.root / "method.json"
        self.card = self.root / "library/card.md"
        self.card.parent.mkdir()
        self.card.write_text("A test reference")

    def initialize(self, mode):
        def init_block(run, action, out, seed):
            (run / "baseline.ttir").write_text("base")
            save(out, dict(timing=dict(median_us={"source": 10}), baseline=dict(binary="base")))
            save(run / "source_baseline.json", {})

        with patch("ttir_harness.session.worker", side_effect=init_block):
            initialize(
                self.run,
                self.source,
                "kernel",
                self.source,
                [1],
                "cuda",
                dict(pairs=3, sample_ms=1, min_gain=0.02),
                self.card.parent,
                knowledge_mode=mode,
            )
        save(
            self.method,
            dict(
                name="edit",
                hypothesis="h",
                mechanism="m",
                source_support="no",
                source_explanation="reason",
                parent_sha256=digest(self.run / "baseline.ttir"),
            ),
        )

    def test_off_never_transitions_on_misses_and_stall_ends_the_proposer_loop(self):
        self.initialize("off")
        for _ in range(2):
            self.assertEqual(
                submit(self.run, self.run / "baseline.ttir", self.method)["status"], "unchanged"
            )
        ctx = context(self.run)
        self.assertNotIn("knowledge", ctx)
        self.assertEqual(ctx["phase"], "independent")
        with self.assertRaisesRegex(ValueError, "disabled"):
            stall(self.run, "no ideas")
        command = [sys.executable, "-c", """print('{"action":"stalled","reason":"no ideas"}')"""]
        with patch("ttir_harness.control.finalize", return_value={"selected_round": 0}) as finish:
            drive(self.run, command, 4)
            finish.assert_called_once_with(self.run, "no ideas")
        (turn,) = (self.run / "planner").iterdir()
        self.assertEqual(read(turn / "context.json")["task"]["knowledge_mode"], "off")
        self.assertEqual(read(turn / "invocation.json")["returncode"], 0)
        self.assertEqual(read(turn / "stdout.txt")["action"], "stalled")

    def test_always_pins_the_cited_bytes_and_stays_in_knowledge_after_promotion(self):
        self.initialize("always")
        self.assertIn(str(self.card), context(self.run)["knowledge"])
        m = read(self.method)
        m.update(knowledge_refs=[str(self.card)], knowledge_sha256=["stale"])
        save(self.method, m)
        new = self.root / "edit.ttir"
        new.write_text("child")
        with self.assertRaisesRegex(ValueError, "changed after planning"):
            submit(self.run, new, self.method)
        m["knowledge_sha256"] = [digest(self.card)]
        save(self.method, m)

        def measured(run, action, out, seed, **paths):
            us = dict(baseline=10.0, parent=10.0, control=10.0, candidate=8.0)
            block = dict(
                programs=dict(parent=dict(binary="base"), candidate=dict(binary="new")),
                timing=dict(rows=[{"us": us} for _ in range(3)]),
            )
            save(out, block)
            return block

        with patch("ttir_harness.session.worker", side_effect=measured):
            attempt = submit(self.run, new, self.method)
        self.assertEqual(attempt["status"], "accepted")
        self.assertEqual(attempt["submission"], "manual")
        self.card.write_text("A later revision")
        (ref,) = attempt["knowledge"]
        self.assertEqual(digest(self.run / ref["snapshot"]), ref["sha256"])
        self.assertEqual(context(self.run)["phase"], "knowledge")
