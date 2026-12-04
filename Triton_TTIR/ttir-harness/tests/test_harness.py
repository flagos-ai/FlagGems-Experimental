import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ttir_harness.__main__ import inputs
from ttir_harness.common import digest, read, save, write
from ttir_harness.control import context, finalize
from ttir_harness.session import assess, frozen, submit


def block(candidate=8.0, control=10.0, binary="new"):
    return dict(
        timing=dict(
            rows=[
                dict(us=dict(baseline=10.0, parent=10.0, candidate=candidate, control=control))
                for _ in range(9)
            ]
        ),
        programs=dict(parent=dict(binary="parent"), candidate=dict(binary=binary)),
    )


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.r = Path(self.temp.name)
        self.base = self.r / "baseline.ttir"
        write(self.base, "parent")
        self.h = digest(self.base)
        self.c = self.r / "edit.ttir"
        write(self.c, "child")
        self.method = self.r / "m.json"
        save(
            self.method,
            dict(
                name="test",
                hypothesis="H",
                mechanism="M",
                source_support="no",
                source_explanation="test only",
                parent_sha256=self.h,
            ),
        )
        save(
            self.r / "task.json",
            dict(
                baseline_hash=self.h,
                policy={"min_gain": 0.02},
                knowledge_dir=str(self.r / "kb"),
                kernel="op",
                shape=[1024],
                source=str(self.r / "original_triton.py"),
                device="npu",
            ),
        )
        save(
            self.r / "init.json",
            dict(
                timing=dict(median_us={"source": 10.0, "baseline": 10.0}),
                environment=dict(
                    host="test-host",
                    system="Linux",
                    python="3.12",
                    torch="2.0",
                    triton="3.0",
                    compiler_distribution="0.7.0",
                    target="GPUTarget(npu)",
                    visible="default",
                    device_name="Ascend910",
                    device="npu",
                ),
                signature=dict(
                    contract=dict(grid=[1, 1, 1], repeat_safe=True),
                    abi=[],
                    indices=[],
                    entry="op",
                    compile_options={},
                ),
            ),
        )
        save(
            self.r / "state.json",
            dict(
                current="baseline.ttir",
                current_hash=self.h,
                attempts=[],
                misses=0,
                events=[],
                phase="independent",
                final=None,
            ),
        )

    def attempt(self, results):
        def measured(run, mode, out, seed, **paths):
            result = next(results)
            save(out, result)
            return result

        with patch("ttir_harness.session.worker", side_effect=measured):
            return submit(self.r, self.c, self.method)

    def test_noise_and_win_fraction(self):
        self.assertTrue(assess(block(), 0.02)["passed"])
        self.assertFalse(assess(block(9.9), 0.02)["passed"])
        self.assertFalse(assess(block(8, 8.7), 0.02)["passed"])
        mixed = block()
        for row in mixed["timing"]["rows"][:3]:
            row["us"]["candidate"] = 11
        self.assertFalse(assess(mixed, 0.02)["passed"])

    def test_stall_then_knowledge_and_atomic_promotion(self):
        self.assertNotIn("knowledge", context(self.r))
        self.assertEqual(self.attempt(iter([block(), block(10.0)]))["status"], "no_stable_gain")
        self.assertEqual(self.attempt(iter([block(binary="parent")]))["status"], "identical_binary")
        self.assertEqual((self.r / "optimized.ttir").read_text(), "parent")
        self.assertIn("knowledge", context(self.r))
        with self.assertRaisesRegex(ValueError, "knowledge"):
            self.attempt(iter([]))
        m = read(self.method)
        m["knowledge_refs"] = [str(self.base)]
        save(self.method, m)
        self.assertEqual(self.attempt(iter([block(), block()]))["status"], "accepted")
        self.assertEqual((self.r / "optimized.ttir").read_text(), "child")
        self.assertNotIn("knowledge", context(self.r))
        with self.assertRaisesRegex(ValueError, "stale parent"):
            self.attempt(iter([]))
        write(self.r / "optimized.ttir", "interrupted publication")
        frozen(self.r)
        self.assertEqual((self.r / "optimized.ttir").read_text(), "child")
        write(self.base, "corrupt")
        with self.assertRaisesRegex(ValueError, "digest"):
            frozen(self.r)

    def test_final_regression_rolls_back(self):
        self.attempt(iter([block(), block()]))
        results = iter([block(10.2), block(10.0)])

        def timed(run, mode, out, seed, **paths):
            result = next(results)
            save(out, result)
            return result

        with (
            patch("ttir_harness.control.worker", side_effect=timed),
            patch("ttir_harness.control.render"),
            patch("ttir_harness.control.knowledge_review"),
        ):
            final = finalize(self.r, "done")
        self.assertEqual(final["selected_round"], 0)
        self.assertEqual(len(final["fallbacks"]), 1)
        self.assertEqual(digest(self.r / "optimized.ttir"), self.h)

    def test_discover_kernel_and_adapter(self):
        source = self.r / "entry.py"
        write(source, "@triton.jit\ndef op(x): pass\ndef build(shape,device,seed): pass\n")
        self.assertEqual(inputs(source, None, None), ("op", source))
        write(source, source.read_text() + "@triton.jit\ndef another(x): pass\n")
        with self.assertRaisesRegex(ValueError, "entry"):
            inputs(source, None, None)


if __name__ == "__main__":
    unittest.main()
