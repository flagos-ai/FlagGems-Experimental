import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ttir_harness.__main__ import inputs
from ttir_harness.common import digest, save
from ttir_harness.control import context
from ttir_harness.storage import PACKAGE_DIR, RULES_DIR, data_home, library_path, named_run, output_path


class StorageTests(unittest.TestCase):
    def test_user_data_locations_and_name_validation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, clear=True):
            root = Path(tmp)
            os.environ["HOME"] = tmp
            self.assertEqual(data_home(), root / ".local/state/ttir-harness")
            os.environ["XDG_STATE_HOME"] = str(root / "state")
            self.assertEqual(data_home(), root / "state/ttir-harness")
            os.environ["TTIR_HARNESS_HOME"] = str(root / "custom")
            self.assertEqual(named_run("sample"), root / "custom/runs/sample")
            self.assertEqual(library_path({}), root / "custom/knowledge")
            self.assertEqual(
                library_path({"knowledge_dir": str(PACKAGE_DIR.parent / "knowledge")}), library_path({})
            )
            for name in ("", ".", "..", "../outside", "/absolute/path", "nested/name"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    named_run(name)

    def test_checkout_and_symlink_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "checkout"
            (repo / "ttir_harness").mkdir(parents=True)
            (repo / "ttir_harness/session.py").touch()
            (repo / "pyproject.toml").touch()
            (root / "alias").symlink_to(repo, target_is_directory=True)
            for path in (repo, repo / "custom/path", root / "alias/results", PACKAGE_DIR / "learned"):
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "outside"):
                    output_path(path)
            self.assertEqual(output_path(root / "my-runs"), root / "my-runs")

    def test_wheel_rules_and_external_library_in_stalled_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            library = root / "personal"
            library.mkdir()
            (root / "external.md").write_text("independent reference")
            save(library / "sources.json", ["../external.md"])
            (library / "my-rule.md").write_text("private notes")
            run = root / "run"
            run.mkdir()
            (run / "baseline.ttir").write_text("program")
            identity = digest(run / "baseline.ttir")
            save(run / "task.json", dict(knowledge_dir=str(library), baseline_hash=identity))
            save(run / "init.json", dict(timing=dict(median_us={})))
            save(
                run / "state.json",
                dict(
                    current="baseline.ttir",
                    current_hash=identity,
                    phase="knowledge",
                    attempts=[],
                    events=[],
                    final=None,
                ),
            )
            paths = {Path(p).resolve() for p in context(run)["knowledge"]}
            self.assertIn(RULES_DIR / "loop-offsets.md", paths)
            self.assertIn(library / "my-rule.md", paths)
            self.assertIn(root / "external.md", paths)
            self.assertFalse((library / "learned").exists())

    def test_bare_input_without_a_registered_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "custom.py"
            source.write_text("@triton.jit\ndef kernel(x): pass\n")
            self.assertEqual(inputs(source, None, None), ("kernel", None))
