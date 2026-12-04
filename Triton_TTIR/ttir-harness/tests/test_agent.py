import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ttir_harness.agent import prepare, propose, replace
from ttir_harness.common import digest, read, save


class AgentTests(unittest.TestCase):
    def test_feedback_uses_measured_parent_and_only_a_verified_source_port(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            parent = run / "rounds/1"
            parent.mkdir(parents=True)
            ir = parent / "candidate.ttir"
            ir.write_text("parent ir")
            (parent / "source_port.py").write_text("unverified port")
            (run / "original_triton.py").write_text("original")
            (run / "case_snapshot.py").write_text("oracle")
            save(
                run / "init.json",
                dict(
                    environment={"target": "test"},
                    signature={},
                    baseline={"resources": {"shared": 16}},
                ),
            )
            save(
                parent / "confirm.json",
                dict(
                    programs={"candidate": {"resources": {"shared": 8}}},
                    timing={"median_us": {"candidate": 9.0}},
                ),
            )
            attempt = dict(
                name="edit",
                phase="knowledge",
                status="accepted",
                reason="passed",
                blocks=[],
                path="rounds/1",
                child_hash=digest(ir),
                source_port={"status": "failed"},
            )
            ctx = dict(
                run=tmp,
                original_source=str(run / "original_triton.py"),
                selected_ttir=str(ir),
                rounds=[attempt],
                parent_sha256=digest(ir),
                phase="independent",
                task=dict(shape=[2], kernel="entry", policy={}),
            )
            _, source, payload = prepare(ctx)
            self.assertEqual(source, "original")
            self.assertEqual(payload["resources"]["shared"], 8)
            self.assertEqual(payload["measured_median_us"]["candidate"], 9.0)
            attempt["source_port"]["status"] = "verified"
            self.assertEqual(prepare(ctx)[2]["source_basis"], "verified parent port")

    def test_replacements_are_bound_to_parent(self):
        with self.assertRaises(ValueError):
            replace("a a", [{"old": "a", "new": "b", "count": 1}])
        self.assertEqual(replace("a a", [{"old": "a", "new": "b", "count": 2}]), "b b")

    def test_codex_protocol_with_local_double(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "parent.ttir").write_text("old ir")
            (root / "original_triton.py").write_text("old src")
            (root / "case_snapshot.py").write_text("oracle")
            save(
                root / "init.json",
                dict(environment=dict(target="test"), signature={}, baseline=dict(resources={})),
            )
            answer = dict(
                action="submit",
                name="edit",
                hypothesis="h",
                mechanism="m",
                source_support="yes",
                source_explanation="same operation",
                knowledge_ids=[],
                ttir_edits=[dict(old="old ir", new="new ir", count=1)],
                source_edits=[dict(old="old src", new="new src", count=1)],
            )
            exe = root / "codex"
            exe.write_text(
                "#!/usr/bin/env python3\nimport sys,json\nfrom pathlib import Path\n"
                "p=sys.stdin.read(); assert 'old ir' in p and 'old src' in p\n"
                "assert '--output-schema' in sys.argv and sys.argv[sys.argv.index('--model')+1]=='test-model'\n"
                "out=Path(sys.argv[sys.argv.index('--output-last-message')+1]); "
                + "out.write_text("
                + repr(json.dumps(answer))
                + ")\n"
            )
            exe.chmod(0o755)
            ctx = dict(
                run=tmp,
                selected_ttir=str(root / "parent.ttir"),
                parent_sha256=digest("old ir"),
                original_source=str(root / "original_triton.py"),
                phase="independent",
                rounds=[],
                task=dict(shape=[2], kernel="k", policy={}),
            )
            with patch.dict(
                os.environ,
                PATH=tmp + os.pathsep + os.environ["PATH"],
                TTIR_CODEX_MODEL="test-model",
            ):
                response = propose(ctx)
            self.assertEqual(response["action"], "submit")
            file = Path(response["method"])
            self.assertEqual(read(file)["parent_sha256"], digest("old ir"))
            self.assertEqual(Path(response["ttir"]).read_text(), "new ir")
            self.assertEqual((file.parent / "source_port.py").read_text(), "new src")
            self.assertIn('"parent_ttir": "old ir"', (file.parent / "prompt-0.txt").read_text())
            self.assertEqual(read(file.parent / "model.json")["requested_model"], "test-model")
