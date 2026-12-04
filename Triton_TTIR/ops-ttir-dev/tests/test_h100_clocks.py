import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import h100_clocks as clocks


class ClockProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (clocks.ROOT / "reference/cases.csv").open(newline="") as stream:
            cls.cases = [r for r in csv.DictReader(stream) if r["platform"] == "h100"]

    def plan(self, op):
        return clocks.clock_plan(op, [r for r in self.cases if r["operator"] == op])

    def test_archived_sampling_decisions(self):
        for op, count, active in [
            ("mean", 1348, 941),
            ("var_mean", 65, 64),
            ("sum", 432, 422),
        ]:
            plan = self.plan(op)
            self.assertEqual((plan["samples"], plan["active_samples"]), (count, active))
            self.assertEqual(
                (plan["lock_sm_mhz"], plan["observed_memory_mhz"]), (1830, 2619)
            )
        plan = self.plan("sum")
        self.assertEqual(plan["sm_mhz_counts"], {345: 1, 1830: 431})
        self.assertEqual(plan["idle_sm_mhz_counts"], {345: 1, 1830: 9})
        self.assertIsNone(self.plan("logsumexp")["lock_sm_mhz"])
        self.assertEqual(
            self.plan("logsumexp")["active_sm_mhz_counts"],
            {1830: 964, 1680: 1, 1785: 1, 1815: 1},
        )
        self.assertIsNone(self.plan("attention_dkdv")["lock_sm_mhz"])

    def test_local_refusal_and_restoration(self):
        plan = self.plan("mean")
        probe = dict(
            uuid="GPU-test", name="NVIDIA H100 80GB HBM3", sm_mhz=345, memory_mhz=2619
        )
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            clocks, "snapshot", return_value=probe
        ):
            out = Path(tmp) / "clock.json"
            with patch.object(clocks, "smi", return_value="42") as command:
                with self.assertRaisesRegex(ValueError, "active compute"):
                    with clocks.apply_clock_plan(plan, "5", out):
                        self.fail("busy card must stop before entering the worker")
                self.assertEqual(command.call_count, 1)
            with patch.object(clocks, "smi", return_value="") as command:
                with self.assertRaisesRegex(RuntimeError, "worker failed"):
                    with clocks.apply_clock_plan(plan, "5", out):
                        raise RuntimeError("worker failed")
                self.assertEqual(command.call_args_list[-1].args, ("5", "-rgc"))
                self.assertTrue(json.loads(out.read_text())["reset"])

    def test_preserve_configured_clock(self):
        plan = self.plan("mean")
        probe = dict(
            uuid=plan["archived_uuid"],
            name="NVIDIA H100 80GB HBM3",
            sm_mhz=1980,
            memory_mhz=2619,
        )
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            clocks, "snapshot", return_value=probe
        ), patch.object(clocks, "smi", return_value="") as cmd, patch.dict(
            clocks.os.environ, TTIR_H100_PRESERVE_SM_LOCK="1"
        ):
            out = Path(tmp) / "clock.json"
            with clocks.apply_clock_plan(plan, "5", out):
                pass
            self.assertEqual(cmd.call_count, 1)
            self.assertTrue(json.loads(out.read_text())["external_lock_preserved"])

    def test_replay_telemetry_checks_requested_frequency(self):
        plan = self.plan("var_mean")
        probe = dict(
            uuid=plan["archived_uuid"],
            name="NVIDIA H100 80GB HBM3",
            sm_mhz=345,
            memory_mhz=2619,
        )
        doc = {
            "load_samples": [
                {
                    "state": f"now, {probe['uuid']}, 1770 MHz, 2619 MHz, 155 W, 35, 60 %, 0"
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            clocks, "snapshot", return_value=probe
        ), patch.object(clocks, "smi", return_value=""):
            out, raw = Path(tmp) / "clock.json", Path(tmp) / "main.json"
            raw.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "Fresh telemetry differs"):
                with clocks.apply_clock_plan(plan, "4", out, raw):
                    pass
            result = json.loads(out.read_text())
            self.assertEqual(result["measured"]["active_sm_mhz_counts"], {"1770": 1})
            self.assertTrue(result["reset"])
