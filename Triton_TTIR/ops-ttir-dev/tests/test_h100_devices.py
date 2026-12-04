import csv
import json
import os
import unittest
from unittest.mock import patch

from scripts.h100_devices import ROOT, original_devices


class OriginalDeviceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT / "reference/cases.csv").open(newline="") as stream:
            cls.cases = [c for c in csv.DictReader(stream) if c["platform"] == "h100"]
        path = next(
            ROOT / c["timing_record"] for c in cls.cases if c["operator"] == "mean"
        )
        snapshot = json.loads(path.read_text())["gpu_snapshot"].splitlines()
        cls.uuids = {
            row["index"]: row["uuid"]
            for row in csv.DictReader(snapshot, skipinitialspace=True)
        }
        cls.expected = {
            "layer_norm": "7",
            "mean": "5",
            "var_mean": "4",
            "mm": "7",
            "sum": "3",
            "logsumexp": "0",
            "vector_add": "0",
            "layer_norm_backward_dx": "7",
            "int4_gemm": "0",
            "moe_routing": "2",
            "norm_quant": "6",
            "attention_dkdv": "4",
            "partial_topk": "7",
        }

    def resolve(self, uuids, mask=None, operator=None):
        output = "\n".join(f"{idx}, {uuid}" for idx, uuid in uuids.items())
        cases = [c for c in self.cases if not operator or c["operator"] == operator]
        with patch.dict(os.environ, clear=True), patch(
            "scripts.h100_devices.subprocess.check_output", return_value=output
        ):
            if mask is not None:
                os.environ["CUDA_VISIBLE_DEVICES"] = mask
            return original_devices(cases)

    def test_current_and_reordered_devices(self):
        self.assertEqual(self.resolve(self.uuids), self.expected)
        shifted = {str(int(i) + 8): uuid for i, uuid in self.uuids.items()}
        expected = {op: str(int(i) + 8) for op, i in self.expected.items()}
        self.assertEqual(self.resolve(shifted), expected)

    def test_missing_or_replaced_card(self):
        cards = self.uuids.copy()
        del cards["7"]
        with self.assertRaisesRegex(ValueError, "original H100.*missing"):
            self.resolve(cards)
        cards["7"] = "GPU-00000000-1111-2222-3333-444444444444"
        with self.assertRaisesRegex(ValueError, "original H100.*missing"):
            self.resolve(cards)

    def test_visibility_restrictions(self):
        for mask in ("7,3", self.uuids["7"], self.uuids["7"][:12]):
            self.assertEqual(self.resolve(self.uuids, mask, "mm"), {"mm": "7"})
        for mask in ("3", "", "-1", "3,-1,7"):
            with self.assertRaisesRegex(ValueError, "outside CUDA_VISIBLE_DEVICES"):
                self.resolve(self.uuids, mask, "mm")
        with self.assertRaisesRegex(ValueError, "ambiguous CUDA_VISIBLE_DEVICES"):
            self.resolve(self.uuids, "GPU-", "mm")
