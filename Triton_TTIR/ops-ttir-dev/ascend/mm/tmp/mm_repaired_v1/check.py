"""Replay a repaired-baseline or candidate artifact with full output validation."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments"))
import cases  # noqa: E402
import native  # noqa: E402
import torch  # noqa: E402
from accuracy import verify  # noqa: E402
from freeze import HERE  # noqa: E402
from run import read  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("label", choices=["baseline", "candidate"])
p.add_argument("--index", type=int, default=0)
a = p.parse_args()
torch.set_num_threads(4)
native.init()
r = read(f"mm_repaired_v1/results/main/{a.index:02}.json")
case = cases.make("mm", r["shape"], cases.load("mm"), mm_config=r["config"])
ck = native.from_file(HERE / r["artifacts"][a.label]["file"], r["options"], r["abi"])
launch = native.launcher(ck, case.steps[0], r)
case.clear()
launch()
print({"accuracy": verify("mm", r["shape"], case)}, flush=True)
