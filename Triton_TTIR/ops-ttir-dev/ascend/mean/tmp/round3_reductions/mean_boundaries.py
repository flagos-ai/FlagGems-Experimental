"""Check the remaining archived Mean shapes using the H100 sentinel and both references."""

import os

import torch

import cases
import native
from baselines import write
from freeze import HERE, digest, freeze
from rewrites import narrow
from round3_reductions.edits import rewrite
from stress import check, definitions

OP = "mean"
VARIANT = "reduce_h100_v1"
OUT = HERE / "round3_reductions" / "extra_mean"


def provide(op, case, variant, measured_index=None):
    (step,) = case.steps
    shape = list(case.inputs[0].shape)
    _, rec = native.baseline(op, step)
    src = native.path_for(op, rec["key"], "baseline")
    parent = narrow(src.read_text())
    cand = rewrite(op, None, shape, 0, parent, VARIANT)
    files = []
    fns = []
    for ir in (parent, cand):
        f = OUT / "ir" / digest(ir)[:20] / "kernel.ttir"
        freeze(f, ir)
        ck = native.from_file(f, step[3], rec["abi"])
        fns.append([native.launcher(ck, step, rec)])
        files.append(
            dict(
                file=str(f.relative_to(HERE)), ttir=digest(ir), npubin=digest(ck.kernel)
            )
        )
    return files, fns


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(42)
    native.init()
    helper = definitions(OP, {"prepare", "DISTRIBUTIONS"})
    for i, record in enumerate(cases.archived(OP)["mapping"].values()):
        shape = record["shape"]
        if shape in cases.MATRIX[OP]["shapes"]:
            continue
        for mode in helper["DISTRIBUTIONS"]:
            path = OUT / "results" / f"{i:02}_{mode}.json"
            if path.exists():
                continue
            res = check(
                OP, (shape, mode, 0, None), VARIANT, helper, kernel_provider=provide
            )
            write(
                path,
                dict(
                    shape=shape,
                    mode=mode,
                    device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                    **res,
                ),
            )
            print(
                shape,
                mode,
                {k: v == "PASS" for k, v in res["checks"].items()},
                flush=True,
            )
