import argparse
import json
import os
import traceback

import cases
import native
import torch
import torch_npu  # noqa: F401 (register the NPU backend)
from freeze import HERE


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ops", nargs="+")
    ap.add_argument("--tag", default="baseline_v1")
    ap.add_argument("--indices", nargs="+", type=int)
    args = ap.parse_args()
    native.init()
    torch.set_num_threads(4)
    for op in args.ops:
        mod = cases.load(op)
        for i, s in enumerate(cases.MATRIX[op]["shapes"]):
            if args.indices is not None and i not in args.indices:
                continue
            path = HERE / "results" / args.tag / op / f"{i:02d}.json"
            if (
                path.exists()
                and json.loads(path.read_text()).get("status") != "MM_CONFIG_PENDING"
            ):
                continue
            torch.manual_seed(42)
            out = dict(
                op=op,
                shape=s,
                device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                stages=[],
            )
            try:
                if (
                    op == "mm"
                    and not (
                        HERE / "results" / "mm_autotune_v1" / f"{i:02}.json"
                    ).exists()
                ):
                    continue
                config = (
                    json.loads(
                        (
                            HERE / "results" / "mm_autotune_v1" / f"{i:02}.json"
                        ).read_text()
                    )["selected"]
                    if op == "mm"
                    else None
                )
                case = cases.make(op, s, mod, mm_config=config, profile=args.tag)
                case.clear()
                kernels = []
                for step in case.steps:
                    ck, r = native.baseline(op, step)
                    out["stages"].append(r)
                    kernels.append(native.launcher(ck, step, r))
                torch.npu.synchronize()
                source_outputs = [t.clone() for t, _ in case.buffers]
                case.clear()
                for launch in kernels:
                    launch()
                torch.npu.synchronize()
                for old, (view, guard) in zip(source_outputs, case.buffers):
                    assert torch.equal(
                        view.cpu(), old.cpu()
                    ), "source/file output mismatch or unwritten sentinel"
                    assert (guard.cpu() == 73).all(), "guard changed"
                out["status"] = "PASS"
            except Exception:
                out.update(status="FAIL", error=traceback.format_exc())
            write(path, out)
            print(
                op,
                i,
                s,
                out["status"],
                out.get("error", "").splitlines()[-1:] or "",
                flush=True,
            )


if __name__ == "__main__":
    main()
