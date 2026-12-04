import argparse
import json
import os
import tempfile
import traceback
from pathlib import Path

import cases
import native
import torch
import triton
from accuracy import verify
from baselines import write
from freeze import HERE, digest, freeze
from streamed import streamed, unrolled_statistics, vector_statistics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("op")
    ap.add_argument(
        "--tag",
        choices=[
            "bounded_columns_v1",
            "bounded_columns_v2",
            "lane_stats_v1",
            "unroll_stats_v1",
            "lane_default_v1",
        ],
        default="bounded_columns_v2",
    )
    ap.add_argument("--indices", nargs="+", type=int)
    a = ap.parse_args()
    native.init()
    torch.set_num_threads(4)
    mod = cases.load(a.op)
    for i, s in enumerate(cases.MATRIX[a.op]["shapes"]):
        if a.indices is not None and i not in a.indices:
            continue
        previous = json.loads(
            (HERE / "results" / "baseline_v2" / a.op / f"{i:02}.json").read_text()
        )
        if previous["status"] == "PASS":
            continue
        out = HERE / "results" / a.tag / a.op / f"{i:02}.json"
        if out.exists():
            continue
        torch.manual_seed(42 + i)
        c = cases.make(a.op, s, mod)
        step = c.steps[0]
        fn, grid, args, opts = step
        result = dict(
            op=a.op,
            shape=s,
            parent_status="source binary compilation failed",
            device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        )
        if a.tag == "lane_default_v1":
            opts = {}
        result["options"] = opts
        result["grid"] = list(grid)
        try:
            # Capture the TTIR actually generated before the failing native binary stage.
            with tempfile.TemporaryDirectory() as tmp, triton.knobs.cache.scope():
                triton.knobs.cache.dir = tmp
                try:
                    fn[grid](*args, **opts)
                except Exception as e:
                    assert "overflow, requires" in str(e), str(e)
                else:
                    raise ValueError(
                        "Source now compiles; qualify a paired baseline first"
                    )
                files = list(Path(tmp).glob("*/" + fn.__name__ + ".ttir"))
                assert len(files) == 1, files
                src = files[0].read_text()
            key = digest(src)[:20]
            folder = HERE / "ir" / a.op / key
            freeze(folder / "source_without_binary.ttir", src)
            candidate = streamed(src, a.op, s[1])
            if a.tag == "bounded_columns_v2":
                candidate = candidate.replace(
                    "-> (f32, f32) {", "-> (f32, f32) : i32 {"
                ).replace("step %step_col {", "step %step_col : i32 {")
            if a.tag in ("lane_stats_v1", "lane_default_v1"):
                candidate = vector_statistics(src, a.op, s[1])
            if a.tag == "unroll_stats_v1":
                candidate = unrolled_statistics(src, a.op, s[1])
                key = f"{key}_n{s[1]}"
                folder = HERE / "ir" / a.op / key
                freeze(folder / "source_without_binary.ttir", src)
            dest = folder / (a.tag + ".ttir")
            freeze(dest, candidate)
            abi = (
                (["*fp16"] * 4 + ["*fp32"] * 2 + ["i32", "i32"])
                if a.op == "layer_norm_backward_dx"
                else ["*fp16"] * 3 + ["*fp32", "*i8", "*fp32"]
            )
            ck = native.from_file(dest, opts, abi)
            launch = ck[grid]
            c.clear()
            launch(*args[: len(abi)])
            checks = verify(a.op, s, c)
            result.update(
                status="CANDIDATE_ONLY",
                source_ttir=digest(src),
                candidate_ttir=digest(candidate),
                npubin=digest(ck.kernel),
                group=key,
                checks=checks,
            )
        except Exception:
            result.update(status="FAIL", error=traceback.format_exc())
        write(out, result)
        print(i, s, result["status"], flush=True)


if __name__ == "__main__":
    main()
