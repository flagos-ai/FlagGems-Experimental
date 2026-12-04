# A direct CLI launch can resolve this operator-local script outside the engine.
if __name__ == "__main__" and __package__ is None:
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments"))

import argparse
import os
import random
import traceback

import cases
import torch
import triton
from baselines import write
from freeze import HERE
from timing import TimedGraph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indices", nargs="+", type=int)
    indices = ap.parse_args().indices
    mod = cases.load("mm")
    cfgs = mod.get_cuda_autotune_config()
    for i, shape in enumerate(cases.MATRIX["mm"]["shapes"]):
        path = HERE / "results" / "mm_autotune_v1" / f"{i:02}.json"
        if (indices is not None and i not in indices) or path.exists():
            continue
        torch.manual_seed(42)
        m, n, k = shape
        a, b = cases.sample((m, k)), cases.sample((k, n))
        out = torch.empty((m, n), device="npu", dtype=a.dtype)
        ref = a.float() @ b.float()
        rows = []
        cfg_order = list(range(len(cfgs)))
        random.Random(42 + i).shuffle(cfg_order)
        for j in cfg_order:
            cfg = cfgs[j]
            bm, bn, bk, group = (
                cfg.kwargs[k]
                for k in (
                    "BLOCK_SIZE_M",
                    "BLOCK_SIZE_N",
                    "BLOCK_SIZE_K",
                    "GROUP_SIZE_M",
                )
            )
            row = dict(
                index=j, config=[bm, bn, bk, group, cfg.num_warps, cfg.num_stages]
            )
            try:
                grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn), 1, 1)
                args = (
                    a,
                    b,
                    out,
                    m,
                    n,
                    k,
                    *a.stride(),
                    *b.stride(),
                    *out.stride(),
                    bm,
                    bn,
                    bk,
                    group,
                    "",
                )

                def launch():
                    return mod.matmul_kernel[grid](
                        *args, num_stages=cfg.num_stages, num_warps=cfg.num_warps
                    )

                out.fill_(float("nan"))
                launch()
                torch.testing.assert_close(
                    out.cpu().float(), ref.half().cpu().float(), atol=0.01, rtol=0.001
                )
                g = TimedGraph([launch], count=8)
                row["us"] = [g.sample(10) for _ in range(3)]
                del g
            except Exception:
                row["error"] = traceback.format_exc()
            rows.append(row)
        from statistics import median

        valid = [r for r in rows if "us" in r]
        winner = min(valid, key=lambda r: median(r["us"]))["config"] if valid else None
        write(
            path,
            dict(
                shape=shape,
                device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                configs=rows,
                selected=winner,
            ),
        )
        print(i, shape, winner, len(valid), flush=True)


if __name__ == "__main__":
    main()
