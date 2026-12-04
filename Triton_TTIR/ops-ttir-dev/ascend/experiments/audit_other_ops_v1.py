"""Replay representative gain/control points of the twelve non-MM final candidates."""

import argparse
import importlib
import os
import traceback

import native
import torch
from baselines import write
from freeze import HERE
from round3_run import read, run
from round4_reductions.sum import run as sum_run

CONFIG = {
    "attention_dkdv": ("round3_selection.edits", "h100_selection_v1", False, [0, 24]),
    "int4_gemm": ("round3_selection.edits", "h100_selection_v1", False, [0, 6]),
    "layer_norm": ("ln_specialize.edits", "ln_reuse", False, [0, 15]),
    "layer_norm_backward_dx": ("round4_dx.edits", "dx_batch_v3", True, [0, 15]),
    "logsumexp": ("round3_reductions.edits", "lse_dispatch_v3", False, [17, 18]),
    "mean": ("round3_reductions.edits", "reduce_h100_v1", False, [0, 26]),
    "moe_routing": ("round3_selection.edits", "h100_moe_groups_v2", False, [0, 3]),
    "norm_quant": ("round3_linear.edits", "bounded_rne", False, [0, 15]),
    "partial_topk": ("round4_topk.edits", "tier_sign_v2", True, [0, 22]),
    "sum": (None, "sum_dual_output", True, [0, 15]),
    "var_mean": ("round4_reductions.kernels", "rows_group_v2", True, [18, 24]),
    "vector_add": ("round4_vector.edits", "v4_aligned", True, [11, 14]),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="audit_results/other_ops_v1")
    parser.add_argument("--points", nargs="*", help="Optional op:index selections")
    args = parser.parse_args()
    torch.set_num_threads(4)
    native.init()
    rows = read("shape_results.json")
    for op, (module_name, variant, fourth, indices) in CONFIG.items():
        module = importlib.import_module(module_name) if module_name else None
        for index in indices:
            if args.points is not None and f"{op}:{index}" not in args.points:
                continue
            dest = HERE / args.output / op / f"{index:02}.json"
            assert not dest.exists(), dest
            row = next(r for r in rows if r["op"] == op and r["index"] == index)
            try:
                if op == "sum":
                    result = sum_run(index, row["shape"][0], "repeat")
                else:
                    result = run(
                        row,
                        "repeat",
                        variant,
                        module.rewrite,
                        None,
                        round4=fourth,
                        candidate_grid=(
                            getattr(module, "candidate_grid", None) if fourth else None
                        ),
                    )
                old = read(
                    f"round{4 if fourth else 3}/results/{variant}/repeat/{op}/{index:02}.json"
                )
                key = "executions" if op == "sum" else "stages"
                assert (
                    result[key] == old[key]
                ), "replay artifacts or launch sequence changed"
                result["historical_total"] = old["total"]
                result["historical_increment"] = old["increment"]
                result["artifact_sequence_matches"] = True
            except Exception:
                result = dict(status="FAIL", error=traceback.format_exc())
            write(
                dest,
                dict(
                    op=op,
                    index=index,
                    shape=row["shape"],
                    variant=variant,
                    device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                    **result,
                ),
            )
            print(
                op,
                index,
                result["status"],
                result.get("total"),
                result.get("increment"),
                flush=True,
            )
