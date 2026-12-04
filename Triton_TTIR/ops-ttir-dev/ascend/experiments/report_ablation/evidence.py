"""Check the rows behind the incremental 910C measurements without a device."""

import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASCEND = ROOT.parent
# The selected indices are part of the measurement design. "all" uses matrix.json.
DESIGN = {
    "attention_dkdv": ("complex", [2, 5, 10, 18, 26]),
    "int4_gemm": ("complex", [0, 1, 12, 16]),
    "layer_norm": ("layernorm", "all"),
    "layer_norm_backward_dx": ("layernorm", "all"),
    "logsumexp": ("reductions", [12, 16, 18, 19, 21, 25, 29]),
    "mean": ("reductions", [3, 13, 19, 21, 26]),
    "mm": ("memory", "all"),
    "moe_routing": ("complex", [0, 1, 12, 13]),
    "norm_quant": ("complex", [0, 7, 13, 15, 17]),
    "sum": ("reductions", [1, 12, 13, 14, 16]),
    "partial_topk": ("topk", "all"),
    "var_mean": ("reductions", [6, 8, 12, 18, 20, 21, 22, 24]),
    "vector_add": ("memory", "all"),
}


def read(path):
    return json.loads(path.read_text())


def verify_files(node):
    if isinstance(node, dict):
        if "file" in node:
            assert (
                hashlib.sha256((ASCEND / node["file"]).read_bytes()).hexdigest()
                == node["ttir"]
            )
            assert len(node["npubin"]) == 64
        else:
            for child in node.values():
                verify_files(child)
    elif isinstance(node, list):
        for child in node:
            verify_files(child)


def verify_series(folder, op, design, matrix, *, rechecks=None):
    files = sorted((folder / op).glob("*/*.json")) + sorted(
        folder.glob(f"*/{op}/*.json")
    )
    if rechecks is not None:
        files += sorted(rechecks.glob("*/*.json"))
    by_mode = {}
    for path in files:
        d = read(path)
        assert d["op"] == op and d["shape"] == matrix[op]["shapes"][d["index"]]
        check = d.get("checks") or d.get("accuracy") or d["correctness"]
        assert check and all(
            v["guards"] and math.isfinite(v["max_checked_abs_error"])
            for v in check.values()
        )
        labels = set(check) | {"control"}
        assert len(d["raw"]) == d["rounds"]
        for row in d["raw"]:
            assert (
                len(row["order"]) == len(labels)
                and set(row["order"]) == set(row["us"]) == labels
            )
            assert all(t > 0 and math.isfinite(t) for t in row["us"].values())
        anchor = d.get("control") or next(iter(check))
        aa = statistics.median(
            row["us"][anchor] / row["us"]["control"] for row in d["raw"]
        )
        assert "aa" not in d or d["aa"] == aa
        kernels = d.get("artifacts") or d.get("executions") or d["stages"]
        verify_files(kernels)
        index = d["index"]
        name = "same_seed_check" if "aa_recheck" in path.parts else d["mode"]
        mode = by_mode.setdefault(name, {})
        assert index not in mode and kernels
        mode[index] = (d["seed"], kernels, aa)
    main, repeat = by_mode["main"], by_mode["repeat"]
    indices = set(range(len(matrix[op]["shapes"]))) if design == "all" else set(design)
    assert main.keys() == repeat.keys() == indices, op
    for i in main:
        assert main[i][0] != repeat[i][0] and main[i][1] == repeat[i][1]
    for i, (seed, kernels, _) in by_mode.get("confirm", {}).items():
        assert seed not in (main[i][0], repeat[i][0]) and kernels == main[i][1]
    for i, (seed, kernels, _) in by_mode.get("same_seed_check", {}).items():
        assert seed == main[i][0] and kernels == main[i][1]
    return (
        len(main),
        len(by_mode.get("confirm", {})) + len(by_mode.get("same_seed_check", {})),
    )


def verified_counts():
    matrix = read(ASCEND / "matrix.json")["operators"]
    counts = {}
    for op, (group, design) in DESIGN.items():
        folder = ROOT / group / "results"
        rechecks = (
            ROOT / group / "aa_recheck" / op if op == "layer_norm_backward_dx" else None
        )
        counts[op] = verify_series(folder, op, design, matrix, rechecks=rechecks)
    # Additional intermediates and distributions on shapes already counted above.
    for op, indices in (("mean", [13, 21, 26]), ("var_mean", [8, 12, 24])):
        verify_series(ROOT / "reductions/method_step_results", op, indices, matrix)
    verify_series(
        ROOT / "complex/int4_steps_v2/results",
        "int4_gemm",
        DESIGN["int4_gemm"][1],
        matrix,
    )
    for dist in ("all_equal", "integer_ties", "mixed_zero"):
        folder = ROOT / "topk/results/distributions" / dist
        verify_series(folder, "partial_topk", [15], matrix)
        assert all(
            read(p)["distribution"] == dist
            for p in folder.glob("*/partial_topk/*.json")
        )
    return counts


if __name__ == "__main__":
    for op, (points, confirmations) in verified_counts().items():
        print(f"{op}: {points} shapes x 2 runs, {confirmations} follow-ups")
