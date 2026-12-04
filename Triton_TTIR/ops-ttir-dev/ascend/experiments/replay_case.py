"""Replay one archived baseline or TTIR candidate without graph capture."""

import argparse
import json
import os

import cases
import native
import torch
from accuracy import verify
from freeze import HERE, digest


def prepare(op, index, candidate, base_tag, rows=None):
    if candidate in ("h100_port", "h100_port_parent"):
        record = json.loads(
            (HERE / "h100_port/main" / op / f"{index:02}.json").read_text()
        )
        assert (
            record["status"] == "MEASURED"
            and record["shape"] == cases.MATRIX[op]["shapes"][index]
        )
        shape = list(record["shape"])
        if rows is not None:
            shape[0] = min(shape[0], rows)
        case = cases.make(op, shape, cases.load(op))
        (step,) = case.steps
        assert step[1] == (shape[0], 1, 1)
        stage = record["stages"][
            "parent" if candidate == "h100_port_parent" else "candidate"
        ]
        path = HERE / stage["file"]
        assert digest(path.read_bytes()) == stage["ttir"]
        kernel = native.from_file(path, record["options"], record["abi"])
        if os.getenv("TRITON_ENABLE_SANITIZER", "false").lower() != "true":
            assert digest(kernel.kernel) == stage["npubin"]
        indices = [i for i in range(len(step[2])) if i not in step[0].constexprs]
        assert len(indices) == len(record["abi"])
        info = dict(
            name=step[0].__name__, ttir=stage["ttir"], binary=digest(kernel.kernel)
        )
        return (
            case,
            shape,
            [info],
            [native.launcher(kernel, step, dict(runtime_indices=indices))],
        )
    base = json.loads(
        (HERE / "results" / base_tag / op / f"{index:02}.json").read_text()
    )
    shape = cases.MATRIX[op]["shapes"][index]
    assert base["status"] == "PASS" and shape == base["shape"]
    config = None
    if op == "mm":
        path = HERE / "results/mm_autotune_v1" / f"{index:02}.json"
        config = json.loads(path.read_text())["selected"]
    case = cases.make(op, shape, cases.load(op), mm_config=config, profile=base_tag)
    compiled, launches = [], []
    archived_round = {"r3-": "round3", "r4-": "round4"}.get(candidate[:3])
    if candidate != "baseline":
        root = (
            HERE / archived_round / "results" / candidate[3:]
            if archived_round
            else HERE / "results" / candidate
        )
        record = json.loads((root / "main" / op / f"{index:02}.json").read_text())
        assert record["shape"] == shape and record["status"] in (
            "MEASURED",
            "IDENTICAL_BINARY",
        )
    if rows is not None:
        assert op in ("layer_norm", "layer_norm_backward_dx") and 0 < rows <= shape[0]
        # Neither kernel takes M as an argument. Only the row grid and allocation shrink.
        shape = [rows, shape[1]]
        case = cases.make(op, shape, cases.load(op), profile=base_tag)
    for idx, (step, stage) in enumerate(zip(case.steps, base["stages"], strict=True)):
        path = native.path_for(op, stage["key"], candidate)
        expected = (
            stage["source"]["ttir"]
            if candidate == "baseline"
            else record["stages"][idx]["candidate"]
        )
        if archived_round:
            selected = record["stages"][idx]["candidate"]
            path, expected = HERE / selected["file"], selected["ttir"]
        assert digest(path.read_bytes()) == expected
        expected_grid = tuple(stage["grid"]) if rows is None else (rows, 1, 1)
        assert expected_grid == step[1]
        kernel = native.from_file(path, stage["options"], stage["abi"])
        if (
            archived_round
            and os.getenv("TRITON_ENABLE_SANITIZER", "false").lower() != "true"
        ):
            assert digest(kernel.kernel) == selected["npubin"]
        compiled.append(
            dict(name=stage["name"], ttir=expected, binary=digest(kernel.kernel))
        )
        if archived_round == "round4":
            assert rows is None
            step = step[0], tuple(selected["grid"]), step[2], step[3]
        launches.append(native.launcher(kernel, step, stage))
    return case, shape, compiled, launches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op")
    parser.add_argument("index", type=int)
    parser.add_argument("candidate")
    parser.add_argument(
        "--base-tag", default=os.getenv("TTIR_REPLAY_BASE", "baseline_v2")
    )
    parser.add_argument("--rows", type=int, default=os.getenv("TTIR_REPLAY_ROWS"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    native.init()
    case, shape, compiled, launches = prepare(
        args.op, args.index, args.candidate, args.base_tag, args.rows
    )
    case.clear()
    for launch in launches:
        launch()
    print(
        json.dumps(
            dict(shape=shape, stages=compiled, accuracy=verify(args.op, shape, case))
        )
    )
