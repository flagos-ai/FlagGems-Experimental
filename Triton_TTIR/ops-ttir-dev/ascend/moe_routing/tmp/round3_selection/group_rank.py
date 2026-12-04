"""Port the archived 8-group rank and broadcast membership rewrites to Ascend."""

import ast
from functools import cache

from freeze import H100_ROOT


@cache
def archived_edit(script, function):
    root = H100_ROOT / "moe_routing" / "tmp"
    path = root / script
    (node,) = [
        item
        for item in ast.parse(path.read_text()).body
        if isinstance(item, ast.FunctionDef) and item.name == function
    ]
    module = ast.Module(body=[node], type_ignores=[])
    namespace = {}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[function]


def grouped(ir, experts):
    ir = archived_edit("scripts/make_candidates.py", "membership")(ir, experts)
    return archived_edit("round2/make_candidates.py", "rank")(ir, experts)
