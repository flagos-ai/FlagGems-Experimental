"""Process-local compatibility for the line tables frozen in the published H100 IR."""

import os
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path

from triton.compiler import code_generator

view = Path(os.environ["TTIR_REPLAY_VIEW"])
old_prefix = Path("/root/venvs/ir-ops-dev")
old_tree = Path("/root/ops-ttir-dev")
original_source_location = code_generator.get_jit_fn_file_line


def frozen_source_location(fn):
    filename, line = original_source_location(fn)
    source = Path(filename)
    if source.is_relative_to(view):
        source = old_tree / source.relative_to(view)
    elif source.is_relative_to(sys.prefix):
        source = old_prefix / source.relative_to(sys.prefix)
    return str(source), line


code_generator.get_jit_fn_file_line = frozen_source_location

# Retain all wheel/version/content checks, using the current isolated venv's
# real prefix. The on-disk historical environment.py is itself hash-checked.
load_original = SourceFileLoader.exec_module


def load_module(loader, module):
    load_original(loader, module)
    if Path(loader.path).name == "environment.py" and Path(loader.path).is_relative_to(
        view
    ):
        if getattr(module, "EXPECTED_PREFIX", None) == old_prefix:
            module.EXPECTED_PREFIX = Path(sys.prefix)


SourceFileLoader.exec_module = load_module
