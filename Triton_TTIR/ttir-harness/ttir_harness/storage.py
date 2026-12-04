"""Locate immutable package resources and user-owned experiment data."""

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
RULES_DIR = PACKAGE_DIR / "rules"


def _is_checkout(directory):
    return (directory / "pyproject.toml").is_file() and (directory / "ttir_harness/session.py").is_file()


def data_home():
    override = os.environ.get("TTIR_HARNESS_HOME")
    if override:
        return Path(override).expanduser().resolve()
    state_home = os.environ.get("XDG_STATE_HOME")
    base = (
        Path(state_home)
        if state_home and Path(state_home).is_absolute()
        else Path.home() / ".local/state"
    )
    return base / "ttir-harness"


def output_path(path):
    target = Path(path).expanduser().resolve()
    if target.is_relative_to(PACKAGE_DIR) or any(_is_checkout(p) for p in (target, *target.parents)):
        raise ValueError(
            f"Choose an output directory outside the TTIR Harness checkout or package: {target}"
        )
    return target


def named_run(name):
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError("use a single directory name with --name, or use --run for an explicit path")
    return output_path(data_home() / "runs" / name)


def library_path(task):
    configured = task.get("knowledge_dir")
    # Older sessions froze a writable library at the package root. Keep their task hashes intact.
    if configured:
        directory = Path(configured).expanduser().resolve()
        if directory.name != "knowledge" or not (
            _is_checkout(directory.parent) or directory.parent == PACKAGE_DIR.parent
        ):
            return output_path(directory)
    return output_path(data_home() / "knowledge")
