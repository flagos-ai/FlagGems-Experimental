"""Reconstruct the historical H100 driver layout in a disposable, writable copy."""

import csv
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLATFORM = ROOT / "H100"
OP_PATHS = {"layer_norm_backward_dx": "layer_norm/backward_dx"}


def regenerated_files(bundle, op):
    """Read the files addressed by the committed per-stage selection for this operator."""
    with (ROOT / "reference/h100_ir.csv").open(newline="") as stream:
        hashes = {r["sha256"] for r in csv.DictReader(stream) if r["operator"] == op}
    if not hashes:
        raise ValueError(f"Missing H100 IR index for {op}")
    files = {}
    for digest in hashes:
        path = bundle / "ttir" / f"{digest}.ttir"
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Regenerated TTIR differs for {op}: {path}")
        files[digest] = data
    return files


def prepare(view, operators):
    """Create a private copy. Frozen TTIR, protocol documents and manifests stay byte-exact."""
    view = Path(view)
    if view.exists() and any(view.iterdir()):
        raise ValueError(f"Workspace must be empty: {view}")
    view.mkdir(parents=True, exist_ok=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(PLATFORM / "complex_suite", view / "complex_suite", ignore=ignore)
    for op in dict.fromkeys(["layer_norm", *operators]):
        archive = PLATFORM / op / "tmp"
        dest = view / OP_PATHS.get(op, op)
        dest.mkdir(parents=True)
        bundle = os.environ.get("TTIR_REPLAY_IR_BUNDLE")
        generated = (
            regenerated_files(Path(bundle), op) if bundle and op in operators else {}
        )
        materialized = set()

        def copy_file(src, dst):
            # Native drivers use multiple names for the same frozen file.
            if generated and Path(src).suffix == ".ttir":
                digest = hashlib.sha256(Path(src).read_bytes()).hexdigest()
                if digest in generated:
                    Path(dst).write_bytes(generated[digest])
                    shutil.copystat(src, dst)
                    materialized.add(digest)
                    return dst
            return shutil.copy2(src, dst)

        for subdir in ("scripts", "manifests", "history"):
            shutil.copytree(
                archive / subdir,
                dest,
                dirs_exist_ok=True,
                ignore=ignore,
                copy_function=copy_file,
            )
        for item in archive.iterdir():
            if item.name in {
                "scripts",
                "manifests",
                "history",
                ".original-docs",
                "representative.md.in",
                "__pycache__",
            }:
                continue
            if item.is_dir():
                shutil.copytree(
                    item,
                    dest / item.name,
                    dirs_exist_ok=True,
                    ignore=ignore,
                    copy_function=copy_file,
                )
            else:
                copy_file(item, dest / item.name)
        # Archived human-readable reports have updated hyperlinks. Several original
        # protocols hash their historical markdown, whose bytes are also distributed.
        if (archive / ".original-docs").is_dir():
            shutil.copytree(
                archive / ".original-docs",
                dest,
                dirs_exist_ok=True,
                copy_function=copy_file,
            )
        missing = generated.keys() - materialized
        if missing:
            raise ValueError(
                f"Selected TTIR absent from {op} workspace: {sorted(missing)}"
            )
        for filename in ("common.py", "benchmark.py", "verify_pipeline.py"):
            path = dest / filename
            if op in ("mean", "logsumexp", "var_mean") and path.is_file():
                source = path.read_text()
                updated = source.replace(
                    "/root/tmp/", tempfile.gettempdir() + "/"
                ).replace(
                    "/root/venvs/ir-ops-dev/pyvenv.cfg", sys.prefix + "/pyvenv.cfg"
                )
                if op in ("mean", "logsumexp") and filename == "common.py":
                    # The archived manifest records the absolute libdevice path.
                    # Resolve it in memory before the existing backend options/full
                    # wheel verification; the on-disk manifest hash stays stable.
                    updated = updated.replace(
                        'json.loads((ROOT / "baseline.json").read_text())',
                        'json.loads((ROOT / "baseline.json").read_text().replace('
                        + repr("/root/venvs/ir-ops-dev/")
                        + ", "
                        + repr(sys.prefix + "/")
                        + "))",
                    )
                if updated != source:
                    path.write_text(updated)
    bootstrap = view / ".python"
    bootstrap.mkdir()
    shutil.copy2(
        Path(__file__).with_name("h100_debug_paths.py"), bootstrap / "sitecustomize.py"
    )


def environment(view):
    """Environment shared by the public replay drivers and their subprocesses."""
    env = os.environ.copy()
    git_dir = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "--absolute-git-dir"], text=True
    ).strip()
    env.update(
        PYTHONNOUSERSITE="1",
        LD_LIBRARY_PATH="",
        PYTHONPATH=os.pathsep.join([str(Path(view) / ".python"), str(view)]),
        TTIR_REPLAY_VIEW=str(Path(view).resolve()),
        GIT_DIR=git_dir,
        GIT_WORK_TREE=str(ROOT),
        PYTHONUNBUFFERED="1",
    )
    env.pop("PYTHONHOME", None)
    return env
