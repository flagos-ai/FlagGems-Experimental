"""Resolve the original evidence paths recorded inside frozen experiment manifests."""

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def operator_dir(operator):
    published = ROOT / operator.replace("/", "_")
    if (published / "tmp/representative.md.in").is_file():
        return published
    return ROOT / operator


def evidence_path(relative):
    path = Path(relative)
    parts = path.parts
    if parts[:2] == ("layer_norm", "backward_dx"):
        folder = operator_dir("layer_norm/backward_dx")
        tail = parts[2:]
    else:
        folder = ROOT / parts[0]
        tail = parts[1:]
    if not (folder / "tmp/representative.md.in").is_file():
        return ROOT / path
    archive = folder / "tmp"
    direct = archive.joinpath(*tail)
    if direct.exists() or len(tail) > 1:
        return direct
    group = {
        ".py": "scripts",
        ".sh": "scripts",
        ".md": "history",
        ".log": "results",
        ".csv": "results",
    }.get(direct.suffix, "manifests")
    return archive / group / direct.name


def publish(operator, text):
    folder = operator_dir(operator)

    # Kernel launches in fenced examples also contain the Markdown delimiter "](".
    def relocate(match):
        url = match[1]
        if url is None or url.startswith(("https://", "http://", "#")):
            return match[0]
        return "](" + os.path.relpath(ROOT / url, folder) + ")"

    text = re.sub(r"```.*?```|\]\(([^)]+)\)", relocate, text, flags=re.DOTALL)
    intro = folder / "tmp/representative.md.in"
    if intro.is_file():
        title, body = text.split("\n", 1)
        text = "\n".join((title, "", intro.read_text(), "", body.lstrip("\n")))
    (folder / "report.md").write_text(text)
