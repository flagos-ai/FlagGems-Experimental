"""Replay published H100 edits against frozen inputs without a patch tool or GPU."""

import hashlib
import re
from pathlib import Path

EDIT_ROOT = Path(__file__).with_name("edits") / "H100"
HUNK = re.compile(rb"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@\n")


def edit_path(root, op, before, after):
    return root / op / (before[:16] + "--" + after[:16] + ".patch")


def apply_edit(source, patch, before, after):
    """Apply each unified-diff hunk at its recorded offset with exact context."""
    lines = patch.splitlines(keepends=True)
    if lines[:2] != [
        f"--- baseline/{before}.ttir\n".encode(),
        f"+++ optimized/{after}.ttir\n".encode(),
    ]:
        raise ValueError(
            "TTIR edit does not declare the selected source and result hashes"
        )
    original = source.splitlines(keepends=True)
    result = []
    offset = 0
    i = 2
    while i < len(lines):
        hunk = HUNK.fullmatch(lines[i])
        if not hunk:
            raise ValueError(f"Invalid edit header at line {i + 1}")
        old_line, old_count, new_line, new_count = (
            int(v) if v is not None else 1 for v in hunk.groups()
        )
        start = old_line - int(old_count > 0)
        if start < offset or start + old_count > len(original):
            raise ValueError(f"TTIR edit hunk outside baseline at line {i + 1}")
        result.extend(original[offset:start])
        offset = start
        new_start = len(result)
        if new_start != new_line - int(new_count > 0):
            raise ValueError("TTIR edit target offset mismatch")
        i += 1
        while i < len(lines) and not lines[i].startswith(b"@@"):
            mark, content = lines[i][:1], lines[i][1:]
            if mark not in (b" ", b"-", b"+"):
                raise ValueError(f"Invalid TTIR edit line {i + 1}")
            if mark != b"+":
                if offset >= len(original) or original[offset] != content:
                    raise ValueError(
                        f"TTIR edit is incompatible with baseline at line {offset + 1}"
                    )
                offset += 1
            if mark != b"-":
                result.append(content)
            i += 1
        if offset - start != old_count or len(result) - new_start != new_count:
            raise ValueError("TTIR edit hunk length mismatch")
    result.extend(original[offset:])
    data = b"".join(result)
    if hashlib.sha256(data).hexdigest() != after:
        raise ValueError(f"Reconstructed TTIR differs from published SHA256 {after}")
    return data


def regenerate(rows, root, edits=EDIT_ROOT):
    """Return hash-indexed bytes and verify the complete ordered launch routes."""
    contents = {}
    baselines = {}
    for row in rows:
        if row["version"] == "baseline":
            digest = row["sha256"]
            if digest not in contents:
                source = (root / row["ttir"]).read_bytes()
                if hashlib.sha256(source).hexdigest() != digest:
                    raise ValueError(f"Baseline SHA256 mismatch for {row['ttir']}")
                contents[digest] = source
            key = row["operator"], row["case_index"], row["stage_index"]
            baselines[key] = digest

    used = set()
    for row in rows:
        if row["version"] == "optimized":
            key = row["operator"], row["case_index"], row["stage_index"]
            before, after = baselines[key], row["sha256"]
            if before != after:
                patch = edit_path(edits, row["operator"], before, after)
                if patch not in used:
                    contents[after] = apply_edit(
                        contents[before], patch.read_bytes(), before, after
                    )
                    used.add(patch)
    return contents, used
