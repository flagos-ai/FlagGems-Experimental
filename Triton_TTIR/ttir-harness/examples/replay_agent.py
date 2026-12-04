"""Replay the gated proposals of a previous live-agent run when the actual parent matches."""

import json
from pathlib import Path
import sys


def propose(context, archive):
    old_task = json.loads((archive / "task.json").read_text())
    for field in ("source_hash", "case_hash", "shape", "kernel", "device"):
        if context["task"][field] != old_task[field]:
            raise ValueError(
                f"recorded proposals require the same {field}; use a live agent for new inputs"
            )
    history = json.loads((archive / "state.json").read_text())["attempts"]
    tried = {a["child_hash"] for a in context["rounds"]}
    for a in history:
        if (
            a["child_hash"] in tried
            or a["parent_hash"] != context["parent_sha256"]
            or a["phase"] != context["phase"]
        ):
            continue
        loc = archive / a["path"]
        # All relative source-port references in archived proposals resolve beside method.json.
        method = json.loads((loc / "method.json").read_text())
        if method["source_support"] == "yes":
            method["source_file"] = str(loc / "source_port.py")
        out = Path(context["run"]) / f"replay-method-{len(tried)}.json"
        out.write_text(json.dumps(method, ensure_ascii=False))
        return dict(action="submit", ttir=str(loc / "candidate.ttir"), method=str(out))
    if context["phase"] == "independent" and any(
        a["parent_hash"] == context["parent_sha256"]
        and a["phase"] == "knowledge"
        and a["child_hash"] not in tried
        for a in history
    ):
        return dict(action="stalled", reason="recorded independent proposals for this parent exhausted")
    return dict(action="finish", reason="recorded proposals for this verified parent exhausted")


if __name__ == "__main__":
    print(json.dumps(propose(json.load(sys.stdin), Path(sys.argv[1]).resolve())))
