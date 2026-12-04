"""Default proposer for 'optimize'. Runs only when a user starts an agent-driven run."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .common import digest, read, save, write

GUIDE = """Act as a Triton IR optimization engineer. Use only the supplied experiment data.
Return a single decision. In the independent phase derive one new edit from the current
parent TTIR, shape and measurements. When progress stalls, signal stalled and explain why.
In the knowledge phase use the supplied references and cite their numeric IDs. Finish when
plausible ideas or budget are exhausted. Do not run commands or change files yourself.
Keep the callable ABI, grid, options and math contract. State a concrete hypothesis and
a mechanism that could explain a gain. Do not predict measured numbers. To submit, express
the TTIR change as ordered literal replacements on the current parent, with exact expected
occurrence counts. Use enough context to select the intended site. Each proposal is one
causal change or a justified inseparable combination. If expressible in Triton supply
corresponding edits on the provided Python source; keep its callable interface. If the
source basis is the original, include all changes needed to represent the cumulative child. State the
source limitation otherwise. Unused string/array fields may be empty. Write explanations in Chinese."""
STR = {"type": "string"}
EDITS = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {"old": STR, "new": STR, "count": {"type": "integer"}},
        "required": ["old", "new", "count"],
        "additionalProperties": False,
    },
}
FIELDS = dict(
    action={"type": "string", "enum": ["submit", "stalled", "finish"]},
    reason=STR,
    name=STR,
    hypothesis=STR,
    mechanism=STR,
    source_support={"type": "string", "enum": ["yes", "no"]},
    source_explanation=STR,
    ttir_edits=EDITS,
    source_edits=EDITS,
    knowledge_ids={"type": "array", "items": {"type": "integer"}},
)
SCHEMA = {
    "type": "object",
    "properties": FIELDS,
    "required": list(FIELDS),
    "additionalProperties": False,
}


def replace(text, edits):
    if not edits:
        raise ValueError("submitted a program without edits")
    for e in edits:
        if (
            not e["old"]
            or type(e["count"]) is not int
            or e["count"] < 1
            or text.count(e["old"]) != e["count"]
        ):
            raise ValueError(
                "edit occurrence count differs on the current parent: " + repr(e["old"][:80])
            )
        text = text.replace(e["old"], e["new"])
    return text


def prepare(ctx):
    run = Path(ctx["run"])
    ir = Path(ctx["selected_ttir"]).read_text()
    parent_source = Path(ctx["selected_ttir"]).parent / "source_port.py"
    current = next(
        (
            a
            for a in reversed(ctx["rounds"])
            if a.get("status") == "accepted" and a["child_hash"] == ctx["parent_sha256"]
        ),
        None,
    )
    has_port = (
        current is not None
        and current.get("source_port", {}).get("status") == "verified"
        and parent_source.is_file()
    )
    source = (parent_source if has_port else Path(ctx["original_source"])).read_text()
    task = ctx["task"]
    setup = read(run / "init.json")
    measured = read(run / current["path"] / "confirm.json") if current else setup
    program = measured["programs"]["candidate"] if current else setup["baseline"]
    cards = []
    if ctx["phase"] == "knowledge":
        # Send bounded excerpts with stable indices; local agent clients can use context for full cards.
        for name in ctx["knowledge"]:
            p = Path(name)
            content = p.read_bytes()
            cards.append(
                dict(
                    id=len(cards),
                    file=p.name,
                    sha256=digest(content),
                    text=content.decode("utf-8")[:6500],
                )
            )
    payload = dict(
        phase=ctx["phase"],
        shape=task["shape"],
        kernel=task["kernel"],
        target=setup["environment"]["target"],
        launch=setup["signature"],
        resources=program["resources"],
        measured_median_us=measured.get("timing", {}).get("median_us", {}),
        policy=task["policy"],
        prior_attempts=[
            {k: a[k] for k in ("name", "phase", "status", "reason", "blocks")}
            for a in ctx["rounds"]
        ],
        case=(run / "case_snapshot.py").read_text(),
        parent_ttir=ir,
        current_source=source,
        source_basis=("verified parent port" if has_port else "original source"),
    )
    if cards:
        payload["knowledge"] = cards
    return ir, source, payload


def materialize(ctx, root, answer, ir, source, knowledge=()):
    if answer["action"] in ("finish", "stalled"):
        return {"action": answer["action"], "reason": answer["reason"]}
    if answer["action"] != "submit":
        raise ValueError("unknown action")
    method = {
        k: answer[k]
        for k in ("name", "hypothesis", "mechanism", "source_support", "source_explanation")
    }
    ids = answer["knowledge_ids"]
    cards = ctx.get("knowledge", [])
    if any(type(i) is not int or i < 0 or i >= len(cards) for i in ids):
        raise ValueError("unknown knowledge reference")
    if bool(ids) != (ctx["phase"] == "knowledge"):
        raise ValueError(
            "use at least one supplied reference in the knowledge phase and none in the independent phase"
        )
    method.update(parent_sha256=ctx["parent_sha256"], knowledge_refs=[cards[i] for i in ids])
    if ids:
        method["knowledge_sha256"] = [knowledge[i]["sha256"] for i in ids]
    candidate = replace(ir, answer["ttir_edits"])
    if method["source_support"] == "yes":
        port = replace(source, answer["source_edits"])
        write(root / "source_port.py", port)
        method["source_file"] = "source_port.py"
    write(root / "candidate.ttir", candidate)
    save(root / "method.json", method)
    return dict(
        action="submit", ttir=str(root / "candidate.ttir"), method=str(root / "method.json")
    )


def ask_codex(dest, prompt, schema, attempt=0):
    save(dest / "schema.json", schema)
    write(dest / f"prompt-{attempt}.txt", prompt)
    model = os.getenv("TTIR_CODEX_MODEL")
    save(dest / "model.json", {"requested_model": model})
    out = dest / f"response-{attempt}.json"
    with (dest / f"agent-{attempt}.log").open("w") as log:
        subprocess.run(
            [
                "codex",
                "exec",
                *(["--model", model] if model else []),
                "--ephemeral",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "--output-schema",
                str(dest / "schema.json"),
                "--output-last-message",
                str(out),
                "-",
            ],
            cwd=dest,
            input=prompt,
            text=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return read(out)


def infer_case(source, kernel, shape, dest):
    fields = dict(
        status={"type": "string", "enum": ["ready", "needs_contract"]},
        assumptions=STR,
        case_source=STR,
    )
    schema = {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }
    prompt = """Construct a standalone Python call adapter for the supplied Triton implementation and concrete
shape. Return build(shape,device,seed) -> Case. Use all args in original order (including constexpr),
the correct grid/options, disjoint preallocated buffers unless aliasing is required, independently
computed eager CPU references for ALL outputs and mutable arguments, per-output (rtol,atol), and a
reset function that detects missed writes. Seed inputs. Do not import or run the original kernel or
use it as the oracle. Declare and justify dtype, strides, constants, domain, timing assumptions in Chinese.
Use the source launch wrapper/tests when present. If semantics or a required parameter cannot be
inferred responsibly, return needs_contract and identify the missing fact. Do not run commands.
Case must be imported from ttir_harness. Here is its definition:\n"""
    prompt += Path(__file__).with_name("__init__.py").read_text() + "\n"
    prompt += json.dumps(
        dict(entry=kernel, shape=shape, source=source.read_text()), ensure_ascii=False
    )
    answer = ask_codex(dest, prompt, schema)
    if answer["status"] != "ready":
        raise ValueError("source contract needs more information: " + answer["assumptions"])
    compile(answer["case_source"], "generated_case.py", "exec")
    case = dest / "generated_case.py"
    write(case, answer["case_source"])
    return case, answer["assumptions"]


def propose(ctx):
    ir, source, payload = prepare(ctx)
    proposals = Path(ctx["run"]) / "proposals"
    proposals.mkdir(exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix="agent-", dir=proposals))
    prompt = GUIDE + "\n" + json.dumps(payload, ensure_ascii=False)
    for attempt in range(2):
        try:
            return materialize(
                ctx,
                dest,
                ask_codex(dest, prompt, SCHEMA, attempt),
                ir,
                source,
                payload.get("knowledge", ()),
            )
        except (ValueError, KeyError) as exc:
            if attempt:
                raise
            prompt += (
                "\nYour previous proposed edits could not be applied: "
                + str(exc)
                + ". Return a corrected decision."
            )


if __name__ == "__main__":
    print(json.dumps(propose(json.load(sys.stdin)), ensure_ascii=False))
