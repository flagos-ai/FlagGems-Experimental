"""Verify and export the H100 report's per-shape, ordered file-entry launch sequences."""

import argparse
import ast
import csv
import hashlib
import io
import json
import re
import runpy
import shutil
from collections import defaultdict
from functools import cache
from pathlib import Path

from h100_edits import EDIT_ROOT, regenerate

ROOT = Path(__file__).resolve().parents[1]
H100 = ROOT / "H100"
INDEX = Path(__file__).with_name("h100_ir.csv")
LINK = re.compile(r"\[[^\]]+\]\(([^()]+\.ttir)\)")
HASH = re.compile(r"\b[a-f0-9]{64}\b")
SINGLE = {"layer_norm", "var_mean", "vector_add"}
FIELDS = (
    "operator",
    "case_index",
    "shape",
    "version",
    "stage_index",
    "ttir",
    "sha256",
    "evidence",
    "verification",
)


@cache
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mapping(op, shapes):
    folder = H100 / op
    if op in SINGLE:
        return {
            s: ([folder / "baseline.ttir"], [folder / "optimized.ttir"]) for s in shapes
        }
    root = folder / "ttir"
    pairs = {}
    for line in (root / "README.md").read_text().splitlines():
        if not re.match(r"^\| \d", line):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if op in ("mean", "logsumexp") and cells[1] != "性能":
            continue
        if op == "mm":
            sizes = [(int(n),) * 3 for n in cells[0].split(",")]
            baseline, final = LINK.findall(cells[4]), LINK.findall(cells[6])
            if not all(
                p.endswith("/host_abi/" + name)
                for p, name in zip(
                    baseline + final, ("baseline.ttir", "host_pid.ttir"), strict=True
                )
            ):
                raise ValueError(
                    f"MM must compare matched descriptor ABI and host_pid: {line}"
                )
        else:
            sizes = [tuple(ast.literal_eval(d.strip()) for d in cells[0].split("×"))]
            if op == "sum":
                baseline, final = LINK.findall(cells[1]), LINK.findall(cells[2])
                if len(baseline) != 2 or len(final) != (
                    1 if sizes[0][0] <= 16384 else 2
                ):
                    raise ValueError(f"Unexpected Sum launch sequence: {line}")
            else:
                links = LINK.findall(line)
                if len(links) != (4 if op in {"partial_topk", "moe_routing"} else 2):
                    raise ValueError(f"Unexpected TTIR columns: {line}")
                baseline, final = links[::2], links[1::2]
        for shape in sizes:
            if shape in pairs:
                raise ValueError(f"Duplicate launch mapping for {op} {shape}")
            pairs[shape] = ([root / p for p in baseline], [root / p for p in final])
    if set(pairs) != set(shapes):
        raise ValueError(f"Shape coverage mismatch in {op}: {set(pairs) ^ set(shapes)}")
    return pairs


@cache
def read(path):
    return json.loads(path.read_text())


def row_for(records, shape):
    matches = [r for r in records if tuple(r["shape"]) == shape]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one archived measurement for {shape}, found {len(matches)}"
        )
    return matches[0]


def expected_hashes(op, shape, side):
    """Look up each version's stage hashes independently of the Markdown group links."""
    root = H100 / op
    tmp = root / "tmp"
    baseline = side == "baseline"
    version = "baseline" if baseline else "final"
    if op in SINGLE:
        proof = root / "report.md"
        lines = [
            line
            for line in proof.read_text().splitlines()
            if line.startswith(f"| [{side}.ttir]")
        ]
        if len(lines) != 1:
            raise ValueError(f"Missing {side} hash in {proof}")
        hashes = HASH.findall(lines[0])
    elif op in ("mean", "logsumexp"):
        base = tmp / "manifests/baseline.json"
        group = read(base)["mapping"]["x".join(map(str, shape))]["group"]
        if baseline:
            proof, hashes = base, [read(base)["groups"][group]["ttir_sha256"]]
        else:
            selection = "round2_finalist" if op == "mean" else "selection_round4"
            proof = tmp / "results" / f"{selection}.json"
            hashes = [read(proof)["groups"][group]["sha256"]]
    elif op == "mm":
        family = read(tmp / "manifests/baseline.json")["shape_to_family"][str(shape[0])]
        proof = tmp / "host_allshape_v1/inputs_v4.json"
        hashes = [
            read(proof)["families"][family]["baseline" if baseline else "host_pid"][
                "sha256"
            ]
        ]
    elif op == "sum":
        proof = tmp / "ablation/manifest.json"
        route = read(proof)["routes"]["baseline" if baseline else "single"][
            str(shape[0])
        ]
        hashes = [stage["sha256"] for stage in route]
    elif op in ("norm_quant", "partial_topk"):
        proof = tmp / "ablation_v1/manifest.json"
        record = row_for(read(proof)["records"], shape)["sha256"][version]
        hashes = [
            record[s]
            for s in (("local", "merge") if op == "partial_topk" else ("kernel",))
        ]
    elif op == "attention_dkdv":
        proof = tmp / "results/ablation_v2/main/measurement/benchmark.json"
        hashes = [row_for(read(proof)["points"], shape)["ttir_sha256"][version]]
    elif op == "int4_gemm":
        manifest = tmp / "multiround/r6/manifest.json"
        record = row_for(read(manifest)["cases"], shape)
        if baseline:
            proof, hashes = manifest, [record["baseline_sha256"]]
        else:
            proof = tmp / "multiround/r6/selection.json"
            hashes = [read(proof)["kernels"][record["id"]]["sha256"]]
    elif op == "moe_routing":
        proof = tmp / "ablation_v1/manifest.json"
        records = [
            r
            for r in read(proof)["entries"]
            if r["variant"] == version and r["experts"] == shape[1]
        ]
        hashes = [r["sha256"] for r in sorted(records, key=lambda r: r["stage"])]
    elif op == "layer_norm_backward_dx":
        proof = tmp / "results/round4/selected_benchmark.json"
        data = read(proof)
        blocks = {r["block"] for r in data["records"] if (r["M"], r["N"]) == shape}
        if len(blocks) != 1:
            raise ValueError(f"Missing dX block for {shape}")
        hashes = [data["kernels"][f"{side}/b{blocks.pop()}"]["ttir_sha256"]]
    else:
        raise ValueError(f"No evidence for {op}")
    return proof.relative_to(ROOT).as_posix(), hashes


@cache
def regenerate_mm(family):
    folder = H100 / "mm"
    generator = folder / "tmp/host_allshape_v1/make_inputs.py"
    manifest = json.loads((folder / "tmp/manifests/baseline.json").read_text())
    cfg = manifest["families"][family]
    source = folder / "ttir" / family / "baseline.ttir"
    if sha(source) != cfg["ttir_sha256"]:
        raise ValueError(f"Incorrect original-ABI MM input for {family}")
    return runpy.run_path(str(generator))["build"](cfg, source.read_text(), "pid")


def build():
    cases = defaultdict(list)
    with INDEX.with_name("cases.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            if r["platform"] == "h100":
                cases[r["operator"]].append(r)
    result = []
    for op, rows in cases.items():
        shapes = [tuple(json.loads(r["shape"])) for r in rows]
        if len(shapes) != len(set(shapes)):
            raise ValueError(f"Duplicate reference shape in {op}")
        by_shape = mapping(op, shapes)
        for r, shape in zip(rows, shapes, strict=True):
            baseline, final = by_shape[shape]
            for side, paths in (("baseline", baseline), ("optimized", final)):
                proof, wanted = expected_hashes(op, shape, side)
                for stage, (path, expected_hash) in enumerate(
                    zip(paths, wanted, strict=True)
                ):
                    h = sha(path)
                    if h != expected_hash:
                        raise ValueError(
                            f"{op} {shape} {side} stage {stage}: {h} differs from {proof}"
                        )
                    verification = "frozen TTIR"
                    if op == "mm":
                        expected = regenerate_mm(path.parent.parent.name)[
                            int(side == "optimized")
                        ]
                        if expected != path.read_text():
                            raise ValueError(f"MM generated TTIR differs: {path}")
                        verification = "regenerated from original ABI TTIR"
                    elif op == "attention_dkdv" and side == "optimized":
                        parent = path.resolve().with_name("parent.ttir")
                        if shape[3] == 128:
                            edit = runpy.run_path(
                                str(H100 / op / "tmp/multiround/r6_generate.py")
                            )["dv_late"]
                            text = edit(parent.read_text())
                        else:
                            text = parent.read_text()
                        if text != path.read_text():
                            raise ValueError(
                                f"Attention candidate differs from its selected R6 edit: {path}"
                            )
                        verification = (
                            "regenerated R6 edit"
                            if shape[3] == 128
                            else "verified R6 parent fallback"
                        )
                    result.append(
                        dict(
                            operator=op,
                            case_index=r["case_index"],
                            shape=r["shape"],
                            version=side,
                            stage_index=stage,
                            ttir=path.relative_to(ROOT).as_posix(),
                            sha256=h,
                            evidence=proof,
                            verification=verification,
                        )
                    )
    if len(cases) != 13 or sum(len(rows) for rows in cases.values()) != 379:
        raise ValueError("Invalid H100 reference coverage")
    return result


def render(rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--write", action="store_true", help="rebuild the repository reference index"
    )
    mode.add_argument(
        "--check", action="store_true", help="verify the committed reference index"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="export a self-contained index and deduplicated frozen TTIR",
    )
    a = parser.parse_args()
    rows = build()
    expected = render(rows)
    if a.write:
        INDEX.write_bytes(expected)
    elif not INDEX.is_file() or INDEX.read_bytes() != expected:
        parser.error(
            "H100 IR index differs from the current artifact and independent hash records"
        )
    generated, used = regenerate(rows, ROOT)
    unexpected = set(EDIT_ROOT.rglob("*.patch")) - used
    if unexpected:
        parser.error(f"Unreferenced TTIR edits: {sorted(unexpected)}")
    if a.output_dir:
        out = a.output_dir.resolve()
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            parser.error("Choose an empty output directory for the export.")
        (out / "ttir").mkdir()
        for row in rows:
            dest = out / "ttir" / (row["sha256"] + ".ttir")
            if not dest.exists():
                dest.write_bytes(generated[row["sha256"]])
            row["ttir"] = dest.relative_to(out).as_posix()
            evidence = out / "evidence" / row["evidence"]
            if not evidence.exists():
                evidence.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / row["evidence"], evidence)
            row["evidence"] = evidence.relative_to(out).as_posix()
        (out / "h100_ir.csv").write_bytes(render(rows))
    unique = len({r["sha256"] for r in rows})
    print(
        f"Reconstructed and verified 379 H100 shapes, {len(rows)} stage references, "
        f"{unique} distinct TTIR files, {len(used)} baseline-to-final edits."
    )


if __name__ == "__main__":
    main()
