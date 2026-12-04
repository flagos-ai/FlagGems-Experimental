"""Bind measured H100 kernels to the frozen inputs used in each report row."""

import json
from functools import lru_cache

from h100_workspace import ROOT


@lru_cache(maxsize=16)
def read_reference(relative):
    return json.loads((ROOT / relative).read_text())


def kernel_identity(op, data, record, name):
    if op == "sum":
        return [
            (stage["input_sha256"], stage["stages"]["cubin"])
            for stage in data["artifacts"][name][str(record["n"])]
        ]
    if op == "mm":
        family = data["families"][record["family"]]
        return [
            (
                family["audits"][name]["input_sha256"],
                family["resources"][name]["stages"]["cubin"],
            )
        ]
    if op in ("layer_norm", "layer_norm_backward_dx"):
        key = name if op == "layer_norm" else f"{name}/b{record['block']}"
        info = data["kernels"][key]
        return [(info["ttir_sha256"], info["cubin_sha256"])]
    if op == "var_mean":
        info = data["resources"][name]
        return [(info["ttir_sha256"], info["products"]["cubin"])]
    if op == "vector_add":
        return [
            (
                data["input_ttir"][name]["sha256"],
                data["artifacts"][name]["stages"]["cubin"],
            )
        ]
    info = data["artifacts"][record["group"]][name]
    return [(info["input_sha256"], info["stages"]["cubin"])]


def report_kernels(op, reference, candidate):
    archive = read_reference(reference["timing_record"])

    def shape(row):
        if "shape" in row:
            return row["shape"]
        if "M" in row:
            return [row["M"], row["N"]]
        return [row["n"]]

    target = json.loads(reference["shape"])
    matched = [
        r
        for r in archive["records"]
        if shape(r) == target and r.get("name", r.get("kernel")) == candidate
    ]
    if len(matched) != 1:
        raise ValueError(
            f"{op} case {reference['case_index']}: ambiguous archived timing"
        )
    # The key (block/group/family or n) identifies the frozen route in both sessions.
    # The two sequences also encode a change in the number of launched kernels for Sum.
    names = ["baseline", "single" if op == "sum" else candidate]
    return {name: kernel_identity(op, archive, matched[0], name) for name in names}


def confirm(op, data, record, reference, candidate, fresh_code):
    native = read_reference("H100/executable-sections.json")
    result = {}
    for name, expected in report_kernels(op, reference, candidate).items():
        measured = kernel_identity(op, data, record, name)
        if len(measured) != len(expected):
            raise ValueError(
                f"{op} case {reference['case_index']}, {name}: input TTIR or cubin differs from report"
            )
        result[name] = []
        for (ir, cubin), (ref_ir, ref_cubin) in zip(measured, expected):
            code = fresh_code[cubin]
            if ir != ref_ir or code != native[ref_cubin]:
                raise ValueError(
                    f"{op} case {reference['case_index']}, {name}: TTIR or machine instructions differ"
                )
            result[name].append(
                dict(
                    ttir_sha256=ir,
                    cubin_sha256=cubin,
                    report_cubin_sha256=ref_cubin,
                    executable_sections=code,
                )
            )
    return dict(
        case_index=int(reference["case_index"]),
        shape=json.loads(reference["shape"]),
        kernels=result,
    )
