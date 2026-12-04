"""Build the 910C operator views from the measured main/repeat records (no device needed)."""

import argparse
import hashlib
import json
import os
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from build_all_report_v1 import SECTIONS

ARCHIVE = Path(__file__).resolve().parent
ASCEND = ARCHIVE.parent
H100 = ASCEND.parent / "H100"
REPRESENTATIVES = {
    "mm": 14,
    "partial_topk": 15,
    "sum": 12,
    "var_mean": 6,
    "vector_add": 6,
}
STAGES = {
    "moe_routing": (("group_scores", "组分数"), ("select_experts", "专家选择")),
    "partial_topk": (("local", "局部选择"), ("merge", "归并")),
    "sum": (("partials", "部分和"), ("finish", "最终归约")),
}


def read(path):
    return json.loads(path.read_text())


@cache
def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path, directory):
    return Path(os.path.relpath(path, directory)).as_posix()


def link(label, path, directory):
    return f"[{label}]({relative(path, directory)})"


def samples(op, summary, mode):
    variant, round_id = summary["variant"], summary["round"]
    if op == "mm":
        return ARCHIVE / "mm_tiles_v1/results" / mode / variant
    if op == "partial_topk":
        return ARCHIVE / "topk_r5/results" / variant / mode
    if round_id not in (3, 4):
        raise ValueError(f"Unknown measurement round for {op}: {round_id}")
    return ARCHIVE / f"round{round_id}/results" / variant / mode / op


def sequences(op, record):
    if op == "mm":
        common = {key: record[key] for key in ("abi", "grid", "options")}
        return {
            label: [common | record["artifacts"][key]]
            for label, key in (("original", "baseline"), ("candidate", "candidate"))
        }
    if "executions" in record:
        # Sum can execute one fused stage instead of the baseline's two kernels.
        return record["executions"]
    return {
        side: [
            {key: s[key] for key in ("abi", "grid", "options")} | s[side]
            for s in record["stages"]
        ]
        for side in record["accuracy"]
    }


@dataclass(frozen=True)
class Point:
    index: int
    shape: tuple
    main: Path
    repeat: Path
    baseline: tuple
    candidate: tuple
    comparator: tuple
    same_as_previous: bool
    failure_record: Path | None

    def group_key(self):
        return (self.baseline, self.candidate, self.comparator)


def points(op, summary, rows, shapes):
    folders = [samples(op, summary, mode) for mode in ("main", "repeat")]
    expected = [f"{i:02}.json" for i in range(len(shapes))]
    for folder in folders:
        assert sorted(p.name for p in folder.glob("*.json")) == expected, folder
    result = []
    for i, (row, shape) in enumerate(zip(rows, shapes, strict=True)):
        main, repeat = [
            (folder / expected[i]).resolve(strict=True) for folder in folders
        ]
        a, b = read(main), read(repeat)
        assert row["index"] == a["index"] == b["index"] == i
        assert row["shape"] == a["shape"] == b["shape"] == shape
        assert a["seed"] != b["seed"]
        for key in (
            "stages",
            "executions",
            "artifacts",
            "abi",
            "options",
            "grid",
            "config",
        ):
            assert a.get(key) == b.get(key), (op, i, key)
        seq = sequences(op, a)
        paths = {}
        for side, stages in seq.items():
            files = tuple((ARCHIVE / s["file"]).resolve(strict=True) for s in stages)
            for path, s in zip(files, stages, strict=True):
                assert sha256(path) == s.get("ttir", s.get("sha256")), path
                assert re.fullmatch("[0-9a-f]{64}", s["npubin"]), (op, i, side)
                assert s["abi"] and isinstance(s["options"], dict)
                assert len(s["grid"]) == 3 and all(v > 0 for v in s["grid"])
            paths[side] = files
        same = "parent" in seq and [s["npubin"] for s in seq["parent"]] == [
            s["npubin"] for s in seq["candidate"]
        ]
        fail, comparator = None, ()
        if "original" in seq:
            assert row["status"] == "paired"
            base = paths["original"]
            if op == "mm":
                source_run = read(ARCHIVE / f"mm_repaired_v1/results/main/{i:02}.json")
                assert (
                    seq["original"][0]["npubin"]
                    == source_run["artifacts"]["baseline"]["hashes"]["npubin"]
                )
                for field in ("grid", "abi", "options"):
                    assert seq["original"][0][field] == source_run[field]
            else:
                source_run = read(ARCHIVE / row["baseline_record"])
                assert source_run["status"] == "PASS"
                for orig, host, frozen in zip(
                    seq["original"], source_run["stages"], row["stages"], strict=True
                ):
                    assert (ARCHIVE / orig["file"]).resolve() == (
                        ARCHIVE / frozen["baseline"]
                    ).resolve()
                    assert (
                        orig["npubin"]
                        == host["baseline"]["npubin"]
                        == host["source"]["npubin"]
                    )
                    for field in ("grid", "abi", "options"):
                        assert orig[field] == host[field]
        else:
            assert row["status"] == "candidate_only" and a["total"] is None
            fail = (ARCHIVE / row["baseline_record"]).resolve(strict=True)
            assert read(fail)["status"] == "FAIL", fail
            base = tuple(
                (ARCHIVE / s["source"]).resolve(strict=True) for s in row["stages"]
            )
            probe = read(ARCHIVE / row["accuracy_record"])
            assert len(base) == 1 and sha256(base[0]) == probe["source_ttir"]
            comparator = paths["parent"]
        result.append(
            Point(
                i,
                tuple(shape),
                main,
                repeat,
                base,
                paths["candidate"],
                comparator,
                same,
                fail,
            )
        )
    assert sum(not p.comparator for p in result) == summary["original_paired"]
    return result


def source_file(op, matrix):
    if op == "mm":
        source = ARCHIVE / "mm_repaired_v1/repaired_triton.py"
        want = read(ARCHIVE / "mm_repaired_v1/results/main/14.json")["source_sha256"]
    elif "ascend_source_sha256" in matrix:
        source, want = ARCHIVE / "source" / f"{op}.py", matrix["ascend_source_sha256"]
    else:
        source, want = H100 / op / "original_triton.py", matrix["source_sha256"]
    source = source.resolve(strict=True)
    assert sha256(source) == want, source
    return source


class Output:
    def __init__(self, check):
        self.check = check

    def symlink(self, path, target):
        dest = relative(target, path.parent)
        if path.is_symlink() and os.readlink(path) == dest:
            return
        if self.check:
            raise ValueError(f"Stale symlink: {path} should point to {dest}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and not path.is_symlink():
            raise FileExistsError(f"Refusing to replace a regular file at {path}")
        temp = path.with_name(f".{path.name}.new")
        temp.symlink_to(dest)
        temp.replace(path)

    def markdown(self, path, lines):
        data = "\n".join(lines).rstrip() + "\n"
        if path.is_file() and path.read_text() == data:
            return
        if self.check:
            raise ValueError(f"Stale generated document: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data)


def stage_names(op, n):
    if op == "sum" and n == 1:
        return (("fused", "部分和＋总和"),)
    if op in STAGES:
        assert len(STAGES[op]) == n
        return STAGES[op]
    assert n == 1
    return (("", "单阶段"),)


def expose_stages(view, op, folder, label, paths):
    published = []
    for (stage, name), target in zip(stage_names(op, len(paths)), paths, strict=True):
        alias = folder / stage / (label + ".ttir")
        view.symlink(alias, target)
        published.append((name, alias))
    return published


def build(view, op, summary, matrix, records, section):
    root = ASCEND / op
    index_dir = root / "ttir"
    source = source_file(op, matrix)
    view.symlink(root / "original_triton.py", source)
    rep = records[REPRESENTATIVES.get(op, 0)]
    assert not rep.comparator and not rep.same_as_previous, (op, rep.index)
    groups = {}
    index = [
        f"# {SECTIONS[op].title} · TTIR 索引",
        "",
        f"按总报告的 {len(records)} 个性能形状排列。每一行链接到实际测量的文件，多个阶段按启动顺序列出。"
        "同一份 TTIR 可用于不同 grid 或编译选项，具体参数、二进制哈希和计时样本见对应的主测与复测记录。",
        "",
    ]
    no_baseline = any(p.comparator for p in records)
    if no_baseline:
        index += [
            "宽行的初始基线超出 UB。单列的「初始源码 IR」没有可运行二进制。"
            "「可运行对照」是该形状实际计时的前一版，报告只对这些点计算增量。",
            "",
        ]
    index += [
        "| 序号 | Shape | "
        + ("初始基线 / 源码 IR | 可运行对照 | " if no_baseline else "基线 | ")
        + "最终候选 | 说明 | 原始测量 |",
        "|---:|---|---|" + ("---|" if no_baseline else "") + "---|---|---|",
    ]
    links = {}
    for p in records:
        group = groups.setdefault(p.group_key(), index_dir / f"group_{p.index:02}")
        if group not in links:
            baseline = expose_stages(
                view,
                op,
                group,
                "baseline_source_only" if p.comparator else "baseline",
                p.baseline,
            )
            candidate = expose_stages(view, op, group, "optimized", p.candidate)
            comparator = (
                expose_stages(view, op, group, "previous", p.comparator)
                if p.comparator
                else []
            )
            links[group] = (baseline, candidate, comparator)
        baseline, candidate, comparator = links[group]

        def stage_links(items):
            return " · ".join(link(n, alias, index_dir) for n, alias in items)

        if p.index == rep.index:
            view.symlink(root / "baseline.ttir", baseline[0][1])
            view.symlink(root / "optimized.ttir", candidate[0][1])
        notes = []
        if p.index == rep.index:
            notes.append("顶层代表")
        if p.comparator:
            notes.append(link("初始基线编译失败", p.failure_record, index_dir))
        if p.same_as_previous:
            notes.append("与前一版机器码相同")
        if len(p.baseline) != len(p.candidate):
            notes.append(f"{len(p.baseline)} 阶段 → {len(p.candidate)} 阶段")
        cols = [str(p.index), str(p.shape), stage_links(baseline)]
        if no_baseline:
            cols.append(stage_links(comparator) or "初始基线")
        cols += [
            stage_links(candidate),
            "；".join(notes) or "—",
            link("主测", p.main, index_dir) + " · " + link("复测", p.repeat, index_dir),
        ]
        index.append("| " + " | ".join(cols) + " |")
    view.markdown(index_dir / "README.md", index)
    stage_note = ""
    if len(rep.baseline) > 1 or len(rep.candidate) > 1:
        stage_note = f"该点的基线有 {len(rep.baseline)} 个阶段，候选有 {len(rep.candidate)} 个阶段。顶层两份 TTIR 各展示首个阶段。"
    src_type = (
        "采用二维块指针修复加载后的 MM 源码"
        if op == "mm"
        else (
            "导出基线使用的 Ascend 适配源码"
            if "ascend_source_sha256" in matrix
            else "与 H100 共用的冻结 Triton 源码"
        )
    )
    title, text = section.split("\n", 1)
    view.markdown(
        root / "report.md",
        [
            title,
            "",
            "## TTIR 配置与复现",
            "",
            f"**[按 shape 查全部基线、优化 TTIR 和计时记录](ttir/README.md)**。共 {len(records)} 个性能点，"
            f"对应 {len(groups)} 组文件。顶层代表为索引 {rep.index}，shape 为 {rep.shape}。{stage_note}",
            "",
            f"[original_triton.py](original_triton.py) 为{src_type}。"
            f"代表点的[基线 TTIR](baseline.ttir)与[优化 TTIR](optimized.ttir)均来自 910C 实验，"
            f"正式测量版本为 `{summary['variant']}`。",
            "",
            text.lstrip(),
        ],
    )
    return len(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify all links and reports without writing",
    )
    args = parser.parse_args()
    view = Output(args.check)
    matrix = read(ARCHIVE / "matrix.json")["operators"]
    summary = read(ARCHIVE / "audit_results/all_report_v1/summary.json")
    rows = read(ARCHIVE / "shape_results.json")
    sections = re.split(
        r"(?=^# )", (ASCEND / "all_report_910c.md").read_text(), flags=re.M
    )
    body = {s.split("\n", 1)[0][2:]: s.strip() for s in sections if s.startswith("# ")}
    assert set(SECTIONS) == set(matrix) == set(summary)
    n = grouped = 0
    for op, spec in SECTIONS.items():
        records = points(
            op, summary[op], [r for r in rows if r["op"] == op], matrix[op]["shapes"]
        )
        grouped += build(view, op, summary[op], matrix[op], records, body[spec.title])
        n += len(records)
    print(f"{len(SECTIONS)} operators, {n} shapes, {grouped} TTIR groups verified.")


if __name__ == "__main__":
    main()
