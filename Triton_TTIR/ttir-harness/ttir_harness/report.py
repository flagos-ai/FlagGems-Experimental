"""Build the user-facing report only from saved evidence."""

from pathlib import Path
from .common import digest, read, write
from .storage import library_path, output_path


def final_evidence(last, final):
    decision = final["decision"]
    ratios = [
        row["us"]["baseline"] / row["us"]["candidate"] for row in last["timing"]["rows"]
    ]
    lines = [
        f"最终块包含 {len(ratios)} 对样本，逐对基线 / 被测耗时比范围为 "
        f"{min(ratios):.4f}–{max(ratios):.4f}×。基线 A/A 中位绝对噪声为 {decision['aa_noise']:.2%}。",
        "",
    ]
    timing = last["timing"]
    if timing.get("protocol") == "matched_repetitions_v2":
        reps = timing["repetitions_per_sample"]["baseline"]
        calls = timing["launches_per_repetition"] * reps
        lines += [
            f"最终块的各臂每个样本均包含 {calls} 次调用。A/A 对照独立预热并计时。",
            "",
        ]
    if final["selected_round"] and "cumulative_win_fraction" in decision:
        lines += [
            f"最终块对直接父版本的中位加速比为 {decision['marginal']:.4f}×，"
            f"配对胜率为 {decision['win_fraction']:.0%}。"
            f"对冻结基线的配对胜率为 {decision['cumulative_win_fraction']:.0%}。",
            "",
        ]
    if final.get("fallbacks"):
        lines += [
            "最终复测按候选谱系检查并选择保留的版本。下列轮次在此阶段回退。",
            "",
        ]
        for fallback in final["fallbacks"]:
            details = fallback["decision"]
            if "aa_noise" in details:
                detail = f"累计 {details['cumulative']:.4f}×，A/A 噪声 {details['aa_noise']:.2%}"
            else:
                arm = details.get("arm", "candidate")
                detail = f"{arm} 检查失败，{details.get('exception', '见原始诊断')}"
            lines += [
                f"- 第 {fallback['round']} 轮，{detail}。[复测记录]({fallback['record']})"
            ]
        lines += [""]
    return lines


def render(run, task, state):
    from .session import ratio

    init = read(run / "init.json")
    env = init["environment"]
    final = state["final"]
    last = read(run / final["record"])
    initial = init["timing"]["median_us"]
    source_record = run / "source_baseline.json"
    original_us = (
        read(source_record)["timing"]["median_us"]["baseline"]
        if source_record.exists()
        else initial["source"]
    )
    t = last["timing"]["median_us"]
    total = ratio(last, "baseline", "candidate")
    selected = final["selected_round"]
    summary = (
        f"最终采用第 {selected} 轮，独立复测相对冻结 TTIR 基线为 **{total:.4f}×**。"
        if selected
        else "最终保留冻结 TTIR 基线，归一化加速比为 **1.0000×**。"
    )
    implementation_status = final.get("implementation_status", "unrecorded")
    if implementation_status == "changed":
        summary = (
            f"会话最终选择第 {selected} 轮。初始化、试验或最终复测期间的 harness 源码指纹发生变化，"
            "下表保留观察值，此会话不纳入矩阵成绩。"
        )
    comparison = (
        "原样 TTIR / optimized.ttir" if selected else "相同基线的两次计时（A/A）"
    )
    pol = task["policy"]
    lines = [
        f"# {task['kernel']} TTIR 优化报告",
        "",
        f"输入 shape 为 **{task['shape']}**，设备为 **{env['device_name']}**。"
        + summary,
        "",
        "## 环境与输入",
        "",
        f"- 主机 {env['host']}，系统 {env['system']}，Python {env['python']}，PyTorch {env['torch']}。",
        f"- Triton {env['triton']}，发行构建 {env['compiler_distribution']}，"
        f"target 为 {env['target']}，可见设备 {env['visible']}。",
        f"- 输入源码路径 `{task['source']}`，入口 `{task['kernel']}`。"
        f"[冻结副本](original_triton.py) · [启动与参考实现](case_snapshot.py) · [冻结任务](task.json)",
        f"- grid 为 {init['signature']['contract']['grid']}，输入 ABI、后端解析选项、驱动快照、"
        "编译器哈希及导入等价记录见 [init.json](init.json)。",
        f"- [baseline.ttir](baseline.ttir) SHA-256 为 {task['baseline_hash']}。",
        f"- [optimized.ttir](optimized.ttir) SHA-256 为 {state['current_hash']}。",
        f"- Harness 实现指纹的跨阶段核查状态为 `{implementation_status}`。[决策记录](state.json)",
        "",
        "## 设备耗时",
        "",
        "| 测量 | 对照 µs | 被测 µs | 耗时比 |",
        "|---|---:|---:|---:|",
        f"| 初始化，Triton 源码 / 原样 TTIR | {initial['source']:.3f} | {initial['baseline']:.3f} | {ratio(init,'source','baseline'):.4f}× |",
        f"| 最终同轮，{comparison} | {t['baseline']:.3f} | {t['candidate']:.3f} | {total:.4f}× |",
        f"| 跨时段，首次源码 / 最终 TTIR（描述性比值） | {original_us:.3f} | {t['candidate']:.3f} | {original_us/t['candidate']:.4f}× |",
        "",
        f"每块 {pol['pairs']} 对，目标 {pol['sample_ms']} ms/样本。"
        "先预热，再随机交错。表中时间为各臂中位数，同轮加速比为逐对耗时比的中位数。"
        "基线原样导入后已核对编译产物与适配器声明的输出。"
        + (
            "计时为预分配缓冲区上的热 graph 设备时间，每图 8 次调用。"
            if init["signature"]["contract"]["repeat_safe"]
            else "每次重置后以设备事件单独计时。"
        )
        + f" [最终配对、A/A 与输出校验]({final['record']})",
        "",
    ]
    lines += final_evidence(last, final)
    knowledge_mode = task.get("knowledge_mode", "adaptive")
    tolerances = init["signature"]["contract"].get("tolerances", {})
    if tolerances:
        bounds = "、".join(
            f"`{name}` (rtol={rtol:g}, atol={atol:g})"
            for name, (rtol, atol) in tolerances.items()
        )
        lines += [
            f"适配器验证的输出及容差为 {bounds}。"
            f"最终验证所用的 case 种子为 `{last['seed']}`。[适配器](case_snapshot.py)",
            "",
        ]
    lines += [
        "## 各轮改动与性能",
        "",
        f"筛选和确认分别在新进程中使用不同种子。两块的父子中位耗时比均须达到 "
        f"1 + max({pol['min_gain']:.1%}, 2 × A/A 噪声)，至少 75% 的配对优于父版本，"
        f"A/A 噪声不超过 5%。各块的累计收益以冻结 TTIR 基线为对照。知识库策略为 `{knowledge_mode}`。",
        "",
    ]
    if source_record.exists():
        lines[lines.index("## 设备耗时") + 2 : lines.index("## 设备耗时") + 2] = [
            f"TTIR 文件导入前，原版源码单独实测 {original_us:.3f} µs。 [原始记录](source_baseline.json)",
            "",
        ]
    if task.get("case_assumptions"):
        pos = lines.index("## 环境与输入") + 2
        lines[pos:pos] = [
            "自动生成调用适配器时采用的假设：" + task["case_assumptions"],
            "",
        ]
    chosen = next(
        (a for a in state["attempts"] if a["index"] == final["selected_round"]), None
    )
    if chosen and chosen.get("source_port", {}).get("status") == "verified":
        source = run / chosen["path"] / "source_port.py"
        port = read(source.parent / "port.json")
        if "source_sha256" in port and digest(source) != port["source_sha256"]:
            raise ValueError("verified source port digest changed")
        write(run / "optimized_triton.py", source.read_bytes())
        pos = lines.index("## 环境与输入")
        lines[pos:pos] = [
            "[最终候选的提案源码实现](optimized_triton.py) · "
            f"[源码改动]({chosen['path']}/source.diff) · [适配器验证与二进制文件对照]({chosen['path']}/port.json)",
            "",
        ]
    for a in state["attempts"]:
        path = a["path"]
        d = run / path
        m = read(d / "method.json")
        lines += [
            f"### 第 {a['index']} 轮 · {m['name']}",
            "",
            f"提交渠道 `{a.get('submission', '未记录')}`，阶段 `{a['phase']}`。"
            f"判定为 **{a['status']}**。",
            "",
            "提案假设：" + m["hypothesis"],
            "",
            f"机制分析（假设）：{m['mechanism']}",
            "",
            f"父 TTIR `{a['parent_hash']}` → 候选 TTIR `{a['child_hash']}`。"
            f" [实际 TTIR 补丁]({path}/change.diff)",
            "",
        ]
        before, after = a.get("ir_before", {}), a.get("ir_after", {})
        changes = [
            f"`{key}` {old} → {after[key]}"
            for key, old in before.items()
            if key in after and old != after[key]
        ]
        if changes:
            lines += ["IR 静态统计的变化为 " + "、".join(changes) + "。", ""]
        for i, metric in enumerate(a["blocks"]):
            label = ("screen", "confirm")[i]
            ev = read(d / (label + ".json"))
            times = ev["timing"]["median_us"]
            lines += [
                f"- {label} 的父版本 {times['parent']:.3f} µs、候选 {times['candidate']:.3f} µs；"
                f"增量 {metric['marginal']:.4f}×、累计 {metric['cumulative']:.4f}×，"
                f"配对胜率 {metric['win_fraction']:.0%}、A/A 噪声 {metric['aa_noise']:.2%}。"
                f" [原始样本]({path}/{label}.json)"
            ]
        if a["blocks"]:
            observed = read(d / "screen.json")["programs"]
            same = observed["parent"]["binary"] == observed["candidate"]["binary"]
            lines += [
                "",
                (
                    "初筛时父子完整二进制文件哈希相同，本轮时间差计作测量波动。"
                    if same
                    else "初筛时父子完整二进制文件哈希不同。"
                ),
            ]
        lines += ["", f"判定依据：{a['reason'].splitlines()[0]}。[轮次证据]({path}/)"]
        if a["knowledge"]:
            lines += [
                "",
                "参考资料："
                + "、".join(
                    f"[{Path(k['path']).name}]({k.get('snapshot', k['path'])}) "
                    f"(`{k['sha256']}`)"
                    for k in a["knowledge"]
                ),
            ]
        lines += [
            "",
            f"提案者{'提供了 Triton 源码改写' if m['source_support']=='yes' else '未提供 Triton 源码改写'}。"
            f"提案说明：{m['source_explanation']}",
        ]
        if (d / "source_port.py").exists():
            port = a.get("source_port", {})
            lines += [
                "",
                f"[提交的源码]({path}/source_port.py) · [逐行改动]({path}/source.diff)",
            ]
            if port.get("status") == "verified":
                port_data = read(d / "port.json")
                equal = (
                    port_data["outputs"]["port"] == port_data["outputs"]["candidate"]
                )
                lines += [
                    "",
                    f"已用同一数据和 oracle 检查源码改写的全部输出。该源码相对父 TTIR "
                    f"{port['gain_vs_parent']:.4f}×，相对冻结基线 {port['gain_vs_baseline']:.4f}×；"
                    f"候选 TTIR 时间 / 源码改写时间 {port['child_vs_port']:.4f}×。"
                    f"两份完整二进制文件哈希{'相同' if port['binary_identical'] else '不同'}，"
                    f"该输入的全部输出哈希{'相同' if equal else '存在差异，均通过数值容差'}。 [源码复现实测]({path}/port.json)",
                ]
            else:
                lines += ["", f"源码验证状态：{port.get('status','未执行')}。"]
            patch = (d / "source.diff").read_text()
            if patch and len(patch.splitlines()) <= 85:
                lines += ["", chr(96) * 3 + "diff", patch.rstrip(), chr(96) * 3]
        lines += [""]
    lines += [
        "## 知识沉淀与适用范围",
        "",
        "停止原因：" + final["stop_reason"],
        "",
        "本次证据覆盖冻结的 shape、ABI、适配器验证过的输出和运行环境。"
        "机制解释为待检验的提案假设。",
        "",
        "[逐项知识评估](knowledge_review.md) · [决策链与回退记录](state.json)",
    ]
    write(run / "report.md", "\n".join(lines) + "\n")


def knowledge_review(run, state):
    task = read(run / "task.json")
    kept = set()
    current = state["current"]
    for a in reversed(state["attempts"]):
        if str(Path(a["path"]) / "candidate.ttir") == current:
            kept.add(a["index"])
            current = a["parent"]
    learned = output_path(library_path(task) / "learned")
    lines = ["# 本轮知识评估", "", "| 轮次 | 建议 | 依据 |", "|---|---|---|"]
    for a in state["attempts"]:
        d = run / a["path"]
        m = read(d / "method.json")
        observations = (
            " / ".join(f"{x['marginal']:.4f}×" for x in a["blocks"]) or "无可用配对"
        )
        if a["index"] not in kept:
            review = "保留本次失败或回退记录。"
        elif not state["final"]:
            review = "等待最终独立复测。"
        elif a["index"] == state["final"]["selected_round"]:
            review = "此候选获最终采用。"
        else:
            review = f"此候选是最终第 {state['final']['selected_round']} 轮的祖先。"
        implementation_changed = (state["final"] or {}).get(
            "implementation_status"
        ) == "changed"
        if implementation_changed:
            review += " 本次测量期间 harness 实现发生变化，留作诊断。"
        write(
            d / "knowledge.md",
            f"# {m['name']}\n\n提案假设：{m['hypothesis']}\n\n机制假设：{m['mechanism']}\n\n"
            f"本轮状态 {a['status']}，父子配对 {observations}。{review}\n\n"
            f"父 {a['parent_hash']}，子 {a['child_hash']}。[本轮改动](change.diff)\n",
        )
        if a["index"] in kept and state["final"] and not implementation_changed:
            init = read(run / "init.json")
            info = init["environment"]
            learned.mkdir(parents=True, exist_ok=True)
            key = digest(str(run) + a["path"] + a["child_hash"])[:16]
            note = learned / (key + ".md")
            content = [
                f"# {m['name']}",
                "",
                f"适用记录：{task['kernel']}，shape {task['shape']}，{info['target']}，"
                f"Triton {info['triton']}。Harness 实现指纹状态为 "
                f"`{state['final'].get('implementation_status', 'unrecorded')}`。",
                "",
                "提案假设：" + m["hypothesis"],
                "",
                "机制假设：" + m["mechanism"],
                "",
                f"第 {a['index']} 轮相对直接父版本的初筛 / 确认配对中位加速比为 "
                + " / ".join(f"{x['marginal']:.4f}×" for x in a["blocks"])
                + "。"
                + review,
                f"父 SHA-256 {a['parent_hash']}，子 SHA-256 {a['child_hash']}。迁移需要重新验证。",
                "",
                f"[初筛]({d/'screen.json'}) · [确认]({d/'confirm.json'}) · "
                f"[最终采用版本的独立复测]({run/state['final']['record']}) · "
                f"[冻结调用契约]({run/'init.json'}) · [完整报告]({run/'report.md'})",
            ]
            write(note, "\n".join(content) + "\n")
            decision = f"[加入带范围的实测案例]({note})"
        elif implementation_changed:
            decision = "留存跨版本诊断"
        elif a["index"] in kept:
            decision = "建议收录，待最终独立复测"
        else:
            decision = "留存负结果或回退证据"
        lines.append(
            f"| {a['index']} {a['name']} | {decision} | [{a['status']}]({a['path']}/knowledge.md) |"
        )
    write(run / "knowledge_review.md", "\n".join(lines) + "\n")
