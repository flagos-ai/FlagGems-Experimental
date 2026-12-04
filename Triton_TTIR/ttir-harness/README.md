# TTIR Harness

[中文说明](README.zh-CN.md)

TTIR Harness runs a Triton kernel on an accelerator, freezes its Triton IR (TTIR) and evaluates edits to that IR on the same input shape. Each candidate is compared with its parent and with the original file baseline. A run produces `optimized.ttir` and a report linked to raw timings. A submitted Triton source port is published when it passes the case oracle. The report records whether it compiled to identical machine code.

## Install

Use Linux and Python 3.10 or later. From a checkout, install the CLI into the Python environment you want the device workers to use.

```sh
python -m pip install .
ttir-harness --help
```

The CLI and core CPU tests use the Python standard library. Device runs additionally need PyTorch, NumPy, Triton and a working accelerator toolchain in the same environment. On Ascend use a compatible `torch_npu` and Ascend-enabled Triton distribution. The original harness was exercised on Ascend 910C. The current CUDA protocol has been exercised on an NVIDIA H100 with Triton 3.7.0. Automated proposals use a configured Codex CLI by default. You can also use a custom proposer or submit TTIR directly.

## First run

The included [vector addition example](examples/vector_add.py) supplies the kernel, its launcher contract and an independent CPU reference. The shape below exercises a partial final tile. Run these commands from the checkout with an idle device visible to the process.

```sh
ttir-harness init --name vector-smoke --source examples/vector_add.py --shape 4097
ttir-harness finish --name vector-smoke --reason "Check baseline file replay"
ttir-harness replay --name vector-smoke --seed 1091
```

This smoke test needs no model credentials. `init` measures the source, exports `baseline.ttir` and checks that the file entry reproduces the source binary and outputs. `finish` measures the selected file again and writes `report.md`. To try edits automatically, start a separate session:

```sh
ttir-harness optimize --name vector-search --source examples/vector_add.py --shape 4097 --max-rounds 5
```

A new kernel can provide `build(shape, device, seed) -> Case` in the source, in an adjacent `<stem>_case.py`, or through `--case PATH`. The adapter declares ordered arguments (including constexpr values), grid, independent references, output tolerances, and any reset or padding checks. Set `repeat_safe=False` when repeated launches mutate inputs. If no adapter is supplied, the default agent can infer one and records its assumptions. Use `--kernel` for a file with multiple JIT entries. Run local source, cases and agent submissions from authors you trust: the device worker executes their Python code.

## Where files go

| Input or output | Location |
|---|---|
| Named run | `$TTIR_HARNESS_HOME/runs/<name>` |
| Personal knowledge and newly learned cases | `$TTIR_HARNESS_HOME/knowledge/` |
| Built-in guidance | Read-only Markdown distributed in the wheel |
| Custom paths | `--run /external/path` for a session, `--knowledge-dir /external/library` for a personal library |

Set `TTIR_HARNESS_HOME` to choose the data directory. The default is `$XDG_STATE_HOME/ttir-harness` or `~/.local/state/ttir-harness`. The same name resolves to the same session from different working directories. The CLI rejects output paths inside a harness checkout or its installed Python package. Use a fresh name for each experiment.

Within a run, `source_baseline.json` contains the original timing; `rounds/` contains candidate IR, diffs, checks and raw samples; `optimized.ttir` and `report.md` contain the final selection and rationale. A verified source port is written to `optimized_triton.py`. Reports contain source paths and device/environment information.

## Agent loop

- `context` exposes the parent TTIR, its hash, shape and measured feedback. After a stall it adds built-in rules, the personal library and prior observations from that run.
- `try --ttir candidate.ttir --method method.json` validates an edit and measures it in fresh device processes. The default requires two paired blocks to clear the gain floor and measured noise. `stalled --reason …` opens knowledge-assisted planning. Two consecutive unpromoted attempts also trigger it.
- `finish --reason …` independently rechecks the selected lineage and can fall back. `drive` resumes automated planning. Supply `--agent COMMAND [ARGS…]` last to use another proposer. The command receives context JSON on stdin and returns one JSON action on stdout.

For knowledge ablations, set `--knowledge-mode adaptive|off|always` at initialization. Set `TTIR_CODEX_MODEL` to request a specific model with the default proposer. Each automated turn saves its input context, response, wall time and round cap. The default proposer also saves its exact prompts and requested model.

For a multi-shape evaluation, declare the cases before running them, then run `ttir-harness summarize --manifest matrix.json`. Set `replay_seed` in the manifest to score one fresh measurement per case after selection. The JSON retains missing, failed and unfinished cases. The full-matrix geometric mean requires every declared case to have a comparable measurement. The [evaluation guide](docs/evaluation.md) includes a command-line replay of two published H100 LayerNorm cases and an ablation protocol.

The [design and protocol](DESIGN.md) describe the method file, timing policy and saved evidence. The [replay proposer](examples/replay_agent.py) can retry proposals from your own compatible external run; it remeasures them on the device.

## Development

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
# On a machine with an idle supported accelerator:
TTIR_RUN_DEVICE_TEST=1 python -m unittest discover -s tests -v
```

GitHub Actions builds a source distribution and wheel and exercises the installed CLI and CPU tests outside the checkout. Device tests create temporary sessions. For contributions, include a regression test for changes to state transitions, timing decisions or artifact layout.
