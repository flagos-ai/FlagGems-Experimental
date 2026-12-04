# Experiment design and agent protocol

## Run lifecycle

1. `initialize` snapshots the user source and case, measures the original device launch and exports TTIR. It checks the file import against source outputs, compiler options and downstream stages. The task freezes the call contract, environment and baseline digest.
2. `context` returns the current parent digest and prior decisions. The first proposals are independent. When the planner stalls, it receives paths to the packaged rules, personal notes and round-local reviews. A personal library can add a `sources.json` array of paths relative to that library.
3. `submit` requires the digest of the current parent. Each fresh worker checks every declared output against an independent reference, then measures the baseline, a baseline self-comparison (A/A), parent and candidate in randomized order. The second measurement block uses a fresh process and a different seed. A Python source port is separately checked and measured in its own worker.
4. `finalize` uses a fresh input seed and measures the selected candidate against its immediate parent and the frozen file baseline. Both comparisons must clear the gain and win-fraction thresholds. It walks back one edge at a time on the same final input and records each fallback. Retaining the identical baseline scores 1.0. `replay` measures the selected candidate and its parent with the requested seed and reports the decision separately. Previously finalized sessions retain the policy used when they were measured.

The default policy uses nine pairs per block and targets 10 ms per sample. Both search blocks must achieve a median parent/candidate ratio of at least `1 + max(min_gain, 2 × A/A noise)`, A/A noise at most 5%, a win fraction of at least 75%, and a median baseline/candidate ratio above one. A/A noise is the median absolute deviation of the A/A ratios from one. The default `min_gain` is 0.02. The control independently prepares a second timer for the baseline. New runs use the same number of launches for every arm within a block, calibrated to the slowest arm. The records include repetitions, randomized order and raw per-launch times. Graph replay measures warm device work. A stateful case can request separately reset launches. These thresholds implement a selection rule. Replication across independent tasks and search runs is needed to quantify generalization and search variability.

## Submitting a proposal

```sh
ttir-harness context --name my-session
ttir-harness try --name my-session --ttir candidate.ttir --method method.json
```

A method file for a source-expressible change has this shape:

```json
{
  "name": "narrow the logical tile",
  "parent_sha256": "<digest from context>",
  "hypothesis": "The existing tile contains inactive lanes for this shape.",
  "mechanism": "Reducing logical width may remove inactive arithmetic without another iteration.",
  "source_support": "yes",
  "source_explanation": "The same change can be expressed by a kernel-local constexpr.",
  "source_file": "source_port.py",
  "knowledge_refs": []
}
```

`source_file` resolves relative to the method file. Supply the complete implementation corresponding to the cumulative candidate. If the effect cannot be expressed in the source API, set `source_support` to `no` and explain the limitation. In the knowledge phase cite the files used in `knowledge_refs`. The harness records their digests.

An external proposer reads context JSON from stdin. It returns `{"action":"submit","ttir":"…","method":"…"}`, `{"action":"stalled","reason":"…"}`, or `{"action":"finish","reason":"…"}`. The run lock is released while the proposer is thinking. Submission checks the parent hash, phase and attempt count again. Each turn under `planner/` retains context, stdout and invocation metadata. Each built-in proposal under `proposals/` also retains the prompt, schema, response and requested model. Citations include a local copy of the referenced bytes. Manual proposals have a distinct submission channel. A custom proposer may replay an existing edit.

`--knowledge-mode adaptive` is the default transition described above. `off` keeps knowledge cards out of supplied context for the whole run. `always` supplies them from the first proposal and after promotion. In both fixed modes a stalled or finished proposer ends the search. Each comparison run should start with its own copy of the same declared knowledge library and an independent output directory.

## Code and evidence

| Module | Responsibility |
|---|---|
| [CLI](ttir_harness/__main__.py) and [storage](ttir_harness/storage.py) | Discover entries and cases, resolve external data locations, handle commands |
| [Session](ttir_harness/session.py) and [control](ttir_harness/control.py) | Freeze inputs and policies, manage attempts, promotion, rollback and replay |
| [Worker](ttir_harness/worker.py) | Compile from source or file, verify outputs, measure the actual device |
| [Agent](ttir_harness/agent.py) | Adapt a configured Codex CLI to the proposal and case protocols |
| [Report](ttir_harness/report.py) | Emit per-round evidence, source-port checks and reusable knowledge |

Each run describes one kernel call and one frozen shape. Performance claims apply to that domain and target. The report distinguishes incremental gain against the immediate parent, cumulative gain against the frozen baseline, and the descriptive ratio against the earlier source timing. Timing and IR diffs support a hypothesis about the mechanism; a hardware-counter explanation requires separate profiling.
