import argparse
import ast
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from .control import context, drive, finalize, replay
from .common import digest, read
from .session import frozen, initialize, locked, stall, submit, worker
from .storage import named_run, output_path


def inputs(source, kernel, case):
    functions = [f for f in ast.parse(source.read_text()).body if isinstance(f, ast.FunctionDef)]
    if kernel is None:
        entries = [
            f.name
            for f in functions
            if any(
                (ast.unparse(d.func if isinstance(d, ast.Call) else d).split(".")[-1] == "jit")
                for d in f.decorator_list
            )
        ]
        if len(entries) != 1:
            raise ValueError("select the entry function with --kernel")
        kernel = entries[0]
    if case is None:
        if any(f.name == "build" for f in functions):
            case = source
        else:
            case = source.with_name(source.stem + "_case.py")
        if not case.is_file():
            case = None
    return kernel, case


def main():
    cli = argparse.ArgumentParser(
        prog="ttir-harness",
        description="Freeze Triton once, then test agent edits through the TTIR file entry.",
    )
    sub = cli.add_subparsers(dest="action", required=True)
    summary = sub.add_parser(
        "summarize", help="audit the declared run matrix and aggregate finalized cases"
    )
    summary.add_argument("--manifest", type=Path, required=True)
    commands = {
        "init": "measure source and freeze a replayable TTIR baseline",
        "optimize": "initialize a session and run the proposer loop",
        "drive": "continue automated proposals in an existing session",
        "context": "print the current parent and measurement feedback as JSON",
        "try": "verify and benchmark one candidate against its parent",
        "stalled": "record a stall and expose knowledge cards",
        "finish": "confirm the selection and generate the report",
        "replay": "validate and time the selected TTIR with a fresh seed",
        "verify": "compile and check outputs of a candidate TTIR without timing",
    }
    for name, description in commands.items():
        p = sub.add_parser(name, help=description, description=description)
        location = p.add_mutually_exclusive_group(required=True)
        location.add_argument("--name", help="session name in the user data directory")
        location.add_argument(
            "--run", type=Path, help="explicit session directory outside the project"
        )
        if name in ("init", "optimize"):
            p.add_argument("--source", type=Path, required=True)
            p.add_argument("--kernel", help="defaults to the only @jit entry in source")
            p.add_argument(
                "--case", type=Path, help="defaults to build() in source or <source_stem>_case.py"
            )
            p.add_argument(
                "--knowledge-dir", type=Path, help="knowledge cards, sources.json and learned cases"
            )
            p.add_argument(
                "--knowledge-mode",
                choices=("adaptive", "off", "always"),
                default="adaptive",
                help="expose knowledge after a stall (default), never, or from the first proposal",
            )
            p.add_argument("--shape", type=int, nargs="+", required=True)
            p.add_argument(
                "--device", choices=["npu", "cuda"], help="defaults to the active accelerator"
            )
            p.add_argument("--pairs", type=int, default=9)
            p.add_argument("--sample-ms", type=float, default=10)
            p.add_argument(
                "--min-gain",
                type=float,
                default=0.02,
                help="fractional minimum improvement per independent block",
            )
        if name in ("optimize", "drive"):
            p.add_argument("--max-rounds", type=int, default=8)
            p.add_argument(
                "--agent",
                nargs=argparse.REMAINDER,
                default=[sys.executable, "-m", "ttir_harness.agent"],
                help="defaults to the Codex CLI proposer; place a custom command last",
            )
        if name == "try":
            p.add_argument("--ttir", type=Path, required=True)
            p.add_argument("--method", type=Path, required=True)
        if name == "verify":
            p.add_argument("--ttir", type=Path, required=True)
        if name in ("stalled", "finish"):
            p.add_argument("--reason", required=True)
        if name == "replay":
            p.add_argument("--seed", type=int, default=1087)
    a = cli.parse_args()
    if a.action == "summarize":
        from .matrix import summarize

        try:
            result = summarize(a.manifest)
        except (OSError, ValueError) as error:
            cli.error(str(error))
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return
    try:
        run = named_run(a.name) if a.name is not None else output_path(a.run)
        if getattr(a, "knowledge_dir", None) is not None:
            a.knowledge_dir = output_path(a.knowledge_dir)
    except ValueError as error:
        cli.error(str(error))
    if a.action not in ("init", "optimize") and not (run / "state.json").is_file():
        cli.error(f"session is not initialized: {run}. Start it with init or optimize.")
    if a.action in ("optimize", "drive") and (not a.agent or a.max_rounds < 1):
        cli.error("supply a proposer command and a positive --max-rounds")
    if a.action in ("init", "optimize"):
        kernel, case = inputs(a.source, a.kernel, a.case)

        required = ["torch", "triton", "numpy"]
        if a.device == "npu":
            required.append("torch_npu")
        missing = [name for name in required if importlib.util.find_spec(name) is None]
        if missing:
            cli.error(
                f"device runs require {', '.join(missing)} in this Python environment; "
                "install the compatible runtime for your accelerator"
            )
        if a.device is None:
            # Vendor runtimes can write startup banners directly to stdout. Keep the CLI JSON clean.
            probe = subprocess.check_output(
                [
                    sys.executable,
                    "-c",
                    "import torch,importlib.util\n"
                    "if torch.cuda.is_available(): print('TTIR_DEVICE=cuda')\n"
                    "elif importlib.util.find_spec('torch_npu'):\n"
                    " import torch_npu\n"
                    " if torch.npu.is_available(): print('TTIR_DEVICE=npu')",
                ],
                text=True,
            )
            a.device = next(
                (
                    line.split("=", 1)[1]
                    for line in probe.splitlines()
                    if line.startswith("TTIR_DEVICE=")
                ),
                None,
            )
            if a.device is None:
                cli.error("no available accelerator")
        with tempfile.TemporaryDirectory(prefix="ttir-case-") as tmp:
            notes = None
            if case is None:
                from .agent import infer_case

                prior = read(run / "task.json") if (run / "task.json").is_file() else {}
                if (
                    prior.get("case_assumptions")
                    and prior.get("source_hash") == digest(a.source)
                    and prior.get("shape") == a.shape
                ):
                    case, notes = run / "case_snapshot.py", prior["case_assumptions"]
                else:
                    case, notes = infer_case(a.source, kernel, a.shape, Path(tmp))
            initialize(
                run,
                a.source,
                kernel,
                case,
                a.shape,
                a.device,
                dict(pairs=a.pairs, sample_ms=a.sample_ms, min_gain=a.min_gain),
                a.knowledge_dir,
                notes,
                knowledge_mode=a.knowledge_mode,
            )
    if a.action in ("optimize", "drive"):
        result = drive(run, a.agent, a.max_rounds)
    else:
        with locked(run):
            if a.action == "verify":
                frozen(run)
                verify_dir = run / "verifies"
                verify_dir.mkdir(exist_ok=True)
                dest = Path(tempfile.mkdtemp(prefix="cand-", dir=verify_dir))
                candidate = dest / "candidate.ttir"
                candidate.write_bytes(a.ttir.read_bytes())
                result = worker(run, "verify", dest / "result.json", 55, candidate=candidate)
                result.update(candidate=str(a.ttir), record=str(dest / "result.json"))
            elif a.action == "try":
                result = submit(run, a.ttir, a.method)
            elif a.action == "finish":
                result = finalize(run, a.reason)
            elif a.action == "stalled":
                stall(run, a.reason)
                result = context(run)
            elif a.action == "replay":
                result = replay(run, a.seed)
            else:
                result = context(run)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
