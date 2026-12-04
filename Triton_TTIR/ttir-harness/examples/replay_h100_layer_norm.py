"""External proposer for one pinned, published H100 LayerNorm candidate."""

import json
from pathlib import Path
import sys
import tempfile

from ttir_harness.common import digest, save


def propose(ctx, archive):
    operator = archive / "H100/layer_norm"
    candidate = operator / "optimized.ttir"
    port = operator / "tmp/triton_steps/mixed.py"
    expected = {
        operator
        / "original_triton.py": "d2e4ec99aead9bb63073ee62a983a8107c91188648c04a68582d95ac8cb585bc",
        candidate: "6516d6ee0fce3d559cb288ab700f3000e9448f4756ef895a904ae434c166d9db",
        port: "e06d6447f9a708dfba39cfee086dacff52e1202ca658d55f758213700ab238dd",
    }
    if any(digest(path) != sha for path, sha in expected.items()):
        raise ValueError("archive differs from the pinned H100 LayerNorm artifacts")
    task = ctx["task"]
    if (
        task["source_hash"] != expected[operator / "original_triton.py"]
        or task["device"] != "cuda"
        or task["kernel"] != "_layer_norm_fwd_fused"
    ):
        raise ValueError("use the archived H100 LayerNorm source and its CUDA adapter")
    if ctx["rounds"]:
        return {"action": "finish", "reason": "One archived candidate evaluated"}
    dest = Path(tempfile.mkdtemp(prefix="archive-", dir=ctx["run"]))
    # The published source witness calls its JIT entry 'kernel'.
    (dest / "port.py").write_text(port.read_text() + "\n_layer_norm_fwd_fused = kernel\n")
    method = dest / "method.json"
    save(
        method,
        dict(
            name="Replay published H100 LayerNorm candidate",
            parent_sha256=ctx["parent_sha256"],
            hypothesis="The published shape-specific tile and unrolling reduce work for short rows.",
            mechanism="Cumulative archive edit including tile specialization, arithmetic and cache hints.",
            source_support="yes",
            source_explanation="The archive supplies a Triton source witness for this cumulative edit.",
            source_file="port.py",
        ),
    )
    return {"action": "submit", "ttir": str(candidate.resolve()), "method": str(method)}


if __name__ == "__main__":
    print(json.dumps(propose(json.load(sys.stdin), Path(sys.argv[1]).resolve())))
