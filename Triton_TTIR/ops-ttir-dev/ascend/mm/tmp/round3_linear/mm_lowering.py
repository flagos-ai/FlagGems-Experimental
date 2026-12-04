"""Archive actual parent/candidate Ascend ttadapter IR for each measured tile family."""

import json
import os

import native
from baselines import write
from freeze import HERE, digest, freeze

ROOT = HERE / "round3_linear/lowering"


def main():
    seen = set()
    for manifest in sorted(
        (HERE / "round3/results/block_loads_v2/main/mm").glob("*.json")
    ):
        rec = json.loads(manifest.read_text())
        (stage,) = rec["stages"]
        parent = stage["parent"]["ttir"]
        if parent in seen:
            continue
        seen.add(parent)
        folder = ROOT / f"mm-{rec['index']:02}"
        results = {}
        for label in ("parent", "candidate"):
            source = stage[label]
            ck = native.from_file(HERE / source["file"], stage["options"], stage["abi"])
            assert digest(ck.kernel) == source["npubin"]
            text = ck.asm["ttadapter"]
            freeze(folder / f"{label}.mlir", text)
            results[label] = dict(
                npubin=digest(ck.kernel),
                ttir=source["ttir"],
                ttadapter_sha256=digest(text),
                discrete=text.count("DiscreteMemAccess"),
                single_load=text.count("memref.load "),
                block_copy=text.count("memref.copy "),
                matmul=text.count("linalg.matmul"),
            )
        write(
            folder / "result.json",
            dict(
                index=rec["index"],
                shape=rec["shape"],
                device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                records=results,
            ),
        )
    assert len(seen) == 3


if __name__ == "__main__":
    native.init()
    main()
