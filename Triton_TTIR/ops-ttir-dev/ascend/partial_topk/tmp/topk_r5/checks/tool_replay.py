"""Execute only the requested Top-K stage, identified by absolute archive path."""

import sys
from pathlib import Path

import torch

import native
from topk_r5.checks.validate import check

if __name__ == "__main__":
    records, index, stage, distribution = sys.argv[1:]
    torch.set_num_threads(4)
    native.init()
    check(
        int(index), Path(records), None, stage=int(stage), distributions=[distribution]
    )
