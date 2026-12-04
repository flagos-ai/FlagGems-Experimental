"""Use a guarded Ascend prefix sort per local tile and the published stable merge."""

from topk_r5_local.edits import sorted_prefix


def rewrite(op, index, shape, stage, ir, variant):
    assert op == "partial_topk" and variant == "guarded_prefix_v1"
    return ir if stage == 1 else sorted_prefix(ir, shape)


def candidate_grid(op, index, shape, stage, *, original_grid, variant):
    # Local selection produces all K entries for exactly one 1024-element tile.
    return original_grid
