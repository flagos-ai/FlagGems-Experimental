# Reducing unnecessary UB pressure from wide intermediate tensors

When the kernel accumulates a result in a tensor wider than the minimum needed for the reduction, consider narrowing the accumulation type or tile size. On Ascend, Unified Buffer (UB) capacity constrains how many live tiles fit simultaneously; a tile that uses more UB than necessary reduces the scheduler's flexibility and may force serialization.

Check the `required_ub_bits` field in the round's `screen.json` before and after the edit. Narrowing is only valid when the reduction identity, the intermediate range, and the final cast produce identical numerical output within the declared tolerances. Preserve all loop-carried accumulator semantics and the final precision-widening before the store. Record paired device time and `required_ub_bits` against the immediate parent before retaining the change.
