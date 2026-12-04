# Unrolling short-trip-count inner loops

If an `scf.for` loop has a trip count that is statically known or bounded by a small constant (typically ≤ 8), consider fully unrolling it. On Ascend, loop control overhead and pipeline stalls from short loops can cost more than the register pressure of an unrolled body.

Confirm the trip count is truly static or can be proven constant from the frozen ABI and shape. The unrolled body must replicate all induction-variable uses exactly, including pointer increments and mask expressions; partial unrolling with a remainder tail is also valid if the full unroll exceeds reasonable register pressure. Preserve the original loop result if any value is used after the loop, and check that the unrolled sequence does not change aliasing or memory ordering. Record the `scf.for` count in `ir_before`/`ir_after`, whether the npubin changed, and paired device time against the immediate parent before retaining the change.
