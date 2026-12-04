# Carrying a lane offset through a loop

Look for an integer loop induction variable that is broadcast and added to a fixed lane range on every iteration. Consider initializing the vector from the actual lower bound and carrying it through the loop, incremented by the original step.

Check the integer width, overflow semantics, zero-trip behavior and every use of the old induction variable. Preserve the existing loop results, effect order and pointer masks. A longer-lived vector can increase register pressure. Compare the emitted code and paired device times with the current parent before retaining the change.
