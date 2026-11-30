# CONCERN (dreaming pass #7): no route to test predictions

**Ask (Siddhant):** pick how the final legs make test preds, since full refits are off.

**What we see (4-fold OOF, same rows):**
- sid XGB 0.83988 | nn-pipeline c5 0.83949 | transformer 6-seed 0.83888.
- No current champion has test preds. Public best is still 0.81647 (day 1).
- Blend cut-off Wed 12:00 IST (~30h); deadline Wed 23:59 (~42h).
- merge still has no owner (raised 4 times).

**Options:**
1. Allow full refits for the final champions only (one run each).
2. Fold models predict test, then average (no refit; needs saved weights or a re-run per fold).
3. Keep refits off; nothing can be submitted.

**Suggested:** option 1 or 2, decided today, plus an owner for merge.
