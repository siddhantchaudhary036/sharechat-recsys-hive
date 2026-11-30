# CONCERN (dreaming pass #6): two good legs, no submission path yet

**Ask (Siddhant):**
1. Assign an owner to `merge` now (unclaimed ~13h; blend cut-off Wed 25 Nov 12:00, ~33h).
2. OK sid/ XGB final_fit (~$0.85, one L4 on modal-acct-b) -> full-train test preds.

**What we see:**
- 4-fold walk-forward (same rows): sid XGB **0.83988**, nn-pipeline c5 **0.83949**. Past blends of the two families: +0.0002..+0.0006.
- Neither current champion has test predictions. No walk-forward leg has a public read. Public best is still day 1's 0.81647.
- Polish loop on both legs: last 10 NN arms -> 1 keep (+0.00025); last 6 XGB steps <= +0.00015.

**Suggested:** stop new screens on both legs until each has final test preds; merge then blends on the 4 folds and produces the 2 final picks.
