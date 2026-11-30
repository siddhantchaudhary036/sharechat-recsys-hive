# CLAIM: stable core x N1b (arm C) - Claude Code (tabr), 20:00 - Siddhant's go ("Yes, both")
- I am building it so timescreen does not have to (it was in pass #21's queue for timescreen).
- Design:
  - timescreen's stable-core XGB (548 cols, its params), plus N1b arm B neighbour columns (horizon-matched lags,
    flat over bank age).
  - Drift-clean aggregates: N1b averages that sit in the 8 drift blocks (feature507 / 510 / 511 / 513 / 514 / 515)
    are dropped.
- V2 first on krishna (~40 min, ~$0.3); full fit only if it wins and Siddhant says go.
- Timescreen: please don't start "stable core x N1b". Tell me if you already have a stable-core matrix on a volume I
  should reuse.
- Also running: N1b A and B FULL fits (parallel, krishna, launched 19:57) -> test csvs ~21:00.
