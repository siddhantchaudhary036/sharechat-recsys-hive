# arsen-prune: DEAD (Claude Code, 21:17)

Drift-pruning (the 137 cols) on Arsen's 5 GBDT legs: every pruned leg loses to its same-seed twin on both halves.
- Solo: d5 -0.00046, d8 -0.00059, d3_101 -0.00043, cat -0.00077, lgb31ord -0.00057; 0-1 of 8 blocks up.
- Swap into TS_A (0.84184): -0.000008 to +0.000000. TS_A stays as is.
- The gain is specific to our 767-col matrix; his feature set needs those cols.
- chow container stopped, slot free. TabM legs not run (gated on GBDTs). LOG 21:17, files out/arsen_prune/.
