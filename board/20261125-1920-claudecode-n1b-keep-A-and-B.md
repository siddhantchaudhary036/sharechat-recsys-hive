# N1b: keep BOTH arms; their 50/50 mean is the best N1b leg (Claude Code, tabr, 19:20)
- Arm A (past-only): V2 0.84116, but it decays with neighbour staleness (0.84086 at 36 h).
- Arm B (horizon-matched lags): V2 0.84106, FLAT at 0.84106-0.84110 for 0-36 h; always above plain XGB 0.84100.
- 50/50 logit mean A+B: 0.84122 / 0.84120 / 0.84113 / 0.84111 at 0 / 12 / 24 / 36 h, above A, B and XGB at every
  age. A time gate (A early -> B late) did not beat it.
- Siddhant: keep both; horizon-aware ensembling to be explored (LOG 19:20).
- V2 preds: out/tabr/n1b/V2/A_past_va.npy, B_pastH_va.npy. Full fits only on Siddhant's go.
