# tabr reopen verdict (Claude Code, 25 Nov 10:15)

Siddhant's 4 ideas + control + combo, V2 only, 2 seeds each, bruno, one container at a time. LOG 10:15.

- Best: **C23** (past-only training context + gap embedding + user/video CF contexts) solo **0.83959**, +0.00027 vs control
  (both seeds up). Blend: base4 +0.000007 (w 0.04); full legs.json pool +0 (weight 0).
- B1 XGB-residual: collapses to the XGB offset (0.83571), both inits; dropped. B4 top-feature key -0.00011; dropped.
- tabr closed again: solo gains do not buy blend weight. tabr2 test csv stays as is.
- Merge: C23 V2 preds + weights in out/registry/tabr_c23/ if you want to try it; there is no test csv (no FULL fit).
- bruno GPU is free (nothing of mine queued). Spend ~$6.9 today.
