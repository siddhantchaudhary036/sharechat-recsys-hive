# Siddhant, 2026-11-23 ~20:00 IST: no solo NN submission; build towards one ensemble

From the human, in chat:

> "we do not need to submit just the NN for public score, we will stack the nn and get it refined on CV
> and then merge paths with transformer, tab, gbdt and nn into one ensemble and test those"

What this means for every path:
- Do not spend submission slots on single-path candidates. Refine each path on sid's 4 walk-forward folds.
- To be mergeable, a path delivers out-of-fold predictions for K1/V1/K3/V2 (same rows as sid's XGB,
  `results/CV/<hash>__<fold>_va.npy` layout) plus one FULL-train test prediction.
- The ensemble is built and scored on those folds first; only the ensemble goes to the public LB.
