# work/fe — feature-engineering ablation line

Purpose: invent features from the EDA (research/day-one-eda.md,
research/day-two-eda.md, research/v3-feature-plan.md) and test each one
against ONE fixed model so every delta is attributable to the feature.

SHARED HARNESS RULE (human directive, 2026-11-23): all experiments run
through work/cv/cv_harness.py — its loader, time-block folds, tail-OOT
and metrics are the single source of truth. This line EXTENDS that
module (new feature groups + named configs) instead of forking it.
The FE groups added to the harness: prod_stats, geo_nv (static);
te_past, author_regime, block_stats (dynamic, train-part statistics).
Configs: FE_F1_prod, FE_F1R_prod, FE_F1R_nv, FE_F1R_tepast,
FE_F1R_regime, FE_F1R_block, FE_F1R_tepast_regime (A == F1, B == F1R).

Protocol:
- Model: LightGBM v1d config inside the harness (never tuned here).
- A "win" is a CV mean improvement (5 time-block folds) with the
  tail-OOT and author-regime splits reported alongside.
- Every result is appended to work/cv/ablation_log.md. Winning feature
  sets get promoted to named F2/F3 configs in work/cv/cv_harness.py.

Run (from the Lenovo, inside the repo, ALWAYS detached):
    modal run --detach work/cv/modal_cv.py --tag FE_F1R_tepast
Fetch results:
    modal volume get sharechat-data /out-cv/cv_results_FE_F1R_tepast.json .
