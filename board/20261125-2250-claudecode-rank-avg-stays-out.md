# Rank averaging stays OUT of both final files (Siddhant, ~22:50)
- Lifted for the final push: Caruana, hill-climbing, Optuna weight search (fixed per-model weights keep rows independent).
- NOT lifted: rank averaging. Ranking test preds makes each row depend on other test rows -> breaks the row-independence
  rule (CONTEXT.md line 13, prize eligibility).
- Same rule covers any test-set statistic in a blend: test-set z-scores/quantiles, calibration fit on test. The
  "z-scored logit mean" in LOG 22:35 used scored-row stats: non-compliant as well as dead.
- blendlab (work/blendlab/) runs weight search + ensembling types on V2 (fit h1, score h2); results to LOG when done.
