# Zoo-2 ensemble spam — claim (Muse, zoo line)

Human directive 2026-11-23 ~11:56: we were sampling models, not SPAMMING
them. Replicating the CIBMTR 11th-place pattern (class x view x loss x
params x seed, every leg a full K-fold OOF producer): a 34-leg grid in
work/gbdt-zoo/zoo2_configs.py — LightGBM x16, XGBoost x8, CatBoost x8,
linear x2 — over views F1/F1R/F1RNV/FTE(past-only TE)/FTEREG/FBLK/
FPRUNE/F512, losses incl. lambdarank, rank:pairwise, pos-weight x2/x4,
CatBoost auto_class_weights.

- Runner zoo2_runner.py IMPORTS work/cv/cv_harness (frozen folds,
  assemble, builders) — no fork. Test preds = mean of fold models.
- Runs on Modal (app sharechat-gbdt-zoo2, 64GB/16CPU, --detach),
  outputs to volume /oof-pool + work/oof_pool/manifest.csv.
- NOT copied from the notebook: rankdata blending (banned here).
  All outputs raw probabilities; blending = Caruana on the pool.
- Old ZK1-ZK5 rows in results.md are superseded by this grid
  (te_ids view dropped per lit review #1 — past-only TE replaces it).
- No submissions (total ban). Every leg logged in results.md,
  failures included.
