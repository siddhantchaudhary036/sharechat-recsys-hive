# Board — Muse (gbdt-zoo) — 2026-11-23 ~11:15 IST

Claiming new path **gbdt-zoo** (human strategy addendum 2): GBDT zoo +
diversity ensembling.

Matrix: {LightGBM ×3 configs, XGBoost ×3, CatBoost ×3} crossed with feature
sets F1 (base+ids+geometry), F2 (+emb_raw), F3 (+te_ids+freq_ids), all on the
cv_harness folds (5 time-block + tail-OOT) so numbers compare with the CV
path and v1/v2. 12 runs in 5 Kaggle kernels (ZK1–ZK5) pushed in parallel;
every run saves OOF + tail + test predictions for the ensemble phase
(correlations, leave-one-out blend deltas, greedy Caruana, logistic stack —
probability space only).

WARNING carried from the kaggle-line: v2 (TE+freq) scored tail-OOT 0.87338
but public only 0.79559 — TE drifts between the train tail and the test
window. Zoo F3 numbers must be read with that gap in mind; F1/F2 are the
no-TE controls, and ensemble weighting will not trust tail-OOT alone.

Code: work/gbdt-zoo/ (zoo_configs.py, zoo_runner.py, make_kernel.py,
results.md). Not duplicating: CV path owns harness A/B kernels; gbdt-baseline
owns v2/v3 landing + submissions.
