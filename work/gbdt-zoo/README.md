# work/gbdt-zoo

GBDT model zoo + diversity ensembling (human strategy addendum 2).

- `zoo_configs.py` — feature sets F1/F2/F3 and all run configs (edit here).
- `zoo_runner.py` — trains runs end to end: 5 time-block folds + tail-OOT +
  full-train fit; writes `zoo_<tag>.json`, `oof_<tag>.npy`, `tail_<tag>.npy`,
  `test_<tag>.npy` per run. Mirrors `work/cv/cv_harness.py` semantics so all
  numbers are comparable across paths.
- `make_kernel.py <name> <tags>` — builds a standalone Kaggle kernel script
  under `kernels/` (configs inlined, tags baked in).
- `results.md` — every individual result + the ensemble analysis.
- `ensemble.py` — diversity analysis (OOF correlations, leave-one-out blend
  deltas, disagreement) + blends: top-k average, greedy Caruana selection,
  logistic stacking. Probability space only — rank transforms are banned.

Run locally: `python3 zoo_runner.py lgb_f3_a` (needs the data under
`data/raw/` or Kaggle input). On Kaggle: generate a kernel, push with
`work/gbdt-baseline/kaggle_push.py siddhant1104/sharechat-zoo-<name> <title> kernels/kernel_<name>.py`.
