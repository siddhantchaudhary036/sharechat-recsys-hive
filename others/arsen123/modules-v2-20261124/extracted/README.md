# ShareChat | Row-local boosting and TabM-mini

Code version: 2809fc532c25fe4e. Matching main notebook: arsen123/sharechat-row-independent-verified-ensemble, November 24 final update.
Original workflow source is MIT (LICENSE preserved). No competition data, labels, identifiers, fitted mappings, model weights, or predictions included.

## Reproduce the current five-model result
Accept the rules for competition `sharechat`; attach its original data separately.
From a writable folder containing these source modules:
`python -m pip install -r requirements.txt`
`python reproduce_mini.py --data /kaggle/input/competitions/sharechat`
If Kaggle uses `/kaggle/input/sharechat`, substitute that path. Uses CUDA for XGB/TabM and 4 CPU threads for LightGBM. Full run measured on A100 80GB and 64GB host RAM; allow at least 24GB temporary disk and 60GB RAM. Smaller Kaggle sessions should run the bounded-memory audit instead. Full output: predictions/mini_five.csv, with retained validation and full-fit model files.
Primary split: before 2026-10-27 18:00 fit, final24h validation. Five-model equal probability mean: local tuning ROC-AUC .84161509, public .83507 (58823461). The previous row-independent .83537 (58714716) remains stronger; its fitted weights are unavailable here. No rank claim.

## Inventory
row_features.py constructs independent-row scalars, 49 embedding pairs, biases and ratios; train.py trains XGB; train_lgb.py trains LightGBM; tabm_experiment.py supplies preprocessing and training; train_mini.py substitutes the more-shared TabM-mini backbone and optional train-tree feature selection. reproduce_mini.py runs all five models, blend_mini.py and blend_final.py make fixed probability means. public_audit.py provides the compact executed teaching baseline, temporal validation, invented example and streaming CSV audit. Other scripts preserve earlier public reproduction versions. requirements.txt pins dependencies. ALLOWLIST.json enumerates only releasable source.

## Sources and licenses
- Own prior MIT modules: https://www.kaggle.com/code/arsen123/sharechat-row-local-reproduction-modules . This revision adds LightGBM, TabM-mini, 250-feature selection, five-model orchestration and a real fitted public audit.
- https://www.kaggle.com/code/avikdas567/latent-tensor-geometry-temporal-recsys-stacking : geometric interaction idea only. Expanded to all49 pairs, no copied code, no test-rank transforms.
- https://www.kaggle.com/code/kunalinfinite/sharechat-fast-xgb-v3-targeted-interactions : independent-row boosting and chronological blend checks, reference only; no copied code.
- https://github.com/yandex-research/tabm : installed Apache-2.0 package, not vendored. Individual-head training losses and mean probabilities.
- https://arxiv.org/html/2310.03778v1 : temporal boosting motivation, different ShareChat2023 installation task.
- https://github.com/remaplab/recsys-challenge-2023-sharechat : related reproducibility reference, no copied code/data.
Dependencies retain licenses: XGBoost/CatBoost/TabM/rtdl Apache-2.0, LightGBM MIT, NumPy/pandas/scikit-learn BSD, PyTorch BSD-style.
Dataset blocker: no independent useful redistributable dataset exists; competition-derived files have no redistribution permission. A duplicate code dataset is deliberately not published.
