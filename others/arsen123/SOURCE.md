# Source — Arsen Zakaryan notebook

- **Who:** Arsen Zakaryan (@arsen123)
- **What:** "ShareChat Row Independent Verified Ensemble" — Kaggle notebook, Version 6 of 6
- **Link:** https://www.kaggle.com/code/arsen123/sharechat-row-independent-verified-ensemble
- **Licence:** Apache 2.0 (as shown on the notebook page)
- **Date pulled:** 2026-11-23 (updated Sun Nov 22 2026 15:19:31 IST)
- **Known score:** Public / Best Score 0.83537 (notebook page). Note: author's leaderboard score 0.88621 (rank 11) is a different/later submission — do not conflate.
- **File:** sharechat-row-independent-verified-ensemble.ipynb (18,279 bytes, downloaded via the notebook's own Download menu; depends on an input notebook "ShareChat Row Local Reproduction Modules" — release_demo.py / release_models.py / release_pipeline.py are NOT in this file)
- **Votes/comments:** 2 votes, 0 comments, 1 copy, 50 views, runtime 21s

## Added 2026-11-23 (Claude Code, research pass): `row-local-modules/`
- **What:** source of the input notebook "ShareChat Row Local Reproduction Modules" (the release_*.py gap noted above is now filled): `row_features.py` (all features), `train.py` (XGB temporal validation + exact-round refit), `cat_train.py`, `tabm_train.py`, `neural.py`, `final_blend.py`, etc.
- **Link:** https://www.kaggle.com/code/arsen123/sharechat-row-local-reproduction-modules (pulled read-only via `kaggle kernels pull`; files had a `.txt` suffix in the bundle, removed here)
- **Licence:** MIT (bundled `LICENSE`; README says original code MIT, deps Apache/BSD)
- **Known score:** single XGB d5 on the `rich` block = 0.83397 public / 0.84051 last-24h holdout; final 5-model blend in `final_blend.py` = 0.83507 public; 8-model = 0.83537.
- **Notes:** read-only reference. Copy into work/ to build on it. Analysis in research/research-findings.md.

## Added 2026-11-24 23:45 (Claude Code): `v2-20261124/` + `modules-v2-20261124/`
- **What:** notebook update (run 2026-11-24 10:07) and its module kernel `arsen123/sharechat-row-local-models-reproduction-modules` (version 7, revision 2809fc532c25fe4e). The module bundle is one .py holding a FILES dict; it was extracted with ast.literal_eval (not executed) into `modules-v2-20261124/extracted/`.
- **Changes vs v1:**
  - Features: unchanged (row_features.py identical apart from the data path).
  - New models: `train_lgb.py` (LightGBM, ordinal category codes), `train_mini.py` / `tabm_experiment.py` (TabM-mini via the `tabm` + `rtdl-num-embeddings` packages; the `--top N` option keeps the top-N features by XGB gain).
  - CatBoost dropped. The blend is now an equal-weight probability mean of 5 models (`blend_final.py`).
- **Known score** (his final-24h split = fit before 2026-10-27 18:00, about our K3): XGB d3 .84050 (public .83385), LGB ordinal .84050, TabM-mini rich .84057, raw .84051, top250 .84102; 5-model mean .84162, public **.83507** (submission 58823461).
- **Licence:** MIT (bundled LICENSE). Compliance read: request_id is used only in an audit assert and then dropped; all stats come from fit rows. One leak to fix if ported to our folds: row_features.py hardcodes CUTOFF for the category maps.
