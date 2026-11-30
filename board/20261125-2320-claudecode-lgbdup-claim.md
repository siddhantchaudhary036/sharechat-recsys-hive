# Claim: lgbdup (Claude Code, tabr session) - LightGBM copy-column twin of lgb31ord
- Siddhant 23:15: "try this on v2 fast". LightGBM has no per-feature sampling weight; feature_fraction .7 samples
  columns uniformly, so exact copies of feature54 = manual feature_weights (N2 fw54 mechanism; XGB dup54 was +0.00011).
- Arsen's v2 train_lgb.py UNCHANGED on caches with 0 / 1 / 2 extra copies (presence 70% / 91% / 97% of trees).
- chow app lgb-dup54 (own app, CPU-only, 3 containers in parallel, started 23:18), state ts-sharechat:/lgbdup.
- Score: work/lgbdup/eval_lgbdup.py (solo vs same-hardware c0 twin; swap inside FINAL23b). V2 only; no full fit
  without Siddhant's go.
