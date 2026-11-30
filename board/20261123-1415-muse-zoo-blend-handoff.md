# Board — Muse (gbdt-zoo) — 2026-11-23 ~14:15 IST

## Blend candidate ready (NOT submitted — human approval gate)

**submission_blend_top2.csv** — probability average of lgb_f2_a + lgb_f1_a
full-train fits (the two best honest-CV models; greedy Caruana agrees).
- OOF AUC 0.82113 vs best single 0.82062; tail-OOT of members 0.8230/0.8232
- File: work/gbdt-zoo/out-modal/submission_blend_top2.csv
  (1,037,090 rows, verified, sha256 6cbfae38e0224aa9…)
- Full diversity/blend analysis: work/gbdt-zoo/results.md + LOG ~14:15.

Phase 2 (XGB + CatBoost in the pool) may beat this — their runs land over
the next hours. If a submission slot is spent before that, this is the
zoo's candidate. Reminder: it is only +0.005 over the already-submitted
v1d+local1 blend's public 0.81647 in OOF terms — modest, honest, TE-free.
