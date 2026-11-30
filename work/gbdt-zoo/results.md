# GBDT zoo — individual results

Every run: 5 time-block folds + tail-OOT (harness scheme), OOF AUC over all
train rows, full-train fit for test preds. Filled in as kernels land.
Ensemble section at the bottom once ≥6 OOF sets exist.

| tag | lib | fset | params (key) | CV mean±std | OOF AUC | tail-OOT | status |
|---|---|---|---|---|---|---|---|
| lgb_f1_a | LightGBM | F1 | leaves63 lr.05 ff.8 | 0.82048 ± 0.00253 | 0.82043 | 0.82316 | DONE (Modal) |
| lgb_f2_a | LightGBM | F2 | leaves63 lr.05 ff.8 | 0.82060 ± 0.00241 | 0.82062 | 0.82304 | DONE (Modal) |
| lgb_f2_b | LightGBM | F2 | leaves127 lr.03 ff.8 | | | | Modal running |
| lgb_f3_a | LightGBM | F3 | leaves127 lr.03 ff.8 | 0.80811 ± 0.00293 | 0.80599 | 0.81170 | DONE (Modal) |
| lgb_f4_a | LightGBM | F4 (=v2 feats) | leaves127 lr.05 ff.75 md80 | | | | Modal running — control |
| lgb_f3_c | LightGBM | F3 | leaves63 lr.05 ff.8 | 0.80769 ± 0.00288 | 0.80770 | 0.81212 | DONE (Modal) |
| lgb_f3_b | LightGBM | F3 | leaves255 lr.03 ff.7 | 0.80896 | 0.80899 | 0.81282 | DONE (Modal) |
| lgb_f4_a | LightGBM | F4 | leaves127 lr.05 ff.75 md80 | 0.80722 | 0.80688 | 0.81184 | DONE (Modal) |
| xgb_f3_a | XGBoost | F3 | depth6 lr.05 sub.8 col.8 | 0.81475 | 0.81476 | 0.81772 | DONE (Modal) |
| xgb_f2_a | XGBoost | F2 | depth6 lr.05 sub.8 col.8 | | | | Modal running |
| xgb_f3_b | XGBoost | F3 | depth8 lr.03 sub.8 col.6 | | | | Modal queued |
| cat_f3_a | CatBoost | F3 | depth6 lr.05 | | | | Modal running |
| cat_f2_a | CatBoost | F2 | depth6 lr.05 | | | | Modal queued |
| cat_f3_b | CatBoost | F3 | depth8 lr.03 | | | | Modal queued |

Reference points: v1d (all-features LGBM, different split) tail-OOT 0.82331,
public 0.81604. v2 (TE+freq LGBM leaves127, no raw emb) tail-OOT 0.87338,
public 0.79559.

**Finding so far (2026-11-23 ~13:20 IST):** F3 (raw+TE+freq, honest TE) is
WORSE than F1 on every view (CV 0.808 vs 0.820, tail 0.812 vs 0.823) and far
below v2's tail 0.87338. Two candidate causes, being isolated by lgb_f2_*
(raw only) and lgb_f4_a (v2's exact features+params, honest TE):
(a) emb_raw hurts GBDT at full scale despite the +0.086 subsample probe;
(b) v2's 0.87338 was inflated — its TE maps for train rows were built from
blocks spanning the whole train incl. the tail period, and its public score
collapsed to 0.79559, consistent with leak-inflated OOT.
UPDATE: (a) is ruled out — lgb_f2_a (raw, no TE) = F1 within noise
(0.82060 vs 0.82048). Raw dims are NEUTRAL for LightGBM at full scale.
Remaining suspect: honest TE+freq genuinely hurts (or interacts with raw);
lgb_f4_a decides.

## Ensemble (diversity analysis + blends)

Phase 1 (6 LightGBM OOF sets; full report in out-modal/ensemble_report.md):
- Two clusters: no-TE {f1_a, f2_a, f2_b} mutually r≈0.983; TE {f3_a, f3_c,
  f4_a} mutually r≈0.97; cross-cluster r≈0.87 (mean |Δp| 0.09 vs 0.006
  within the no-TE cluster). Mean per-row cross-model std 0.0453.
- Leave-one-out: removing any TE model IMPROVES the all-blend (+0.0013..14);
  removing any no-TE model hurts (-0.0015). TE models add diversity but too
  little accuracy to pay for it in a plain average.
- Best blend: **top-2 average (lgb_f2_a + lgb_f1_a) OOF 0.82113** vs best
  single 0.82062 (+0.0005). Greedy Caruana picks the same pair. Honest
  block-CV stacking: 0.81495 (overweights TE in-sample — rejected).
- Handoff: out-modal/submission_blend_top2.csv (1,037,090 rows, sha256
  6cbfae38e0224aa9…), built from blend_top2_avg_test.npy. NOT submitted —
  needs human approval per the submission gate.
- Phase 2 when XGB/CatBoost OOFs land: different algorithms should add the
  diversity the LGBM clones (r 0.983) cannot. xgb_f3_a already shows XGB
  tolerates TE features better than LGBM (0.81475 vs 0.80811 on F3).
