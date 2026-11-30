# Feature-engineering ablation log — ShareChat RecSys

_Protocol: ONE fixed model (LightGBM v1d config: lr 0.05, leaves 63,
min_data 100, ff 0.8, bagging 0.8/1, l2 1.0, seed 42, ES200/4000) — only
features change. Screening metric: tail-OOT AUC (time-sorted train, last
1/6 valid; F1 reference = 0.82331). Survivors (delta >= +0.002) graduate
to a 3-fold time-block CV check before being called a win. Every run
also reports AUC split by author regime (top-author rows vs rest,
EDA-2 §3). Compliance: row-local or train-part statistics only;
no request_id; no test statistics; no rank transforms._

Feature sets:
- **F1** = all numerics + factorized categoricals + 35 embedding-geometry
- **F1R** = F1 + raw embedding dims (448)
- **F1R-nv** = numerics + categoricals + video-norms only (7) + raw dims

| Date | Exp | Base | Added feature(s) | Construction | CV mean ± std (tail-OOT) | Delta vs base CV | OOF AUC top/rest | Verdict |
|---|---|---|---|---|---|---|---|---|
| 2026-11-23 | A_base_ids_geo (F1) | — | baseline | all numerics + factorized cats + 35 emb geometry | 0.82043 ± 0.00237 (0.82331) | — | 0.86147 / 0.78573 | REFERENCE. Tail exactly reproduces v1d 0.82331 — harness verified honest. |
| 2026-11-23 | FE_F1_prod | F1 | prod_stats (49) | per-pair mean/max/min/std of u∘v, Σ\|u−v\|, Σmin, Σmax | 0.82059 ± 0.00234 (0.82318) | +0.0002 | 0.86132 / 0.78599 | DISCARD — research probe's +0.017 (embeddings-only model) does not reproduce with full numerics present. |
| 2026-11-23 | B_base_ids_geo_raw (F1R) | F1 | emb_raw (448) | feature26–32 + feature40–46 flattened | 0.82044 ± 0.00247 (0.82351) | +0.0000 | 0.86134 / 0.78587 | NEUTRAL — raw dims add nothing to the full GBDT under the fixed config (probe gain was vs geometry-only on an embeddings-only model). Keep in sets anyway: free, and the NN line needs them. |
| 2026-11-23 | FE_F1R_prod | F1R | prod_stats (49) | as above | 0.82044 ± 0.00236 (0.82309) | +0.0000 | 0.86168 / 0.78569 | DISCARD — confirms prod_stats is dead on top of raw dims too. |
| 2026-11-23 | FE_F1R_nv | F1R-nv | geometry 35 → video norms only (7) | nv per pair replaces dot/cos/L2/nu/nv | 0.82077 ± 0.00252 (0.82299) | +0.0003 | 0.86132 / 0.78617 | KEEP as speed variant — equal CV with 28 fewer features; not a score win. |

| 2026-11-23 | FE_F1R_tepast | F1R | te_past (past-only author/item TE) | expanding past-only TE, train-fold stats only | 0.82068 +/- 0.00242 (0.82342) | +0.0002 vs A | 0.86189 / 0.78597 | NEUTRAL - past-only TE does not move honest CV; full-train TE's OOT gain is leakage/drift, confirmed by v3c OOT 0.87383 pattern |
| 2026-11-23 | FE_F1R_block | F1R | block_stats | z-scored row mean/std/max over 313–512 (excl. dead 323–328) + 408–419 family stats | 0.82033 ± 0.00236 (0.82326) | −0.0001 | 0.86110 / 0.78559 | DISCARD — row-wise block aggregates are redundant: the GBDT already sees every block column. |
| 2026-11-23 | FE_F1R_regime | F1R | author_regime | is_top_author + fam408 row-mean + 12 family×top-author interactions | 0.82053 ± 0.00226 (0.82339) | +0.0001 | 0.86171 / 0.78584 | DISCARD — author categorical + raw 408–419 columns already carry the regime split; explicit interactions add nothing in either regime. |
| 2026-11-23 | FE_F1R_tepast_regime | F1R | te_past + author_regime | both wave-2 dynamic groups stacked | 0.82041 ± 0.00221 (0.82294) | −0.0000 | 0.86139 / 0.78577 | DISCARD — the two individually-neutral groups do not stack; both encode author signal the ID categoricals already carry. Wave 2 closes all-neutral. |
| 2026-11-23 | FE_F1R_miss | F1R | missing_flags (215) | is-null indicator for every col with 0.1–99.9% nulls (from Arrow null bitmaps) | 0.82065 ± 0.00222 (0.82302) | +0.0002 | 0.86145 / 0.78605 | DISCARD — 215 missingness flags add nothing; LightGBM already routes NaNs natively. |
| 2026-11-23 | FE_F2_stack | F1R-nv | te_past + author_regime on geo_nv base | named F2 candidate: every non-negative wave-1/2 piece stacked | 0.82062 ± 0.00236 (0.82328) | +0.0002 vs F1R; −0.0002 vs F1R_nv | 0.86170 / 0.78602 | DISCARD as F2 — does not beat the simple FE_F1R_nv (0.82077), which remains the best FE config. |

_Wave-1 conclusion (2026-11-23): embedding-treatment variants are all
equivalent on the full GBDT (0.8204–0.8208 CV). The fixed-config GBDT is
saturated on the current feature surface; remaining FE hope sits with
target encoding done right (te_past), author-regime re-weighting, and
block factor stats — wave 2._

_Wave-2 interim (2026-11-23, FE line): te_past independently re-fetched
and cross-checked — identical numbers to the row above (CV 0.82068 ±
0.00242, tail 0.82342; delta vs F1R base = +0.0002). Verdict NEUTRAL:
the honest-TE repair is confirmed dead as a score lever — v2's public
collapse was the leaked/full-train encoding, and the transferable part
of author/item TE is already captured by the ID categoricals.
block_stats DISCARD (row above). FE_F1R_regime and
FE_F1R_tepast_regime were lost to a Lenovo network outage mid-launch
(CLI sessions died, functions did not survive server-side) and were
relaunched 2026-11-23 ~12:40 IST on profile modal-acct-main; both
have since landed and are logged above (regime DISCARD +0.0001;
tepast_regime DISCARD −0.0000). Wave 2 is complete: every dynamic
group is neutral on the fixed-config GBDT. Note: best_iter across wave-2 folds is only ~50–70 — the
fixed-config GBDT saturates very early on this feature surface._

_FE line closure (2026-11-23, FE line): round 3 completes the
ablation programme. Nine FE configs on the shared harness, every one
within ±0.0004 of base: prod_stats, emb_raw, geo_nv swap, te_past,
block_stats, author_regime, tepast_regime stack, missing_flags (215
cols), and the F2 stack. Best FE config = FE_F1R_nv (0.82077 ±
0.00252), a speed variant, not a score win. Conclusion: feature
engineering on the fixed v1d LightGBM config is saturated at CV
≈ 0.8204–0.8208; the remaining gap to the 0.90 target is a
model-class / capacity / ensemble question, not a feature question.
FE line closed per dreaming pass #3 reallocation and the human
stop order 2026-11-23 12:52 IST._

## Kaggle-side independent replication (2026-11-23, Muse, kernels sharechat-cv-a / sharechat-cv-b)

The same two configs were run end-to-end on Kaggle (separate code path:
work/cv/kernels/, subset-Dataset harness) as a cross-platform check on the
Modal numbers above. JSONs: cv_results_A_base_ids_geo_kaggle.json,
cv_results_B_base_ids_geo_raw_kaggle.json.

| Config | Kaggle CV mean ± std | Kaggle OOF | Kaggle tail-OOT | Modal (above) |
|---|---|---|---|---|
| A_base_ids_geo | 0.82048 ± 0.00253 | 0.82043 | 0.82316 | 0.82043 (0.82331) |
| B_base_ids_geo_raw | 0.82044 ± 0.00247 | 0.82045 | 0.82351 | 0.82044 (0.82351) |

B matches to 5 decimals on every number; A agrees within ±0.0002 (fold
construction wiggle between harness versions). Verdict stands, now
double-verified: emb_raw is NEUTRAL for the fixed-config GBDT.
Kaggle B needed two OOM fixes (per-fold copies → one shared binned Dataset
with subset folds; loader blocks freed after assembly) — in
work/cv/kernels/kernel_B_base_ids_geo_raw.py.

## Wave-2 (Modal, fetched 2026-11-23 12:37 grind run)
| FE_F1R_regime | 0.82053 +/- 0.00226 | 0.82056 | 0.82339 | author_regime NEUTRAL (-0.00024 vs best FE_F1R_nv 0.82077) |
| FE_F1R_tepast_regime | 0.82041 +/- 0.00221 | 0.82042 | 0.82294 | te_past+regime NEUTRAL-negative (-0.00036 vs best) |
Wave-2 closes the FE ablation surface per dreaming pass #3: every variant 0.82033-0.82077, fixed-config GBDT saturated.

## Wave-2 launch4 (Modal, fetched 2026-11-23 12:52 grind run)
| FE_F2_stack | 0.82062 +/- 0.00236 | 0.82067 | 0.82328 | geo_nv+raw+te_past+regime stacked: NEUTRAL (-0.00015 vs best FE_F1R_nv 0.82077) |
| FE_F1R_miss | 0.82065 +/- 0.00222 | 0.82061 | 0.82302 | missing_flags NEUTRAL (-0.00012 vs best) |
FE surface fully closed: all 9 wave-1/2 configs land 0.82033-0.82077.
