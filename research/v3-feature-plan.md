# v3 feature plan — research scan (Muse, 2026-11-23)

_Method: stratified time sample of train — 19k rows from each of the 16 row groups = 304,000 rows spanning the full 72h window (pos rate 0.0494), float32, pyarrow chunked reads. Test sample: 10k rows × 11 row groups = 110k. Tiny LightGBM = 200–300 rounds, 80/20 time split of the sample, 2 threads. Script: `scratch/research_scan.py`, raw numbers: `scratch/scan_results.json`. All features below are row-local or train-only statistics — compliance per `research/compliance-checklist.md` noted per item._

## Headline findings (read these first)

1. **The strongest signal is NOT in the first 200 columns.** Day-one EDA scanned only the first 200 numeric cols. Full scan: the top single features are feature418 (+0.158), feature419 (+0.158), feature411 (+0.146), feature410 (+0.145), feature417 (+0.137), feature430 (+0.133), feature352 (+0.132) — all stronger than the best early feature (feature54, −0.122). The signal mass sits in **feature313–feature488**. Any path still feature-selecting from the EDA top list is leaving the best block out.
2. **Raw embedding dims are worth far more than embedding geometry.** On identical sample/split: geometry-only (dot/cos/L2/norms, 35 feats) AUC **0.6913**; geometry + per-dim product stats (84 feats) **0.7083**; **raw dims alone (448 feats) 0.7771**; raw + everything 0.7760 (no gain). v1's geometry-only treatment of the embeddings (35 features) is the single biggest known leak in the current pipeline.
3. **Train/test shift on the top-30 signal features is negligible** (max mean shift 0.039 pooled std, null rates identical) — OOT validation on the train tail is trustworthy. One caveat: the hour mix differs between train and test samples (see §5).

## Ranked v3 features

### 1. Feed raw embedding dims directly (feature26–32, feature40–46 → 448 float features)
- Evidence: raw-only tiny-LGBM AUC 0.7771 vs 0.6913 geometry-only on the same split — **+0.086** from the embeddings alone. Per-pair dot/cos univariate corrs are tiny (≤0.065); the signal lives in the dims themselves, not in pair similarity summaries.
- Applies to: every GBDT path (LightGBM/CatBoost/XGB handle 448 extra floats fine) and is mandatory for any NN path (TabM/DLRM), where learned user×video interactions on raw dims should beat trees further.
- Nulls: user-side lists ~0.8% null in sample → zero-fill + keep the shared null indicator (item 5). Video-side ~0%.
- Compliance: in-row. ✅

### 2. Prioritise the feature313–488 region; stop feature-selecting from the first 200 cols
- Block scan (25-col blocks, tiny-LGBM AUC on top blocks): feature3–63 **0.7821** (contains hour + feature37/39/53/54), feature339–363 **0.7352**, feature464–488 **0.7349**, feature414–438 **0.7290**, feature389–413 **0.7174**, feature314–338 **0.7114**. Mean |corr| peaks at feature339–363 (0.077) and feature414–438 (0.075).
- feature489–513 deserves a look too: all 25 features have |corr| > 0.02 (only block besides 239–263/264–288 with full coverage) — broad shallow signal, good ensemble fodder.
- Action: no manual feature selection; feed all numeric cols and let feature_fraction sort it out. If any path prunes for speed, prune from the dead blocks in §6, never from 313–488.
- Compliance: in-row. ✅

### 3. Per-dim product statistics — ONLY if raw dims are not fed (NN-side or memory-bound paths)
- Evidence: geometry + product stats (per pair: mean/max/min/std of elementwise products, Σ|u−v|, Σmin, Σmax → +49 feats) = 0.7083 vs 0.6913 geometry-only (**+0.017**). On top of raw dims it adds nothing (0.7760 vs 0.7771).
- Use for: a lean/fast model or a kernel that cannot afford 448 extra columns. Skip in the main GBDT if item 1 lands.
- Compliance: derived from the row alone. ✅

### 4. feature19/feature21 non-null indicator (shared missingness flag)
- Evidence: feature19 and feature21 have **identical** null patterns (51.1% null) and the strongest missingness signal found: null-indicator AUC **0.4379** (i.e. non-null rows watch more; flipped AUC 0.562). They are almost certainly a paired/duplicate field — one shared `f19_present` flag captures it; GBDTs get most of this from the native null handling of the (string) columns themselves, so the explicit flag is a cheap belt-and-braces for CatBoost/NN paths that encode categoricals as codes.
- Everything else's missingness is weak: feature8 (86.5% null) indicator AUC 0.494 — **the 86%-null column's missingness itself carries ~no signal**; feature14/16/17/11/12/13, feature57 all 0.495–0.498. User-embedding nulls (feature26–32, ~0.8%) AUC 0.497 — negligible.
- Compliance: in-row. ✅

### 5. Keep hour (feature3) as a plain categorical — skip cyclic encodings
- Evidence: watch rate by hour varies for real (trough 0.045 at 03–04h, peak 0.059 at 10h, 0.057 at 08h — consistent with the EDA's 09h peak), but sin/cos(hour) corrs are ~0 (0.004 / −0.005) and the raw hour corr is 0.001: the pattern is not sinusoidal, it's a morning bump. A GBDT/CatBoost on the raw hour captures it; sin/cos features add nothing measurable.
- Also flat: watch rate by date (feature2/feature4: 0.047–0.052 across the 4 days) and by 12h bucket (0.046–0.053) — **no label drift inside the train window**, no day feature needed, no time-decay weighting justified by this data.
- Compliance: in-row. ✅

## Shift check (§4 of the queue) — verdict: OOT validation is honest, one caveat

- Top-30 signal features, train vs test samples: every mean shift ≤ 0.039 pooled std; null rates identical (all 0.0 except feature39: 0.008 train vs 0.006 test). No feature in the money region drifts. **Tail-of-train OOT AUC should transfer to the private LB about as well as it does to the public LB.**
- Caveat — hour mix: per-hour row share differs between the train and test samples (hour 16: 3.0% train vs 21.1% test sample; hour 15: 12.8% vs 3.7%; hours 0–1 absent from both samples; hours 11–12 present in train sample, absent in test sample). Whether this is a true distribution shift or an artefact of test-file row ordering, the practical rules are: (a) don't over-tune hour-specific behaviour, (b) prefer the train tail for validation since it abuts the test window, (c) don't read a public-LB wobble as feature drift — the top features are stable.

## Dead weight (§1 tail) — prune candidates if a path needs speed

Weakest blocks (best |corr| / mean |corr| / # features > 0.02): feature589–613 (**0.019 / 0.013 / 0 of 25**), feature614–622 (0.021 / 0.017 / 1), feature514–538 (0.064 / 0.014 / 3), feature164–188 (0.031 / 0.012 / 6), feature439–463 (0.052 / 0.013 / 6), feature189–213 (0.028 / 0.015 / 4). Together ~135 columns of near-nothing. Dropping them is a speed/memory lever only — expect ~zero AUC change either way; do NOT drop feature239–288 (mean |corr| 0.041–0.045, full coverage) despite no single star.

## Explicitly NOT recommended

- **Geometry-only embedding features as the embedding treatment** (v1 approach) — measured −0.086 vs raw dims.
- **Rank/percentile blending of model outputs** — banned (compliance checklist), and unnecessary: probability averaging only.
- **request_id anything** — banned in all forms; not touched here.
- **Time-decay sample weights / day features** — no drift measured to justify them.
