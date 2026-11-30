# Day-two EDA — ShareChat RecSys (EDA-2 pass, Muse, 2026-11-23)

_Method: stratified time sample of train — 20k rows × 16 row groups = 320,000 rows spanning the full 72h window (pos rate ~0.0498), float32, pyarrow chunked reads on the VM. Univariate AUC = rank AUC on non-null values; MI = 16-quantile-bin mutual information vs label (bits); block models = tiny LightGBM (250 rounds, lr 0.08, leaves 31) on an 80/20 time split of the sample. Script: `scratch/eda2.py`, raw numbers: `scratch/eda2_results.json`. Train only; test untouched. All recommendations are row-local or train-only statistics (compliance-clean)._

## Headline findings

1. **The 313–622 region is one signal family wearing 310 costumes.** Effective dimension (participation ratio of the correlation eigenspectrum) is **22.5 out of 310**. Every 25-col block alone scores 0.55–0.78 with a tiny GBDT, but given the global top-40 features (alone 0.8164 on this split) **no block adds more than +0.0047**. More deep columns will not move the ensemble; diversity must come from model class, embeddings, TE and interactions.
2. **User-ID target encoding does NOT transfer across time.** 99.3% of second-half rows belong to users unseen in the first half. Author TE and item TE transfer well (early↔late corr 0.955 / 0.984). Spend TE effort on author + item; treat user ID as ephemeral.
3. **The feature408–419 family is author-conditioned.** Within the dominant author's rows (45% of data) feature418's AUC is **0.762**; on all other rows it is **0.658**. Same gap for 419/417/411/410 — but not for feature430 or feature352. There are two regimes in this data and the headline AUC blends them.
4. **Block 488–512 is the strongest single block in the file** (tiny-GBDT alone **0.7757**, largest marginal +0.0047) — the day-one/v3 read of it as "broad shallow" undersold it.
5. **Embedding geometry stays weak per pair, and it is author-confounded.** Best single geometry stat is a video-side norm (AUC 0.607). Dot products shift systematically between the top author and everyone else — geometry partly proxies author identity.

## 1. Features 313–622 deep dive

### Univariate ranking (AUC / MI agree almost perfectly → signal is monotone)

| Rank | Feature | AUC | MI (bits) |
|---|---|---|---|
| 1 | feature418 | 0.706 | 0.0186 |
| 2 | feature419 | 0.704 | 0.0183 |
| 3 | feature417 | 0.695 | 0.0169 |
| 4 | feature410 | 0.692 | 0.0160 |
| 5 | feature411 | 0.690 | 0.0156 |
| 6 | feature346 | 0.687 | 0.0156 |
| 7 | feature352 | 0.686 | 0.0154 |
| 8 | feature416 | 0.683 | 0.0150 |
| 9 | feature340 | 0.682 | 0.0148 |
| 10 | feature409 | 0.682 | 0.0144 |
| 11 | feature480 | 0.676 | 0.0132 |
| 12 | feature408 | 0.671 | 0.0136 |

- 96 of 310 deep features have univariate |AUC−0.5| ≥ 0.05; 50 are dead (|AUC−0.5| < 0.005), including a clean dead run **feature323–328 (AUC ≈ 0.5000)** inside the otherwise-live 313–337 block.
- **No missingness signal anywhere in 313–622**: no feature's null-indicator AUC deviates from 0.5 by more than 0.01. Don't engineer null flags for this region.
- AUC rank ≈ MI rank at every position checked → no non-monotone hidden gems; plain trees and even linear terms capture the univariate part.

### Block structure — redundancy / entropy

| Block | mean \|r\| (off-diag) | eff. dim (of 25) | tiny-GBDT alone | marginal given top-40 |
|---|---|---|---|---|
| 313–337 | 0.189 | 8.2 | 0.7083 | +0.0037 |
| 338–362 | 0.276 | 7.0 | 0.7279 | +0.0024 |
| 363–387 | 0.230 | 6.7 | 0.6952 | +0.0010 |
| 388–412 | 0.422 | 3.3 | 0.7230 | +0.0007 |
| 413–437 | 0.385 | 4.1 | 0.7281 | +0.0003 |
| 438–462 | 0.197 | 7.8 | 0.6358 | +0.0008 |
| 463–487 | 0.217 | 6.1 | 0.7345 | +0.0040 |
| **488–512** | 0.418 | 3.6 | **0.7757** | **+0.0047** |
| 513–537 | 0.210 | 7.1 | 0.6905 | +0.0013 |
| 538–562 | 0.269 | 5.7 | 0.6291 | +0.0015 |
| 563–587 | 0.306 | 4.8 | 0.6554 | +0.0014 |
| 588–612 | **0.668** | **2.0** | 0.5806 | +0.0001 |
| 613–622 | **0.676** | **1.9** (of 10) | 0.5544 | +0.0005 |

- Whole region: mean |r| = 0.113, effective dimension **22.5 / 310**.
- **Near-duplicate pairs span blocks** (r ≈ 0.98): feature399↔427, feature398↔426 (the 388–412 and 413–437 blocks contain shifted copies of each other), feature586↔606, feature585↔605, feature596↔606, feature522↔609, feature523↔610, feature371↔377. The schema carries lagged/shifted copies of the same underlying series.
- 588–622 is ~2 effective dimensions total and adds +0.0001–0.0005 — the safest prune in the file (speed only, as v3 said, now with the redundancy mechanism proven).

## 2. Embedding geometry, round 2 (feature26–32 user ↔ feature40–46 video)

Per pair (dot / cos / user-norm / video-norm univariate AUC):

| Pair | dot | cos | user-norm | video-norm | max \|corr\| user dim | max \|corr\| video dim |
|---|---|---|---|---|---|---|
| 1 (f26/f40) | 0.479 | 0.477 | 0.485 | **0.564** | 0.023 | 0.062 |
| 2 (f27/f41) | 0.510 | 0.510 | 0.492 | 0.519 | 0.028 | 0.058 |
| 3 (f28/f42) | 0.550 | 0.543 | 0.494 | 0.413 (→0.587 flipped) | 0.026 | 0.062 |
| 4 (f29/f43) | 0.491 | 0.485 | 0.475 | **0.607** | 0.027 | 0.044 |
| 5 (f30/f44) | 0.468 | 0.471 | 0.518 | 0.505 | 0.053 | 0.056 |
| 6 (f31/f45) | 0.536 | 0.533 | 0.452 | 0.474 | 0.048 | 0.059 |
| 7 (f32/f46) | 0.479 | 0.476 | 0.518 | **0.588** | 0.039 | 0.060 |

- Video-side **norms** are the only geometry stats with real signal (pairs 4, 7, 1); user norms are noise (0.45–0.52). Per-dim label correlations are tiny on both sides (≤0.062) — confirming the v3 result that the raw-dims value (0.777 alone) is an aggregate-of-many-weak-dims + interactions effect: NN/GBDT-on-raw-dims territory, not hand-crafted geometry.
- **Author confounding**: mean dot for the top author's rows vs the rest — pair 1: +0.073 vs −0.202; pair 4: +0.289 vs +0.053; pair 2: −0.135 vs +0.171. Embedding alignment distributions differ by author, so geometry features partly encode "is this the dominant author". With author TE/native-categorical in the model, expect geometry to add even less than its standalone numbers suggest; an NN should receive author as its own embedding so the user/video interaction isn't forced to carry it.
- Hour interaction is weak: dots are ~flat across hour groups (pair 3 sits at ≈ −0.6 all day — that pair is globally anti-aligned; pair 4's dot rises 0.13 → 0.21 through the day). No hour×embedding features worth building.
- Nulls: user-side 0.7–0.84% per set, video-side 0.01% — zero-fill + shared indicator remains right.

## 3. Interaction probes

- **Monotone dose-response**: feature418 octile watch rates run 0.64% → 1.53% → 2.74% → 3.52% → 4.99% → 6.45% → 8.25% → **11.35%** (~18× bottom→top). 419/411/410 are near-identical curves. No thresholds or U-shapes to exploit; don't waste FE on binning these.
- **feature418 × feature419 2D grid**: populated cells hug the diagonal (the two are near-copies); watch rate climbs the diagonal 0.5% → 11.7%. No off-diagonal interaction pocket — the pair is one factor, not two.
- **feature418 × hour grid**: rate rises with f418 in every hour band; hour shifts levels by only ~±20% relative. AUC of f418 within hour groups is stable (0.703–0.712). No hour interaction features needed (consistent with v3's "hour as plain categorical").
- **Author interaction (the big one)**: univariate AUC within top-author rows vs all-other rows —
  feature418: **0.762 / 0.658**; feature419: 0.762 / 0.654; feature417: 0.747 / 0.649; feature411: 0.744 / 0.642; feature410: 0.743 / 0.645. Controls: feature430 0.666 / 0.668 (no gap), feature352 0.671 / 0.692 (no gap). The 408–419 family is computed/conditioned differently for the dominant author. Practical consequences: (a) give trees author as an early/native split so the family can be re-weighted per regime; (b) report CV AUC split by top-author vs rest — a model change can win globally while losing in one regime; (c) an explicit is_top_author × (408–419 summary) interaction is a legitimate row-local candidate for linear/NN legs.

## 4. Categorical TE stability across time (6 × 12h blocks; early = first half, late = second half)

| Column | cats | TE corr early↔late (cats ≥200 rows both halves) | TE MAE | rows in late half with unseen cat | top-1 share |
|---|---|---|---|---|---|
| feature23 author | 30,224 | **0.955** | 0.011 | 9.3% | 0.45 |
| feature18 item | 75,081 | **0.984** | 0.011 | 21.3% | 0.004 |
| feature24 item | 75,079 | **0.984** | 0.011 | 21.3% | 0.004 |
| feature5 user | 421,120 | n/a (almost no cat qualifies) | n/a | **99.3%** | ~0 |

- **Author TE is safe**: the top author's own watch rate is flat across all six blocks (0.033–0.040); mid-size authors noisier but the early→late correlation of 0.955 at ≥200-row support justifies standard smoothed OOF TE. 9.3% unseen in the late half → keep global-mean fallback.
- **Item TE is safe and feature18 ≡ feature24 confirmed** (identical corr/MAE/unseen to 3 decimals) — encode one, drop the other as a TE source.
- **User TE is a trap for OOT**: users essentially never persist across a 36h boundary (99.3% unseen). Any user statistic must be computed strictly in-fold and will still mostly hit the fallback at test time. The user signal that *does* transfer is whatever history aggregates are already baked into the row's own features. Recommendation: drop user TE from the plan; keep user ID at most as a within-train frequency count, and expect ~zero OOT contribution. (This also means random K-fold CV would *overstate* user-feature value vs time-split CV — another reason the CV harness's time-blocked folds are the right oracle.)

## Ranked feature-engineering recommendations

1. **Author + item smoothed OOF TE (time-block folds), drop user TE.** Expected: the largest remaining single FE gain; stability proven above (corr 0.955/0.984). Smoothing matters: 9–21% unseen-category mass at test time. Encode feature18 only (24 is a duplicate).
2. **Feed block 488–512 in full, everywhere; stop pruning from 313–512.** Strongest block alone (0.7757) and largest marginal (+0.0047). Conversely, 588–622 can be pruned to 2–3 representatives (or dropped) for speed at ~zero cost — proven ~2 effective dims, marginal +0.0001.
3. **Author-regime handling for the 408–419 family**: author as native categorical/early split in GBDTs; is_top_author × family-mean interaction for NN/linear legs; CV reporting split by regime. The 0.762-vs-0.658 AUC gap says a single global weighting leaves signal on the table.
4. **Raw embedding dims (already v3 #1) + video-norm geometry only.** Of all geometry, keep the 7 video norms (AUC up to 0.607) and pair-3's flipped norm; skip user norms and most dot/cos features when author TE is present (author-confounded). NN legs should get an author embedding to disentangle.
5. **Don't build**: user TE (dead across time), null flags for 313–622 (no signal), hour×anything interactions (flat), binned versions of 408–419 (monotone already), duplicate TE of feature24.
6. **Ensemble-diversity guidance (entropy)**: with the deep region at ~22 effective dims and every block's marginal ≤ +0.005 over top-40, extra GBDT seeds/configs on the same features will correlate heavily. Diversity budget is better spent on: raw-dims NN (different function class), TE-heavy GBDT vs TE-free GBDT, and a model trained without the 408–419 family (regime hedge). Measure blend value by OOF prediction correlation, not by feature-set novelty.

_Compliance: all statistics computed on train only; no request_id touched; every recommended feature is row-local or a train-only aggregate._
