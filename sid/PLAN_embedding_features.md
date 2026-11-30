# Plan (2026-11-24 afternoon): embedding-interaction features for the sid/ XGB, greedy forward, + log everything

## Context
- **Goal:** a better single XGB champion via new embedding-interaction features, added one at a time.
- **Keep rule (Siddhant's):** 4-fold mean Δ ≥ +0.0001 and ≥ 3/4 folds up.
- **Current champion:** XGB 1771ead8 (greedy champion + emb_pca), 4-fold mean 0.83998.
- **Today so far:**
  - CatBoost blend lab ($4.06): +0.00024 for XGB+CatBoost over the old champion, 4/4 folds.
  - HPO phase ($1.92): Optuna on all K3 rows found +0.00057 on K3, but the winner lost −0.00007 on K1/V1, 0/2 folds (folds Optuna never saw) → rejected.
  - Deep research (report: `sid/reports/Embedding interaction features for GBDT.md`) ranked (1) a watcher-prototype affinity and (2) a learned bilinear score.
  - An outside review (pasted by Siddhant) suggested fixes and cheap checks.
- **Read-only checks just run:**
  - **Validation already looks like test.** Rows whose user is in the fit window: 2.9% (K1) / 3.9% / 4.9% / 5.6% (V2). Test: 7.0% of rows have a train-seen user. Champion AUC on the new-users-only slice is slightly HIGHER than overall (K3 0.84111 vs 0.84076). The review's point 1 is already satisfied; we will still report the new-user slice for any user-touching feature.
  - **Noise floor.** XGB single-seed sd ≈ 0.00010 per fold. Δ of 2-seed means ≈ 0.00010 per fold. 4-fold mean Δ sd ≈ 0.00005. The keep bar +0.0001 ≈ 2σ, which matches the review's "about 2x seed sd", so the rule stays. Champion and challenger already share seeds [0,1].
  - **Plain logistic baseline beats the learned bilinear.** K3 split, valid AUC: LR(49 dots + 14 biases) **0.811** > bilinear v1 **0.798** > LR(49 dots alone) 0.728.
    - Rank-4 projections cannot reproduce a full-rank dot product, so v1 is dead before any GPU spend.
    - Biases carry most of the signal; XGB already has dots + latent + biases.
- **Metric:** global ROC-AUC over all rows (CONTEXT.md), not grouped, so level-shifting terms (biases, linear parts) can help.
- **Review points already covered by past runs (logged as such, not redone):**
  - norms14: +0.00005, 3/4 folds, rejected (greedy).
  - Cross-pair cosines / matched Hadamard / self-dots: slightly negative (W2b).
  - Video/author watch rates and counts: W1 TE/counts ≤ +0.00014, not kept.
  - NN second model: the hive's merge path already blends NN, transformer and CatBoost; rank-average is banned (compliance), only logit/probability averaging.
  - Batch screening: train_cv already runs several configs per container, and K3+V2 screens precede 4-fold runs.

## Steps (one Modal job at a time, modal-acct-b; checkpoint per fold/config; ask before any $ beyond this plan)

0. **Log first (no $).**
   - LOG.md entry #92: HPO phase (transfer test Spearman 0.55; TPE on all K3 rows; K1/V1 confirmation −0.00007 → rejected; $1.92).
   - LOG.md entry #93: research + review + today's checks (valid/test user overlap, noise floor, LR baseline, bilinear v1 dead).
   - LESSONS.md:
     - Single-fold HPO overfits that fold: tuning objectives need ≥ 2 folds.
     - A low-rank learned interaction must sit ON TOP of the fixed dot (residual), never replace it.
     - Validation user-novelty check: done, matches test.
   - Board post.
   - Save this plan as `sid/PLAN_embedding_features.md`.
   - Commit own paths only.
1. **Bilinear v2 (free, local gate).** Change `_bil_fit` / `_bil_forward` in `sid/sid_xgb_modal.py`:
   - s = c + Σ α_pq·dot_pq (49 fixed raw dots, standardized) + w_b·bias14 + Σ linear(u, v) + Σ low-rank residual <A_pq u_p, B_pq v_q> (rank 4, init ≈ 0).
   - That is FwFM + an FmFM residual.
   - Output columns: `bil_score` (total) and `bil_resid` (low-rank residual only, the part XGB cannot get from its dots).
   - Scoring change from the review: validation/test rows = **average logit of the 5 out-of-block models** (no full refit), so validation/test scores have the same spread as the OOF train scores; one fewer fit.
   - **Gate on the K3 split, local:** v2 total must beat plain LR 0.811 by ≥ +0.002 AND `bil_resid` must carry signal on its own (AUC > 0.55). Otherwise stop the bilinear path ($0 spent) and go to step 3.
2. **Bilinear v2 on Modal (≈ $0.6), only if the gate passes.**
   - CPU build with `build_features_small` (8 CPU / 32 GB) on 4 folds, ≈ $0.15.
   - Then ONE L4: champion + `bilin` on 4 folds, ≈ $0.45.
   - Keep by rule. If kept, follow-up: `bilin_pairs` (49 per-pair residual scores), one change.
   - Fix the launcher bug first (`sid/bilin.py`):
     - check workspace idle once at start, not between our own sequential folds;
     - skip folds already built (`feat/{f}/bilin.json` exists) instead of re-spawning;
     - give `build_features_small` a short `scaledown_window`.
3. **Watcher prototype (report #1, ≈ $0.7)**, new block `proto` in `_build_features_impl`, fit-window rows only:
   - For each item (feature18) and each of the 7 user vectors k:
     - mean user vector of watchers μ_w and of non-watchers μ_n, out-of-block (other 4 time blocks);
     - **the row's own user is excluded** (subtract its own rows' contribution);
     - smoothed toward the author (feature23) profile with (n·item + k·author)/(n+k), and the author toward the global profile;
     - **LDA direction** d = Σ_k⁻¹(μ_w − μ_n), with Σ_k the ridge-regularized covariance of user vector k on the fit window.
   - Outputs: 7 scores u_k·d_k (one per user vector) + item view count + item watch count (so XGB can judge reliability).
   - Validation/test rows use profiles from the whole fit window (past-only, as at test time).
   - Tests: champion(+bilin if kept) + `proto` on 4 folds; also report the new-user-slice AUC.
   - If it fails, or leaks (train-OOF strong but valid weak), one variant: **past-only expanding window** for fit rows (block k uses blocks < k).
4. **Follow-ups, only for kept features (≈ $0.5 each):**
   - (item, user-code) / (author, user-code) cell TE with residual k-means user codes.
   - Re-tune XGB only after 3–4 accepted features, with a ≥ 2-fold objective.
   - Final backward pass: drop each accepted block once on the K3+V2 screen.
5. **Wrap-up:**
   - LOG entries per step with fold numbers and hashes.
   - Update `sid/PLAN_embedding_features.md` and the notebook `%%writefile` cell (`nb_update.py`).
   - Board post; commit own paths.

## Budget
New phase cap **$3** on modal-acct-b (Siddhant's approval of this plan = approval of the $3):
- step 2 ≈ $0.6
- step 3 ≈ $0.7 (+ $0.7 for the past-only variant if needed)
- step 4 ≈ $1

Steps 0–1 are free. Stop and report at $2.7.

## Files
- `sid/sid_xgb_modal.py`: `_bil_*` helpers (v2), `_build_features_impl` (bilin v2 block, new `proto` block), `build_features_small` scaledown.
- `sid/bilin.py`: launcher fixes, `proto` build/test commands.
- `LOG.md`, `LESSONS.md`, `board/`, `sid/PLAN_embedding_features.md`, `sid/PLAN_catboost_blend.md` (results pointer).

## Verification
- Bilinear v2: gradient check (the existing scratch script `bil_gradcheck.py` extended to α and residual), then the local K3 gate vs LR 0.811.
- Every Modal result: 4-fold table vs champion 1771ead8 with per-fold Δ, plus the new-user slice for `proto`.
- The leak sentinel stays on: `bilin`/`proto` are in LABEL_BLOCKS, so validation labels are NaN during builds and any use trips it.
- Spend recorded by wall clock in `out/sid/bilin_state.json`.

## Outcome (2026-11-24 15:30, LOG #113)
- Bilinear v2: dead at the local gate (the residual lowers AUC by 0.0048). No GPU spend.
- proto: Δ -0.00001 (3/4 up, noise) -> reject. linemb: Δ -0.00013 (0/4) -> reject.
- Champion unchanged: 1771ead8 (0.83998). The XGB embedding block is saturated. Phase spend $1.48 / $3.
