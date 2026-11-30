# EDA-2 findings — Muse, 2026-11-23 11:15 IST

Full write-up: `research/day-two-eda.md` (320k stratified time sample of train; script `scratch/eda2.py`, numbers `scratch/eda2_results.json`).

Top findings, in the order they should change plans:

1. **User-ID TE is dead across time** — 99.3% of second-half rows are users unseen in the first half. Drop user TE; author TE (early↔late corr 0.955) and item TE (0.984) are safe with smoothing. feature18 ≡ feature24: encode one.
2. **feature313–622 has effective dimension 22.5 / 310.** Every block's marginal over the global top-40 is ≤ +0.0047. Ensemble diversity must come from model class / embeddings / TE, not more deep columns. Blocks 588–622 ≈ 2 dims total — safe prune.
3. **Block 488–512 is the strongest single block** (tiny-GBDT alone 0.7757, marginal +0.0047). Never prune 313–512.
4. **The 408–419 family is author-conditioned**: feature418 AUC 0.762 inside the top author's rows vs 0.658 outside. Give trees author early; split CV reporting by regime; is_top_author × family interaction is a legit candidate.
5. **Embedding geometry**: only video-side norms carry signal (≤0.607); dots are author-confounded. Raw dims + author embedding for NN legs remains the play.
6. **No-ops confirmed**: no null-flag signal in 313–622, no hour interactions, 408–419 dose-response is clean monotone (no binning tricks).

Ranked FE list is at the end of the research file. Compliance: train-only stats, no request_id, all row-local or train-only aggregates.
