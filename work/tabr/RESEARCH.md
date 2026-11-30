# TabR retrieval research (web review, 2026-11-24, Claude Code sub-agent)

Ranked by expected AUC gain per CPU hour. Legality = row-independent prediction, train-only bank, no request_id.

1. **Similarity function** (TabR Table 2, arxiv 2307.14338): one shared key `k = W_K(LN(x))`, score `-||k-k_i||^2`,
   single head, no 1/sqrt(d), labels only in values `W_Y(y_i) + T(k-k_i)`. Step-1 -> Step-2 was the largest ablation
   gain (CA RMSE 0.489 -> 0.418). Muse's version: L2-normalised 64-d keys -> nearly uniform softmax; MHA has its own
   projections. Legal.
2. **Fresh neighbour keys + candidate sampling** (TabR code, ModernNCA 2407.03257): TabR re-encodes candidates each
   step (memory_efficient: no-grad search, re-encode top-k with grad). Context freeze is a mild loss. ModernNCA samples
   30-50% of candidates per batch (regulariser, beat full set). Legal.
3. **No-lag bank at inference** (Cai & Ye ICML'25, 2502.20260): bank = every labelled train row before the eval period;
   ModernNCA +2.19% rel. under temporal shift. Legal (train rows only).
4. **Causal training candidates** (RAT 2404.02249): train queries retrieve only earlier rows, matching test where all
   neighbours are past; or a delta-t term in value/score. No TabR number. Legal.
5. **Paper defaults**: TabR-S N_E 0, N_P 1, d_main 265, d_block 530, dropout0 0.389, context_dropout 0.389, AdamW
   lr 3.1e-4, wd 1.2e-6, m 96, no schedule, batch up to 1024.
6. **Numeric embeddings** PLR(lite) (n_freq 77, scale 0.0443, d_emb 34 in TALENT); ModernNCA rank 3.04 -> 2.63 with
   PLR, TabR 3.15 -> 3.04. At 800 features use small d_emb.
7. **ModernNCA sibling**: linear projection on PLR inputs, soft-NN prediction, sample_rate 0.5, dim 128, lr 0.01,
   wd 2e-4, batch 1024. Beat TabR on 41% / tied 36% of 300 datasets; TabReD HomeCredit 0.8531 vs TabR 0.8501.
8. **Retrieval statistics into the predictor** (entropy, max/mean sim, weighted positive rate). Speculative.
9. **OOF kNN-label features for XGBoost** (fold-wise encoders/banks, TE discipline). Folklore.
10. **Hard-key retrieval** by user / video (SIM, UBR4CTR, RIM, RAT): RAT KKBox 0.8500 vs DCNv2 0.8303. Never by request_id.
11. **Periodic time embedding** (Cai & Ye): +0.54% avg; never a trend term on a later test set.
12. **m = 96-128**; LoCalPFN insensitive beyond 100.
13. TabPFN-style local context (LoCalPFN, TabDPT): GPU-bound, ~100-feature pretraining: skip.
14. **Expectation check (TabReD 2406.19380)**: on 8 time-split industrial sets TabR ranks last (6.0), ModernNCA 5.6,
    XGB 2.9; HomeCredit TabR 0.8501 vs XGB 0.8670. A solo TabR matching XGB here would beat published results.
