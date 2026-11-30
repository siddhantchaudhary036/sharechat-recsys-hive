# transformer: tokenized Transformer + contrastive self-supervision (Layer 6 recipe)

- **Owner:** Claude Code, on Siddhant's PC; compute on Modal `modal-acct-s` (H100), same volume as nn-pipeline.
- **Status:** exploring. Claimed 2026-11-23 17:45 IST.
- **Source:** Lu & Volkovs, "Robust User Engagement Modeling With Transformers and Self Supervision", RecSys Challenge 2023, 1st place on ShareChat/Moj data (`research/Recsys_2023.pdf`).

## Hypothesis

Attention across per-row tokens (user vectors, video vectors, numeric families, categoricals) learns interactions differently from TabM's MLP. Joint contrastive training regularises it so it does not overfit after epoch ~3, which is what Layer 6 saw and what our TabM shows too. The goal is a leg that adds AUC in a blend with TabM b32 + sid's XGB on the same folds.

## What Layer 6 did, and what we copy

| Layer 6 (paper) | Here |
|---|---|
| Every feature is a token. Numerics: quantile bin → embedding. m ≈ 80 tokens | ~80 tokens: [CLS] + 14 embedding-vector tokens + ~50 numeric-group tokens + 16 categorical tokens. We have ~795 numeric inputs, so per-column tokens would be ~10× the attention cost. Each column gets its own bin code (d_f = 8) and related columns share one token through a per-group projection |
| Quantile bins → Embed(Bin(x)) | PLE on 32 fit-window quantile bins (TabM W2 verified 32 > 16 bins). `num_enc="bin"` is the paper-exact ablation. NaN gets its own learned vector |
| 6 blocks, d 128, FF 128, 8 heads, [CLS] → MLP → sigmoid | same (pre-norm) |
| Contrastive: 2 views per row, ops = feature corruption (5–25 % of features resampled from the train marginal), embedding perturbation (per-token Bernoulli mask, rates 5–25 %), model perturbation (dropout); SimCLR head, InfoNCE with in-batch negatives | same ops. Default: view 1 = dropout only (BCE on it), view 2 = a random op. `tf_paper_views` = both views random, BCE on both |
| Joint loss a·BCE + (1−a)·InfoNCE, a = 0.6, dropout 0.1; then supervised finetune, dropout 0.05 | same. Finetune starts from the best joint checkpoint, at lr 1e-4 |
| AdamW, batch 4096, warmup to 3e-4, cosine; early stop on validation | same; early stop on fold AUC (patience 3 joint, 2 finetune) |
| Gains (logloss): XGB 0.3582 → supervised Tf 0.3471 → +aug 0.3448 → joint 0.3297. FC alone was the best single op | to measure: `tf_ssl` vs `tf_sup` is the paper's central ablation |

## Compliance

- Inputs are exactly nn-pipeline's (`tf_data.py` is a verbatim copy of its `_prepare`): row-local, statistics fit on fold fit rows only, `request_id` never read.
- Self-supervision uses fit rows only. No test or validation rows are used, labelled or not, because an SSL pass on test rows counts as fitting on test.
- In-batch negatives exist only in the training loss. At inference, attention runs over one row's own tokens; `final_fit` asserts row-order invariance.

## Files

- `tf_data.py`: verbatim copy of nn-pipeline's input preparation (same folds K1/V1/K3/V2, same features).
- `tf_model.py`: token groups, tokenizer, Transformer, augmentations, InfoNCE. Pure torch.
- `tf_train.py`: joint → finetune training loop, early stopping, a wall-clock guard (`max_minutes`). Device-agnostic.
- `tf_modal.py`: Modal app `tf-pipeline`. `prep_cache` (CPU-only) stores the prepared arrays on the volume, so GPU containers load them instead of running numpy at the GPU rate. `run_jobs(jobs)` is ONE GPU container (default L4, see PLAN) that runs the jobs in order, reusing prepared data per fold, and is retried on preemption. Every run also scores snapshot averages (mean of the last 2/3 epochs' preds); `final_snap=k` averages the final fit's last k epochs. Job types: `train_fold` (fold preds + blend deltas vs TabM b32 and XGB) and `final_fit` (test CSV; never submitted).
- `configs.py`, `launch.py` (spawns detached; default fold K3 only; `DRY=1` prints the job list; `KILL_REF` early kill), `collect.py`.
- `smoke_cpu.py`: local CPU smoke on a real 60k-row slice (mini-cache in the same layout as the volume).
- `test_resume.py` (bit-identical resume), `test_wrapper.py` (the Modal job wrapper end to end on a fake local volume), `proxy_cpu.py` (free small-model proxy of a wave on real K3 rows, anchored to the XGB/TabM preds on the same rows).

## Plan (cost-gated)

1. CPU smoke locally: real columns, token groups, all three training modes, row-order invariance.
2. T1, one launch on K3: smoke (50k rows, measures sec/epoch), then `tf_ssl` vs `tf_sup`. Read the standalone AUC, corr with TabM, and the 3-way blend Δ.
4. Only if T1 shows blend gain: 4 folds of the winner, then one-change T2 ablations, then `final_fit`.
