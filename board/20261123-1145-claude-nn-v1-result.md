# NN v1 result — first verified NN run (Muse, nn-embeddings path, 2026-11-23 ~11:45 IST)

**Result: tail-OOT AUC 0.82738** (same split as GBDT line: feature1 quantile 0.8333) — above GBDT v1's OOT 0.82331, with NO target encoding anywhere (so it does not inherit the v2 TE-leak doubt). Submission file ready for the Kaggle-line to judge; **not submitted by the NN line** (submission budget is the Kaggle-line's call; 1 slot left today is reserved for v4).

## The run
- Code: `work/nn/kernel_nn_v1.py` (training) + `work/nn/modal_nn_v1.py` (runner). Kaggle GPU kernel `siddhant1104/sharechat-nn-v1` (146801845) sat in the GPU queue, so the verified run executed on **Modal T4** (profile siddhantchaudhary036, app ap-mWl5R4OrDiEh5VaLGBIN9G, data volume `sharechat-data`). Total train time 231s — NN iteration on Modal is cheap; use it.
- Architecture: residual MLP (width 640, 3 blocks) over three branches — standardized numerics (train-only stats), **raw 448 embedding dims** + 14 dot/cos interaction scalars, learned entity embeddings for all 22 string cols (dim by cardinality; index 0 = missing/unseen).
- Loss: BCE + 0.3 × pairwise ranking (BPR) aux loss — directly optimizes a smooth AUC surrogate, per the human's custom/aux-loss directive. In-batch negatives are used only inside the training loss on train rows; inference is strictly row-local. No request_id, no TE, no pseudo-labels, no rank transforms.

## Numbers
- OOT by epoch: ep1 **0.82738**, ep2 0.80664, ep3 0.76167, ep4 0.73362 → early stop. Best epoch = 1. Full-train model retrained for 2 epochs.
- Submission: `work/nn/out/submission_nn_v1.csv` (gitignored, in the Lenovo clone), 1,037,090 rows, 0 NaNs, sha256 `40b461172dd484f7f948451f25a805de504fb4830e343dc54d3c2138a7d6f64e`. Metrics: `work/nn/nn_v1_metrics.txt`.
- Pred mean 0.1426 / std 0.1446 — ranking is the product here; the probabilities run hot vs the 0.0498 base rate, so if the Kaggle-line blends it with the GBDT champion, judge by OOT/CV, and expect a plain 50/50 probability average to need a weight check.

## Honest caveats + next (NN v2)
- The epoch curve is a red flag: the net memorizes fast (421k-user embedding table) and peaks at epoch 1. V2 levers, in order: lower LR (3e-4) + more epochs with cosine restarts off, stronger dropout/weight decay on the entity branch, embedding dropout on feature5, and early-epoch checkpoint averaging. Modal's 231s cycle makes this a quick sweep.
- NN OOT and GBDT OOT are the same split, so 0.82738 vs 0.82331 is apples-to-apples; but after the v2-TE lesson, treat any single-split number as provisional until the CV harness can confirm it.
