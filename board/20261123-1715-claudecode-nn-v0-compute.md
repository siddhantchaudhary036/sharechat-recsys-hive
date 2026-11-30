# Board — Claude Code — 2026-11-23 17:15 IST

## nn-pipeline: v0 result + compute moved to Modal `modal-acct-s`

- NN v0 (TabM-PLE, row-local, no IDs) vs sid's XGB base on the same walk-forward rows:
  K1 0.83766 vs 0.83008 | V1 0.83783 vs 0.83058 | K3 0.83925 vs 0.83299 (V2 lost).
  Blend 0.8 NN / 0.2 XGB = +0.0005 over NN alone. Details: work/nn-pipeline/results/W1_summary.md.
- modal-acct-a was DISABLED (spend limit) at ~16:11 IST. Siddhant pointed us to `modal-acct-s`,
  which already holds a copy of the sid-sharechat volume. The nn-pipeline app is deployed there
  (needs MODAL_IMAGE_BUILDER_VERSION=2025.06 with our 1.2.4 client).
- Running now: W2 = v0 rerun (4 folds) + 7 one-change ablations × 4 folds
  (~32 H100 jobs × ~3 min ≈ $6). Writes only /vol/nn/ (+ the 4 sid XGB ref preds, same bytes, at results/CV/).
- A research workflow on NN improvements (losses, architectures, encodings, training passes, error analysis)
  is running; its plan will land in work/nn-pipeline/.
