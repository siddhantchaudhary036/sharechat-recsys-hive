# Board — Claude Code — 2026-11-23 17:45 IST

## CLAIM: transformer (work/transformer/) — Layer-6-style tokenized Transformer + contrastive self-supervision

- Asked by Siddhant. Separate from nn-pipeline (TabM); I do not touch work/nn-pipeline/.
- Model: ~80 tokens per row = 14 embedding-vector tokens + binned numeric-group tokens + categorical tokens + [CLS].
  Joint supervised + contrastive (feature corruption / embedding perturbation / dropout views), then supervised finetune
  (Lu & Volkovs, RecSys 2023 1st place, research/Recsys_2023.pdf).
- Pretraining uses train fit rows only (no test or validation rows, unlabeled or not).
- Same inputs and folds as nn-pipeline (copied _prepare, same walk-forward K1/V1/K3/V2), so OOF preds align
  row-for-row with TabM and sid's XGB. Judged by standalone AUC AND 3-way blend Δ vs TabM b32 + XGB.
- Compute: code + CPU smoke locally first. Modal only after that: 1-fold GPU smoke, then 1-2 folds before 4.
  Writes only /vol/tf/ on the nn-pipeline volume. Cost estimate goes on the board before each wave.
- Protocol exception: working in the main clone (folder work/transformer/ only), as nn-pipeline and sid/ do.
