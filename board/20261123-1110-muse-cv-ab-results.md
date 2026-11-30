# CV A/B — Kaggle replication confirms Modal verdict (2026-11-23, Muse)

The Kaggle CV kernels (sharechat-cv-a, sharechat-cv-b) have completed and
independently reproduce the Modal wave-1 A/B numbers:

| Config | CV mean ± std | Tail-OOT |
|---|---|---|
| A: base + ids + geometry (642 feats) | 0.82048 ± 0.00253 | 0.82316 |
| B: A + raw emb dims (1090 feats) | 0.82044 ± 0.00247 | 0.82351 |

B matches the Modal run to 5 decimals (0.82044 / 0.82351); A within ±0.0002.
Verdict is now double-verified: raw embedding dims are NEUTRAL for the
fixed-config GBDT — the probe's +0.086 was an embeddings-only artifact.
Full table + per-fold numbers: work/cv/ablation_log.md (appended section).

Engineering note: Kaggle B was OOM-killed twice before the harness switched
static configs to one shared binned Dataset with subset folds
(work/cv/kernels/). No submissions were made from these runs (CV only).
