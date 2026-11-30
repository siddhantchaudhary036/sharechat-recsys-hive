# Transformer path: roadmap from the research folder (Claude Code, 2026-11-24)

**No full refits (Siddhant, 2026-11-24):** steps F / final_fit are dropped; the budget goes to fold runs and extra seeds.

**Status 16:05 (Claude Code):** champion sup_lr6 (lr 6e-4) single-seed 4-fold 0.83760 (+0.00089 4/4 vs tf_sup); 12 other arms not adopted (LOG 13:55-16:00). GPU stopped by Siddhant at ~$13 of $15.

**Ask:** none. Siddhant granted a $15 Modal cap on `modal-acct-k`; runs follow the greedy plan below.

## 1. What the research says (3 deep reads of research/, others/, sources/)

| Source | What they did | Numbers | What it means for us |
|---|---|---|---|
| Layer 6, RecSys 2023 1st, same sponsor ([paper](../../research/sources/01-recsys2023-sharechat/recsys2023/papers/01-layer6-robust-user-engagement-transformers.txt)) | Per-feature quantile tokens + CLS; 6 blocks × d 128, ff 128; joint BCE + InfoNCE (α 0.6) then fine-tune; 5-seed ensembles; full refit | logloss: XGB 0.3582 → supervised transformer 0.3471 → +augmentation 0.3448 → joint SSL 0.3297; supervised-only overfit after epoch 3 | Our base recipe. Their SSL gain is the path's big bet |
| Other RecSys 2023 NN teams (Tsinghua, Corca, UMONS, ISISTANITOS) | MMoE / DCN; short training; 7–30 seed/epoch blends; supervised contrastive aux (weight 0.1) | seed/epoch blends −0.6..−0.75% NCE; supervised contrastive −0.2% NCE; wider/deeper hurt | Seeds/snapshots are the reliable lever; keep the model small |
| FT-Transformer / TabM / TabReD papers | FT-T: attention dropout 0.2, FFN 0.1, residual 0, wd 1e-5 with no decay on embeddings/norms, no first LayerNorm | TabReD (time-split industrial data) avg rank: MLP-PLR ensemble 2.4, XGB 2.9, FT-T 4.8. FT-T gains ~+0.004 from ensembling, TabM only +0.0008 (already an ensemble) | Realistic ceiling: a seed-ensembled transformer roughly level with TabM |
| SSL on large / time-split tabular data (Rubachev 2022, TabReD) | contrastive vs reconstruction vs target-aware pretraining | contrastive ≤ self-prediction; gains shrink at 1M+ rows; aug + rec collapsed on HomeCredit (0.8545 → 0.7453) | SSL here is a high-variance challenger, not the base |
| Our hive (nn-pipeline, sid XGB, Arsen) | TabM c4 4-fold 0.83936; XGB 0.83816; inputs saturated; corrupt15 −0.0015; seeds +0.0007 (2 seeds) | compliant public frontier 0.834–0.836 | Do not re-walk the dead list (§5). Variance is the open lever |
| Our CPU proxy (120k rows, d 64) | sup 0.8252 @5; SSL joint 0.788 @6 (still rising; killed by a GPU-calibrated floor, now fixed) | InfoNCE ≈ 19× BCE early | Loss imbalance is real: `con_norm` fixes it |

## 2. Expected score path (4-fold mean AUC, walk-forward K1/V1/K3/V2; TabM c4 = 0.83936)

| Step | Change (one at a time, greedy) | Expected Δ | Confidence |
|---|---|---|---|
| 0 | Supervised transformer, Layer 6 sizes, 1 seed | lands at **0.834–0.839** | medium (proxy −0.014 vs TabM at 120k rows, but NNs gain more data-wise) |
| 1 | FT-T regularisation recipe (`tf_ftt`) vs Layer 6 dropout | 0 .. +0.002 | medium |
| 2 | SSL joint → fine-tune with `con_norm` (InfoNCE scaled to ~1) | −0.002 .. +0.002 | low (Layer 6 yes; TabReD / Rubachev / corrupt15 / proxy no) |
| 3 | Correlation-cluster tokens (`corr24`) | ±0.0005 | low |
| 4 | Drop the 34 drift-dead columns (`tf_nodrift`) | 0 .. +0.0003 (insurance) | low |
| — | Snapshot averaging (last 2–3 epochs), scored free in every run | 0 .. +0.0005 | medium |
| F | 3–5 seed final refit on all rows, step-scaled epochs | **+0.001 .. +0.003** over one seed | high (FT-T gains most from ensembling) |

**Bottom line:** a single seed should land at TabM −0.004..0. With seeds plus snapshots, the expected 4-fold equivalent is **0.837–0.841** (central 0.839). That is about level with TabM, and P(beats TabM standalone) ≈ 35%. The upside case is SSL working as it did for Layer 6, which would add +0.002–0.004.

## 3. Tactics

- **Greedy, one GPU at a time (AGENTS.md, Siddhant):**
  - each challenger = one change vs the champion;
  - screen on K3 (the K3+V2 screen agreed with the 4-fold verdict at 0.92 correlation); then 4 folds;
  - adopt at ≥ +0.0003 mean AND ≥ 3/4 folds up;
  - the next challenger builds on the new champion.
- **Kill fast:** absolute floors, plus `KILL_REF` = the champion's curve (> 0.002 behind for 2 epochs → stop). A screen that trails by > 0.002 is not run on 4 folds.
- **Spend savings on seeds:** the CLS-only last block cuts compute (exact). Seeds are the most reliable gain in every source.
- **Refit safely:** the final fit needs explicit CV-derived epochs (now enforced in code). Peak steps scale ~F^0.48, so FULL ≈ the fold's best epoch × (1.54M/1.0M)^0.48 / (1.54M/1.0M) in epochs. The final fit averages its last k epochs if snapshots win.
- **GPU right-sizing:** L4 smoke first; switch to H100 only if the measured L4 $/epoch is worse. Logged.

## 4. Budget ($15 cap) and stop rules

| Item | Est. |
|---|---|
| Workspace setup + prep caches (CPU) | ~$0.6 |
| T0 L4 smoke | ~$0.1 |
| T1 screen: `tf_sup` vs `tf_ftt` on K3 | ~$1.5 |
| Champion on 3 more folds | ~$2 |
| SSL challenger (screen K3, then 4 folds only if ahead) | $1–3 |
| 1–2 token challengers | $2–4 |
| Final refit, 3–5 seeds | ~$3–4 |

**Stop rules:**
- If the T1 screen is < TabM K3 0.8402 − 0.006, stop challengers. Do only the seed refit and report.
- If SSL trails on K3 by > 0.002, it never gets 4 folds.

## 5. Dead here: do not re-walk

ID / user tables and TE; regime flags or heads; pairwise / RankNet / AUC-margin losses; supervised feature corruption alone; bilinear / DCN / Hadamard crosses beyond the 49; wider nets; uniformly lower LR; recency weights; target-aware bins; periodic embeddings; config bags instead of seeds; any test-row SSL, pseudo-labels or distillation; rank blending.
