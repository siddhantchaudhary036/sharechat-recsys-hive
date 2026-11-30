# Plan: CatBoost next to the XGBoost champion + an embedding pass for both GBDTs

Budget: **$5 on Modal `modal-acct-b`**, one GPU (L4) container at a time, every unit checkpointed.
Rates: L4 container ≈ $1.37/h (GPU $0.80 + 4 CPU + 32 GB). CPU builds ≈ $1.8/h (16 CPU / 128 GB), minutes only.
Final fit is NOT in this budget.

## Goal and metric
Maximise the **blended 4-fold CV AUC** of XGB champion + CatBoost, by making CatBoost *good and different*.
Per fold, both models score the same validation rows. Logged per CatBoost config:
- standalone AUC; Pearson corr of logits and Spearman corr vs the XGB champion's fold predictions;
- blend AUC (logit average) at w_cb ∈ {0.2..0.6};
- the honest blend: w chosen leave-one-fold-out (on the other 3 folds), then scored on the held-out fold.
Keep rule for blend steps: mean Δ(honest blend) ≥ +0.0001 and ≥ 3/4 folds up (Siddhant's rule). Screens on K3+V2 first
(best sign agreement with the 4-fold verdict in nn-pipeline's audit), 4-fold confirmation only for screen winners.

## Evidence used (research/solutions-playbook.md, research-findings.md, web)
- KKBox 1st: GBDTs on different feature sets, blended (+0.15%); the gain came from feature-set diversity.
- Logit-space averaging beat probability averaging (CPMP TalkingData; 4 Idiots Avazu). Fixed or near-equal weights are as good as tuned ones.
- WeChat 2021: multi-K k-means clusters + PCA of embeddings as GBDT inputs.
- CatBoost: ordered target statistics on categoricals (has_time=True for time order) are its main difference from XGB, which
  uses no ID columns in our champion. Native `embedding_features` (LDA + kNN projections) may be CPU-only; one cheap check.
- Our own evidence: ID encodings add nothing to XGB (W1), but they could still *de-correlate* a second model.

## Steps (sequential; spend checked after each)
0. **CPU, ≈ $0.3:** new feature blocks on K1/V1/K3/V2:
   `cat_codes_usable` (raw string codes, 20 cols), `emb_pca` (PCA fit on the fit window, 8 comps per embedding set = 112),
   `emb_km` (MiniBatchKMeans on L2-normalised concatenated user / video embeddings, k = 64 and 512, fit on the fit window
   = 4 cluster-ID columns), `emb_km_te` (out-of-block TE of those 4 cluster IDs, for XGB), `emb_xstats` (row stats over
   the 49 cross dots: max, argmax, mean, std, top-2 gap).
1. **One L4 container, ≈ $0.8:** (a) re-fit the XGB champion on 4 folds with **model saving** (booster files per
   fold × seed on the volume: the "weights" for the blend lab); (b) CatBoost baseline on the same features as XGB, 4 folds,
   with blend metrics. Includes a 1-fold timing smoke first.
2. **Embedding pass on XGB, ≈ $0.9:** one block at a time vs the XGB champion (K3+V2 screen, then 4 folds):
   emb_km_te, emb_pca, emb_xstats.
3. **CatBoost diversity screens, ≈ $1.4 (K3+V2, one change each vs the CatBoost baseline, judged by honest blend):**
   + native categoricals (cat_codes_usable, ordered CTR); + k-means cluster IDs as categoricals; + raw 448 embedding
   dims (XGB dropped them); depth 6 vs 10; Depthwise growth.
4. **Optuna (if budget remains), ≈ $0.8:** CatBoost HP on K3+V2, objective = blended AUC with fixed w = 0.4.
5. **4-fold confirmation, ≈ $0.5:** the best CatBoost config, honest LOFO-weight blend vs XGB alone.

Stop rule: if cumulative spend reaches $4.6, skip to step 5 with the best config so far.
Outputs: `out/sid/blend_lab_state.json`, results on the volume (`results/CV`, `models/`), LOG entry + board post at the end.

## Results so far (K3+V2 screen; XGB champion 6c981dcf: K3 0.84071, V2 0.84086)
| step | run | AUC | corr(logit) | honest blend Δ vs XGB | note |
|---|---|---|---|---|---|
| s1 | cb_base (XGB features, lr .08, depth 8) | 0.83838 | 0.9704 | +0.00002 (1/2) | weaker twin of XGB, best w 0.1 |
| s3 | cb_cats (+20 ID cats, ordered CTR) | 0.83269 | **0.9364** | −0.00007 (0/2) | decorrelates, overfits (44 iters) |
| s3 | cb_km (+cluster IDs as cats) | 0.83844 | 0.9723 | +0.00002 (1/2) | |
| s3 | cb_raw (+448 raw emb dims) | 0.83810 | 0.9669 | +0.00006 (2/2) | |
| s3 | cb_d6 / cb_d10 | 0.83874 / 0.83774 | 0.9724 / 0.9637 | +0.00003 / +0.00005 | |
| s3b | cb_cats_c1 (cats, max_ctr_complexity 1) | 0.83820 | 0.9687 | +0.00004 (2/2) | no-cross tames overfit |
| s3b | **cb_cats_c1_lr03** (same, lr .03) | **0.83912** | 0.9719 | **+0.00010 (2/2)** | best w 0.2, 2092 iters |
| s2 | XGB + emb_pca | 0.84088 | — | +0.00010 vs champion (2/2) | standalone XGB gain |
| s2 | XGB + emb_km_te | 0.84085 | — | +0.00006 (2/2) | |
| s2 | XGB + emb_xstats | 0.84075 | — | −0.00003 (0/2) | dead |
Spend after s3b: $1.75 / $5.
| s4 | cb_lr03 (no cats, lr .03) | 0.83914 | 0.9743 | +0.00008 (2/2) | LR is most of the gain |
| s4 | cb_raw_lr03 / cb_cats_c1_raw_lr03 | 0.83871 / 0.83887 | 0.9676 / 0.9735 | +0.00007 / +0.00007 | raw dims don't stack |
| s4 | XGB + emb_pca + emb_km_te | 0.84094 | — | +0.00015 vs champion (2/2) | |

## 4-fold verdicts (K1, V1, K3, V2; spend after s5 $3.00)
- **XGB + emb_pca: +0.00010, 4/4 up → KEEP** (new XGB 1771ead8, mean 0.83998). emb_km_te on top: +0.00002 → reject.
- CatBoost cb_cats_c1_lr03 (CB 0.83814 alone), logit blend vs XGB+pca, weight picked leave-one-fold-out (= 0.20 on every fold):
  **+0.00011 vs XGB+pca (4/4 up); +0.00020 vs the old champion (4/4 up).** Adding cb_lr03 to the CB side: +0.00011 (no extra).
- Error correlation stayed 0.96–0.97 for every usable CatBoost; the only big decorrelation (ID cats with crosses, 0.936) overfit.
- s6 screens (K3+V2): cb_cats_c1_lr015 CB 0.83969, blend vs XGB+pca +0.00018; cb_cats_c1_d10_lr03 +0.00011 (depth adds nothing).
- **s7 4-fold: cb_cats_c1_lr015 (lr .015, 8000 rounds, od 300, ~5000 iters) blended at w≈0.25 (LOFO-picked 0.20–0.25):
  +0.00014 vs XGB+pca (4/4 up), +0.00024 vs old champion (4/4 up).** Spend $3.58.
- Optuna skipped: the CatBoost gain came entirely from LR; a 5–6 trial TPE on 2 folds (≈ $1) can't resolve differences
  under the ~0.00003 seed noise. Remaining budget went to the LR halving (s8, lr .008).
