# Solutions playbook: what past winners did, and what it means for us

_Claude Code, 2026-11-23. Built from the curated library in `research/sources/` (catalog: [sources/INDEX.md](sources/INDEX.md)).
Extends, and in places corrects, [research-findings.md](research-findings.md) and [similar-competitions-review.md](similar-competitions-review.md) (see §8).
All gains below are estimates from the cited evidence unless marked "measured"; none is verified on our folds._

**Ask:** how do we reach a high, prize-eligible score from here (NN 0.83936 CV, XGB 0.83816 CV, no public read for either)?

**Answer:** the library says the remaining compliant gains are variance reduction and refit hygiene, not new features.
- Banned context was worth +0.02 to +0.12 AUC in comparable competitions. Our compliant ceiling is far lower than the public LB pack.
- Compliant winners got their last +0.001 to +0.004 from three things: diverse bags, a GBDT+NN blend, and a correct full-data refit.
- Our biggest gap is not on the model side. Neither walk-forward leg has a public score, and sid's best XGB has no test predictions at all.

---

## 1. TL;DR: top-10 compliant moves, ranked

Cost assumes Modal is serial and has a spend cap, so zero-GPU items come first.

| # | Move | Tag | Evidence | Expected gain | Cost |
|---|---|---|---|---|---|
| 1 | Get one public read each for NN final_fit `nn_b32k32_e3` and an XGB 8d31351f final_fit | [validation] | Arsen: local temporal 0.8417 vs public 0.8351 ([README](sources/00-sharechat-kaggle/sharechat/code/arsen123__sharechat-row-local-reproduction-modules/README.md)); our v2 OOT 0.873 vs public 0.796 (LOG) | 0 AUC; calibrates CV to public | 2 human slots; ~15 GPU-min for the XGB final_fit |
| 2 | **Config-diverse NN bag**: equal-weight logit mean of OOF preds already on the volume (b32, b32_k32, b64, b32_drop25, c4_reg, c4_sidnum, noemb) | [NN][blend] | KKBox 1st: a 5-bag with different hyperparameters beat a 5-bag with the same hyperparameters, 0.73716 vs 0.73341 private ([paper T2](sources/04-kaggle-ctr/kkbox-wsdm2018/papers/bai-fan-1st-field-aware-deep-embedding-gbdt.txt)); WBDC 1st: diversity in training regime beat diversity in architecture ([note](sources/02-short-video/wbdc2021/writeups/01-chenghuige-pikachu2.md)); Arsen's blend mixes TabMs at 32/48/64 bins ([reproduce_current.py](sources/00-sharechat-kaggle/sharechat/code/arsen123__sharechat-row-local-reproduction-modules/reproduce_current.py)) | +0.0002..+0.0006 over c4 2-seed (measured 2-seed gain is +0.0007) | CPU minutes for the CV check; final = 1 full fit per member config |
| 3 | XGB final_fit with the round count extrapolated from fold best_iters | [XGB][validation] | CPMP (IEEE): regress log(best rounds) on log(train size) ([note](sources/05-anon-tabular/ieee-fraud-detection/writeups/2-cpmp-giba-team.md)); CPMP (TalkingData): 1.2x rounds was best of 1.0-1.3 ([note](sources/04-kaggle-ctr/talkingdata-2018/writeups/06-CPMP-solo.md)); refit gave +0.0006 (LGB) and +0.0022 (XGB) ([18th](sources/04-kaggle-ctr/talkingdata-2018/writeups/18-silogram-bojan-team.md)) | +0.0003..+0.002 on test vs the V2-fold model | 0 extra compute |
| 4 | XGB: slow and regularised. eta 0.03, depth 6 (also 5), mcw 20, subsample 0.85, colsample 0.7, λ 10, ES 150 | [XGB] | Arsen's compliant d5 XGB scored 0.83397 public on these settings ([train.py](sources/00-sharechat-kaggle/sharechat/code/arsen123__sharechat-row-local-reproduction-modules/train.py)); AmEx 2nd: a very high min-leaf is what aligned CV with LB ([note](sources/05-anon-tabular/amex-default-prediction/writeups/2-junehomes.md)); KKBox 1st: very strong L2 ([note](sources/04-kaggle-ctr/kkbox-wsdm2018/writeups/01-lystdo-bing-bai.md)) | +0.0005..+0.0015 XGB alone; less in blend | 4 folds x ~3x rounds |
| 5 | XGB 5-seed plus feature-set bag (with/without emb_cross, denoise, rowstats) | [XGB][blend] | sid W0 measured 5-seed bagging at about +0.003 on base ([path review](path-review-20261123.md)); KKBox 1st: 3 GBDTs on different feature sets gave +0.15% ([paper T2](sources/04-kaggle-ctr/kkbox-wsdm2018/papers/bai-fan-1st-field-aware-deep-embedding-gbdt.txt)); IEEE 5th: a plain average of 4 near-identical LGBs gave a big gain ([note](sources/05-anon-tabular/ieee-fraud-detection/writeups/5-lions-hakubishin3.md)) | +0.0005..+0.003 XGB alone | 5-15 fits |
| 6 | Blend in logit space; then segment weights (top-author vs rest) fit on OOF | [blend] | CPMP: the logit mean beat the probability mean ([note](sources/04-kaggle-ctr/talkingdata-2018/writeups/06-CPMP-solo.md)); 4 Idiots: logit-space average of 20 FFMs ([note](sources/04-kaggle-ctr/avazu-2015/writeups/01-4idiots-forum-QA.md)); IEEE 1st: the best model differs by segment ([note](sources/05-anon-tabular/ieee-fraud-detection/writeups/1-deotte-yakovlev.md)); our NN PLAN §2.10: the residual sits in top-author rows | +0.0001..+0.0004 | CPU only |
| 7 | 3-input logistic stacker [logit_nn, logit_xgb, top_author] scored leave-one-fold-out | [blend] | TalkingData 3rd: a level-2 stack was the biggest single gain, +0.0005/+0.0006 ([note](sources/07-kaggle-writeups/talkingdata-adtracking-fraud-detection/writeups/3-bestfitting.md)); against: stacks overfit at Home Credit 2nd and AmEx 2nd ([HC](sources/05-anon-tabular/home-credit-default-risk/writeups/2-ikiri-ds.md), [AmEx](sources/05-anon-tabular/amex-default-prediction/writeups/2-junehomes.md)) | +0.0002..+0.0005 (NN PLAN measured LR stack +0.0005 for v0) | CPU only |
| 8 | Final NN with 6-8 seeds of each bag member (already planned) | [NN] | TabM: a deep ensemble of 5 TabMs beats a single one ([paper](sources/06-nn-methods/tabular-dl/papers/gorishniy2024-tabm.txt)); KKBox 1st: never submit a single NN ([note](sources/04-kaggle-ctr/kkbox-wsdm2018/writeups/01-lystdo-bing-bai.md)) | +0.00035 at 4 seeds, +0.0005 at 8 (PLAN 1/M model) | final_fit only |
| 9 | Within-train time-consistency screen: single-feature model on K1 fit rows, scored on the last 24h; drop features that flip | [validation] | IEEE 1st dropped the features that failed this test ([notebook](sources/05-anon-tabular/ieee-fraud-detection/notebooks/cdeotte__xgb-fraud-with-magic-0-9600/xgb-fraud-with-magic-0-9600.ipynb)); RecSys 2023 9th: dropping drifting features closed the local-vs-LB gap ([paper](sources/01-recsys2023-sharechat/recsys2023/papers/09-upstage-lightweight-boosting-adversarial-validation-2310.03778.txt)) | 0..+0.001, mostly private-LB insurance | about 1h CPU |
| 10 | Contrastive joint loss (BCE + NT-Xent on corrupted views), already the `work/transformer` claim | [NN] | Layer 6 (RecSys 2023 1st, same sponsor): joint loss 0.3297 vs supervised+augmentation 0.3448 vs tuned XGB 0.3582 logloss ([paper T2/T3](sources/01-recsys2023-sharechat/recsys2023/papers/01-layer6-robust-user-engagement-transformers.txt)) | unknown, high variance; our augment-only corrupt15 lost −0.0015, which matches Layer 6's "augmentation alone < joint" | 2x training; GPU |

Order of play: 1 and 3 together (one XGB final_fit), then 2, 6 and 7 (CPU only), then 4 and 5 (GPU, serial), with 8 at final_fit.

---

## 2. What produced top scores, and how much of it we may use

### 2.1 Banned for us, and how big it was

| Competition | Banned-for-us lever | Measured size |
|---|---|---|
| RecSys 2024 (EB-NeRD, AUC) | future and impression-window info | 1st place lost 0.117 test AUC without it; the top-5 lost 0.020 to 0.117 ([overview T3](sources/03-recsys-challenges/2024-ebnerd/papers/overview-recsys2024-challenge-2409.20483.txt), [1st slides](sources/03-recsys-challenges/2024-ebnerd/writeups/1-team-D-kfujikawa-slides.md)) |
| KKBox 2018 (AUC) | play-count statistics over train+test | basic 0.67284 vs +stats 0.70885 = +0.036 ([8th T5](sources/04-kaggle-ctr/kkbox-wsdm2018/papers/ludewig-jannach-8th-wsdmcup2018.txt)); 3rd place called "time to next play" the main hack ([note](sources/04-kaggle-ctr/kkbox-wsdm2018/writeups/03-vasiliy-rubtsov.md)) |
| TalkingData 2018 (AUC) | next-click deltas and counts over test rows | the core of every top-10 model ([1st](sources/04-kaggle-ctr/talkingdata-2018/writeups/01-flowlight-komaki.md)); computing on the test supplement alone moved one model 0.9800 → 0.9813 ([note](sources/04-kaggle-ctr/talkingdata-2018/writeups/34-50-55-84-others.md)) |
| WBDC 2021 | word2vec fit on test-day impressions | +2.8% offline ([1st](sources/02-short-video/wbdc2021/writeups/01-chenghuige-pikachu2.md)) |
| Outbrain 2017 | competing ads in the same display; future views | top features of 2nd and 3rd ([2nd](sources/04-kaggle-ctr/outbrain-2017/writeups/02-brain-afk.md)) |
| Santander 2019 | value counts over train + real test | 0.910 → 0.921 LB ([1st](sources/05-anon-tabular/santander-customer-transaction/writeups/1-fl2o-silogram.md)) |
| Porto 2017 | DAE fit on train+test | train-only costs about 0.0006 gini ([1st](sources/05-anon-tabular/porto-seguro/writeups/1-michael-jahrer.md)) |
| This competition | request context | about +0.05 self-reported; compliant self-reports cluster at 0.8276-0.8353 ([759267](sources/00-sharechat-kaggle/sharechat/writeups/discussions/759267-leaderboard-review-clearing-non-compliant.md)) |

**Reading:** in every recsys/CTR comparable, the cross-row or future lever was worth 10x to 100x the last compliant gain. The compliant top is a tight band. Arsen's best compliant blend is 0.83537 public.

### 2.2 Compliant patterns that recur among winners

1. **GBDT + NN blend whose predictions correlate at about 0.92.**
   - KKBox: +0.004 to +0.0049 over the best GBDT bag ([paper](sources/04-kaggle-ctr/kkbox-wsdm2018/papers/bai-fan-1st-field-aware-deep-embedding-gbdt.txt)).
   - Porto 2nd: one LGB plus one NN, plain average, got nearly all of the score; 9 more models added +0.0003 ([note](sources/05-anon-tabular/porto-seguro/writeups/2-xiaozhouwang-team.md)).
2. **Bags across seeds, feature subsets, data windows and hyperparameters.** This is cheaper and safer than stacking ([KKBox 3rd window shifts +0.005](sources/04-kaggle-ctr/kkbox-wsdm2018/writeups/03-vasiliy-rubtsov.md), [TalkingData 8th](sources/04-kaggle-ctr/talkingdata-2018/writeups/08-09-11-13-others.md)).
3. **Exact-round or scaled full refit** after time-split tuning:
   - EB-NeRD: retraining on the latest week gave +0.010 test AUC on every model ([slides](sources/03-recsys-challenges/2024-ebnerd/writeups/1-team-D-kfujikawa-slides.md));
   - TalkingData: 1.2x and 1.9x the early-stopped round count.
4. **Drop memorising IDs.** EB-NeRD dropped static article IDs. TalkingData 1st dropped raw IDs and gained 0.9821 → 0.9828 ([1st](sources/04-kaggle-ctr/talkingdata-2018/writeups/01-flowlight-komaki.md)). We already do this.
5. **User-to-item affinity as dot products of embeddings.**
   - ShareChat production: the dot of the candidate with the mean of the last 20 items. Removing it hurt the NN more than CatBoost ([FIRE23 §4.2.1](sources/01-recsys2023-sharechat/sharechat-papers/papers/2312.01760-gbdt-vs-neural-rankers-sharechat-FIRE23.txt)).
   - Wantedly (RecSys 2020 3rd): BERT user/author dot features ([slides](sources/03-recsys-challenges/2020-twitter/writeups/3-wantedly-slides.md)).
   - We already have this: the 49 crosses, measured at +0.0054.
6. **Denoise quantised numerics** (divide by the grid step).
   - RecSys 2023 9th: 6.265 → 6.219 NCE ([paper T1](sources/01-recsys2023-sharechat/recsys2023/papers/09-upstage-lightweight-boosting-adversarial-validation-2310.03778.txt)).
   - AmEx used floor(x·100) ([1st](sources/05-anon-tabular/amex-default-prediction/writeups/1-daishu-jxzly.md)).
   - We have this: sid `denoise` block; NN `c4_sidnum`, which was neutral.
7. **NN ≈ GBDT at our scale.**
   - ShareChat's own video-play AUC: MMoE 0.7903 at 20M rows vs CatBoost 0.7876 at 18M. The NN pulls ahead only at 300M-9B rows (0.8048-0.8065 vs 0.7907-0.7912) ([FIRE23 T3](sources/01-recsys2023-sharechat/sharechat-papers/papers/2312.01760-gbdt-vs-neural-rankers-sharechat-FIRE23.txt)).
   - TabReD (industrial, time-split): MLP-PLR and GBDT are the best models; DCNv2, ResNet and retrieval models are no better than an MLP ([paper](sources/06-nn-methods/tabular-dl/papers/tabred-2406.19380.txt)).

---

## 3. NN backlog (work/nn-pipeline)

Status key: **DONE** = run and logged; **PLAN** = already in [work/nn-pipeline/PLAN.md](../work/nn-pipeline/PLAN.md); **NEW** = not in configs.py or PLAN.md.

| Item | Status | Knob / sketch | Evidence |
|---|---|---|---|
| PLE bins 32 (kept), k32 (kept), b64 / drop25 / c4_reg (+0.0001, 4/4) | DONE W2-W4 | `n_bins`, `k`, `dropout` | [TabM](sources/06-nn-methods/tabular-dl/papers/gorishniy2024-tabm.txt), [PLR](sources/06-nn-methods/tabular-dl/papers/gorishniy2022-numerical-feature-embeddings-plr.txt) |
| IDs, pairwise aux, corrupt15, bilinear, EMA, eng2, sid blocks | DONE: all discard | — | consistent with [EB-NeRD ID drop](sources/03-recsys-challenges/2024-ebnerd/writeups/1-team-D-kfujikawa-slides.md) |
| **Config-diverse bag** from existing OOFs | **NEW** | `collect.py`: for each fold, load `<cfg>__<fold>_va.npy` for {b32, b32_k32, b64, b32_drop25, c4_reg, c4_sidnum, noemb}, average logits with equal weights, AUC vs b32_k32 alone. Keep the bag if it gains ≥0.0003 on 3/4 folds | KKBox T2 (different hyperparameters > same, +0.0037 private); [WBDC 1st](sources/02-short-video/wbdc2021/writeups/01-chenghuige-pikachu2.md); [KKBox 1st](sources/04-kaggle-ctr/kkbox-wsdm2018/writeups/01-lystdo-bing-bai.md): averaging models with and without a high-importance, no-gain feature gave a clear boost |
| WSD schedule, per-member batches, TabM adapter init, beta2, tie-aware PLE edges | PLAN Wave A/B | see PLAN | PLAN cites RealMLP/TabM |
| **Target-aware PLE bins** (tree-based edges) | **NEW** (PLAN only re-spends tied bins) | `compute_bins(X_fit, n_bins=32, y=y_fit, regression=False, tree_kwargs={'min_samples_leaf': 500})`, which is how Arsen does it ([tabm_train.py](sources/00-sharechat-kaggle/sharechat/code/arsen123__sharechat-row-local-reproduction-modules/tabm_train.py)); fit on fit rows only | [PLR paper §target-aware bins](sources/06-nn-methods/tabular-dl/papers/gorishniy2022-numerical-feature-embeddings-plr.txt). Expected ±0.0003; also a bag-diversity member |
| Periodic (PLR-lite) embeddings as a bag member | **NEW** | `PeriodicEmbeddings(n, d, lite=True, frequency_init_scale=0.02)`, Arsen's `--periodic` | [TabReD: MLP-PLR among the best](sources/06-nn-methods/tabular-dl/papers/tabred-2406.19380.txt); value is mainly diversity |
| Snapshot / EMA / fixed-epoch refit | PLAN A0 | — | [snapshot](sources/06-nn-methods/ensembling/papers/snapshot-ensembles-1704.00109.txt), [SWA](sources/06-nn-methods/ensembling/papers/swa-1803.05407.txt) |
| XGB distillation, out-of-block soft labels | PLAN C2 | ceiling ≤ +0.00025 (PLAN 2.1) | AmEx 14th: NN equal to LGB, +0.002 blend ([note](sources/05-anon-tabular/amex-default-prediction/writeups/14-deotte-transformer-distillation.md)); [Hinton](sources/06-nn-methods/tabular-dl/papers/hinton2015-knowledge-distillation.txt) |
| GBDT OOF as an NN *input* | NEW, low | needs leak-free OOF for every fit row (out-of-block, as in C2). KKBox 1st refused to stack because time-ordered OOF does not match test-time predictions | AmEx 5th: +0.003 LB on 2 transformers ([note](sources/05-anon-tabular/amex-default-prediction/writeups/5-team-visa.md)) |
| XGB leaf indices as NN categoricals (diversity leg) | NEW, low | 30-50 trees of depth 6 fit on fit rows; leaf id → embedding d 8 | Criteo 1st: +0.001 logloss ([note](sources/04-kaggle-ctr/criteo-2014/writeups/01-3idiots-forum-QA.md)); Outbrain 3rd: no single-model gain, but the with/without average gained ([note](sources/04-kaggle-ctr/outbrain-2017/writeups/03-three-data-points.md)) |
| DAE swap-noise pretraining (train only) | skip | corrupt15 lost −0.0015; TabReD says pretraining recipes mostly do not transfer to time-split industrial data | [Porto 1st](sources/05-anon-tabular/porto-seguro/writeups/1-michael-jahrer.md), [Rubachev](sources/06-nn-methods/tabular-dl/papers/rubachev2022-pretraining-objectives-tabular.txt) |
| SCARF / VIME inside TabM | skip (PLAN rejects) | transformer path owns SSL | [VIME](sources/06-nn-methods/tabular-dl/papers/yoon2020-vime-self-supervised-tabular.txt) |
| DCN-v2 / GDCN / FinalMLP heads | skip (PLAN rejects) | bil16 failed −0.00048 | [TabReD](sources/06-nn-methods/tabular-dl/papers/tabred-2406.19380.txt), [DCN-v2](sources/06-nn-methods/ctr-models/papers/dcn-v2-2008.13535.txt), [GDCN](sources/06-nn-methods/ctr-models/papers/gdcn-2311.04635.txt), [FinalMLP](sources/06-nn-methods/ctr-models/papers/finalmlp-2304.00902.txt) |
| LibAUC / AUC-margin loss | skip | pair03 lost −0.00025; the paper's setting is medical images | [LibAUC-DAM](sources/06-nn-methods/training/papers/libauc-dam-2012.03173.txt) |
| One-epoch / multi-epoch fixes (frequency-adaptive LR) | not applicable | the mechanism is sparse ID tables, and we have none (best epoch is 3-4) | [one-epoch](sources/06-nn-methods/training/papers/one-epoch-overfitting-2209.06053.txt), [Pinterest](sources/06-nn-methods/training/papers/multi-epoch-embeddings-pinterest-2505.05605.txt) |

---

## 4. XGBoost backlog (sid/sid_xgb_modal.py)

Current state, from the path review: champion 8d31351f (base + emb_cross, raw dims dropped) is 0.83816. eta 0.1, depth 8, mcw 5, colsample 0.5, λ 10. **W5 (low LR, bagging), Optuna and W6 final_fit never ran, so there are no test predictions** ([path-review](path-review-20261123.md)).

Do these in order. Each one is a config change unless noted.

1. **final_fit 8d31351f (W6).**
   - Set `cfg["rounds"]` from the 4 fold best_iters: fit log(best_iter) on log(F) over F = 0.6/0.8/1.0/1.15M and extrapolate to N = 1.54M. Cross-check against 1.2 × best_iter(V2) ([CPMP IEEE](sources/05-anon-tabular/ieee-fraud-detection/writeups/2-cpmp-giba-team.md), [CPMP TD](sources/04-kaggle-ctr/talkingdata-2018/writeups/06-CPMP-solo.md)).
   - Use seeds [0..4].
   - This unblocks TL;DR #1.
2. **W5 slow LR plus Arsen regularisation:**
   - `params=dict(eta=0.03, max_depth=6, min_child_weight=20, subsample=0.85, colsample_bytree=0.7, reg_lambda=10)` with `es=150`.
   - Then the same at depth 5 and depth 7.
   - Arsen blended d5 (weight .3) and d8 (weight .15), so keep both depths as bag members ([final_blend.py](sources/00-sharechat-kaggle/sharechat/code/arsen123__sharechat-row-local-reproduction-modules/final_blend.py)).
3. **min_child_weight sweep** {20, 100, 300} at the step-2 winner. Evidence: AmEx 2nd ([note](sources/05-anon-tabular/amex-default-prediction/writeups/2-junehomes.md)) and TalkingData 6th, where a leaf needed at least one positive ([note](sources/04-kaggle-ctr/talkingdata-2018/writeups/06-CPMP-solo.md)).
4. **Seed and feature-set bag** (TL;DR #5):
   - 5 seeds × {8d31351f, 8d31351f+denoise+rowstats, 8d31351f with raw dims}.
   - Averaging a feature that has high importance but no CV gain is still a legitimate bag member ([KKBox 1st](sources/04-kaggle-ctr/kkbox-wsdm2018/writeups/01-lystdo-bing-bai.md)).
5. **Time-consistency screen** (TL;DR #9):
   - For each of the top ~150 features by gain, fit XGB depth 3 on K1 fit rows with that feature alone; score on the last 24h of train.
   - Drop a feature if its fit-AUC > 0.55 and its late-AUC < 0.5; a sign flip marks it.
   - Re-run one config.
6. **Optuna last**, ≤ 40 trials on one fold, then confirm on 4 folds. Evidence that tuning is a small lever: TalkingData 34th (Bayesian search ≈ random search) and AmEx 2nd (the complex models failed) ([TD](sources/04-kaggle-ctr/talkingdata-2018/writeups/34-50-55-84-others.md)).
7. **Skip:**
   - DART: KKBox found no blend gain over gbdt, and AmEx needed 17k rounds.
   - Native ID categoricals: W1 was all neutral, and LGB with native ID categoricals capped at 38-69 trees.
   - Negative down-sampling: it is a speed trick for 100M+ rows; we have 1.5M.

---

## 5. Validation, refit and blending lessons

- **Validation.**
  - Make the validation look like the test, and check that local and public move together on two holdouts. CPMP's local hour-4 holdout tracked public with std ~0.0001 ([note](sources/04-kaggle-ctr/talkingdata-2018/writeups/06-CPMP-solo.md)). TalkingData 3rd matched the unseen-category share of validation to test ([note](sources/07-kaggle-writeups/talkingdata-adtracking-fraud-detection/writeups/3-bestfitting.md)).
  - For us: report the NN and XGB AUC on the **new-user** subset of each fold. 94% of test users are new, so this is the test-like slice.
- **Trust the forward holdout over CV, and CV over public for small deltas.**
  - IEEE 1st trusted the forward holdout ([note](sources/05-anon-tabular/ieee-fraud-detection/writeups/1-deotte-yakovlev.md)).
  - PPP's and the 28th-place team's private scores tracked CV, not public ([PPP](sources/04-kaggle-ctr/talkingdata-2018/writeups/02-PPP.md), [28th](sources/04-kaggle-ctr/talkingdata-2018/writeups/28-target-encoding-and-trend.md)).
  - Public is about 40% of test rows, so ±0.001 public differences are noise.
- **Time-gapped folds** are the stricter check. CPMP left a one-month gap ([note](sources/07-kaggle-writeups/ieee-fraud-detection/writeups/2-cpmp-2uncles3puppies.md)). Our K1/V1/K3/V2 folds have no gap; acceptable, because the NN shows no horizon decay (PLAN 2.9).
- **Refit.**
  - Tune on a time split, then refit on everything with scaled rounds or epochs. Layer 6 did exactly this on the same sponsor's data ([paper §3](sources/01-recsys2023-sharechat/recsys2023/papers/01-layer6-robust-user-engagement-transformers.txt)).
  - Tune hyperparameters on the ensemble of 5 seeds, not on one seed (Layer 6).
- **Blending.**
  - Use fixed, simple weights. Near-equal weights were as good as tuned ones ([18th](sources/04-kaggle-ctr/talkingdata-2018/writeups/18-silogram-bojan-team.md)). Porto 1st used all weights = 1.
  - Average in logit space.
  - Do not rank-average test rows; it is banned for us.
  - Weights picked on public LB hurt PPP, so pick on OOF.
- **Selection by diversity.** Choose bag members by low correlation as well as by score ([TD 3rd](sources/07-kaggle-writeups/talkingdata-adtracking-fraud-detection/writeups/3-bestfitting.md)). Any model clearly below the others hurts a blend: AmEx 2nd found that any model under 0.795 hurt.
- **Final two submissions.** One should be the best CV blend. The other should be a robust variant, e.g. the same blend with the NN bag but without stacking. VISA submitted a 50/50 mix of best-LB and best-CV ([note](sources/05-anon-tabular/amex-default-prediction/writeups/5-team-visa.md)). IEEE 1st's best private run was not among its picks.

---

## 6. Per-competition digest (2-4 lines each; files worth reading)

- **ShareChat Kaggle (this one).**
  - Live host answer: only request_id-derived features are banned. IDs as categoricals and train-only user/item statistics are allowed. Pseudo-labelling and teachers are unruled.
  - Arsen's local temporal 0.8417 became 0.8351 public.
  - Read: [758071](sources/00-sharechat-kaggle/sharechat/writeups/discussions/758071-request-id-grouping-features-allowed.md), [Arsen README](sources/00-sharechat-kaggle/sharechat/code/arsen123__sharechat-row-local-reproduction-modules/README.md), [SITE-TABS](sources/00-sharechat-kaggle/sharechat/writeups/SITE-TABS-2026-11-23.md).
- **RecSys 2023 (ShareChat ads, NCE).**
  - 1st: Transformer on quantile tokens with contrastive SSL, far ahead of XGB.
  - 4th: two complementary LGBs at 0.5/0.5, 6.004 → 5.959.
  - 9th: frequency encoding, denoising, and dropping drifting features.
  - Read: [Layer 6](sources/01-recsys2023-sharechat/recsys2023/papers/01-layer6-robust-user-engagement-transformers.txt), [Upstage](sources/01-recsys2023-sharechat/recsys2023/papers/09-upstage-lightweight-boosting-adversarial-validation-2310.03778.txt), [Ainvest](sources/01-recsys2023-sharechat/recsys2023/papers/04-ainvest-two-stage-lightgbm.txt).
- **ShareChat production.**
  - At 20M rows the NN roughly equals CatBoost; it wins only at 300M+ rows. History-dot features matter most to the NN.
  - "Watched" style labels are biased by video duration.
  - Read: [FIRE23](sources/01-recsys2023-sharechat/sharechat-papers/papers/2312.01760-gbdt-vs-neural-rankers-sharechat-FIRE23.txt), [watch-success](sources/01-recsys2023-sharechat/sharechat-papers/papers/ceur3590-short2-video-watch-success-signals.txt), [feature store](sources/01-recsys2023-sharechat/sharechat-papers/writeups/sharechat-realtime-feature-store.md) (window counters at 1h/1d/7d/30d explain our counter blocks).
- **WBDC 2021 (WeChat short video).**
  - History queues and DIN with cosine similarity. The ensemble gained +0.67%, mostly from diversity in training regime.
  - Test-day word2vec was transductive.
  - Read: [1st](sources/02-short-video/wbdc2021/writeups/01-chenghuige-pikachu2.md), [CatBoost tree solution](sources/02-short-video/wbdc2021/writeups/xx-juzstu-tree-catboost.md).
- **ICME 2019 (Douyin).**
  - xDeepFM on IDs plus content embeddings projected to the embedding size; out-of-fold target statistics. Most counts were computed over train+test.
  - Read: [guoday](sources/02-short-video/icme2019-short-video/writeups/06-guoday-single-model.md).
- **RecSys 2024 (EB-NeRD).**
  - Future info was worth 2-12 AUC points. Dropping static IDs helped. Retraining on the latest window gave +0.010.
  - Read: [overview T3](sources/03-recsys-challenges/2024-ebnerd/papers/overview-recsys2024-challenge-2409.20483.txt), [1st slides](sources/03-recsys-challenges/2024-ebnerd/writeups/1-team-D-kfujikawa-slides.md).
- **RecSys 2020/2021 (Twitter).**
  - Smoothed target encoding (smoothing 20) plus XGB/NN stacks. Using the same folds for every target avoided TE leakage.
  - Read: [Wantedly](sources/03-recsys-challenges/2020-twitter/writeups/3-wantedly-slides.md), [NVIDIA 2021](sources/03-recsys-challenges/2021-twitter/code/NVIDIA-Merlin__competitions__RecSys2021_Challenge/README.md).
- **KKBox 2018 (AUC, closest Kaggle analogue).**
  - GBDT + NN blend at prediction correlation 0.92: +0.004.
  - A hyperparameter-diverse NN bag beat a same-hyperparameter bag.
  - Features for validation were built from pre-validation data only.
  - Read: [lystdo](sources/04-kaggle-ctr/kkbox-wsdm2018/writeups/01-lystdo-bing-bai.md), [Bai paper T2](sources/04-kaggle-ctr/kkbox-wsdm2018/papers/bai-fan-1st-field-aware-deep-embedding-gbdt.txt).
- **TalkingData 2018 (AUC, 0.25% positives).**
  - Test-row counts won it. The compliant lessons are 1.2x refit rounds, logit averaging, near-equal blends and a GRU-as-gate NN.
  - Read: [CPMP](sources/04-kaggle-ctr/talkingdata-2018/writeups/06-CPMP-solo.md), [3rd NN](sources/07-kaggle-writeups/talkingdata-adtracking-fraud-detection/writeups/3-bestfitting.md).
- **Criteo / Avazu / Outbrain.**
  - FFM plus GBDT leaves, rare-value bucketing, best-iteration-then-full-refit, logit averaging.
  - Read: [Criteo](sources/04-kaggle-ctr/criteo-2014/writeups/01-3idiots-forum-QA.md), [Avazu](sources/04-kaggle-ctr/avazu-2015/writeups/01-4idiots-forum-QA.md).
- **AmEx 2022.**
  - Denoise, then very high min-leaf with low feature fraction. GBDT OOF fed into an NN gave +0.003. Distillation brought the NN level with LGB.
  - Read: [2nd](sources/05-anon-tabular/amex-default-prediction/writeups/2-junehomes.md), [VISA](sources/05-anon-tabular/amex-default-prediction/writeups/5-team-visa.md).
- **IEEE-CIS 2019.**
  - UID magic is banned for us. Keep the time-consistency screen, gapped folds, the strict permutation filter and per-segment analysis.
  - Read: [1st](sources/05-anon-tabular/ieee-fraud-detection/writeups/1-deotte-yakovlev.md), [CPMP](sources/07-kaggle-writeups/ieee-fraud-detection/writeups/2-cpmp-2uncles3puppies.md).
- **Home Credit / Porto / Santander.**
  - Diversity plus equal weights beat clever stacking (HC 2nd, Porto 1st). The DAE leg costs about 0.0006 gini when trained on train only.
  - Read: [Porto 1st](sources/05-anon-tabular/porto-seguro/writeups/1-michael-jahrer.md), [HC 1st](sources/05-anon-tabular/home-credit-default-risk/writeups/1-home-aloan.md).

---

## 7. Tempting but banned, or already failed for us

| Idea | Why not | Source |
|---|---|---|
| Request size / position, within-request ranks, request teacher | banned; host: request_id-derived features are not allowed | [758071](sources/00-sharechat-kaggle/sharechat/writeups/discussions/758071-request-id-grouping-features-allowed.md), [760657](sources/00-sharechat-kaggle/sharechat/writeups/discussions/760657-using-request-id-only-during-training-distillation.md) |
| Counts, next/previous deltas or sessions over test rows | violate the Important Note | TalkingData, KKBox, Outbrain above |
| Word2vec / DAE / adversarial classifier fit with test rows; adversarial weights | unsupervised fitting on test | [WBDC](sources/02-short-video/wbdc2021/writeups/01-chenghuige-pikachu2.md), [Porto](sources/05-anon-tabular/porto-seguro/writeups/1-michael-jahrer.md), [HC 2nd](sources/05-anon-tabular/home-credit-default-risk/writeups/2-ikiri-ds.md) |
| Test pseudo-labels; model-based pseudo-TE | no host ruling, but each test prediction would depend on other test rows; KKBox 1st found it useless for the ensemble anyway | [760845](sources/00-sharechat-kaggle/sharechat/writeups/discussions/760845-is-pseudo-labeling-on-test-rows-allowed.md), [KKBox](sources/04-kaggle-ctr/kkbox-wsdm2018/writeups/01-lystdo-bing-bai.md) |
| Rank averaging of test predictions; post-processing by group means | cross-row | [IEEE 1st](sources/05-anon-tabular/ieee-fraud-detection/writeups/1-deotte-yakovlev.md) |
| User/item/author TE, counts, cross-TE, group aggregates | allowed, but measured neutral (NN W4: −0.00007 to −0.0002; sid W1 none kept) | LOG W4 |
| ID embeddings / native ID categoricals | allowed, but neutral (NN ids −0.00003) or harmful (LGB capped at 38-69 trees) | LOG W2 |
| Feature-corruption augmentation alone; pairwise loss; learned bilinear | measured −0.0015 / −0.00025 / −0.00048 | W2/W3 summaries |
| kNN target mean in embedding space (Home Credit's top feature) | embedding-cluster TE −0.0005..−0.0002; TabReD finds retrieval models weak on time splits | [HC 1st](sources/05-anon-tabular/home-credit-default-risk/writeups/1-home-aloan.md), [TabReD](sources/06-nn-methods/tabular-dl/papers/tabred-2406.19380.txt) |
| Recency weighting / last-window fine-tune | no horizon decay measured (PLAN 2.9); Outbrain's +0.001 came from multi-day drift we do not have | [Outbrain 3rd](sources/04-kaggle-ctr/outbrain-2017/writeups/03-three-data-points.md) |

---

## 8. Where this evidence changes the earlier docs

1. **The primary leg is the NN, not one XGB.** CHANGES research-findings §0.2 and similar-review TL;DR #4, which call the best compliant solution "one regularised XGB plus a small TabM blend worth about +0.0014".
   - Measured: TabM 0.83936 vs XGB 0.83816.
   - The library agrees: TabReD (MLP-PLR ≈ GBDT on time splits) and ShareChat FIRE23 (NN ≈ CatBoost at about 20M rows).
   - Arsen's own blend gives TabM 0.4-0.6 of the weight ([final_blend.py](sources/00-sharechat-kaggle/sharechat/code/arsen123__sharechat-row-local-reproduction-modules/final_blend.py), [reproduce_current.py](sources/00-sharechat-kaggle/sharechat/code/arsen123__sharechat-row-local-reproduction-modules/reproduce_current.py)).
   - So the next gains come from bagging and refitting both legs, not from porting Arsen's features (we already exceed them).
2. **The rule citations need correcting; the actions stay the same.**
   - research-findings §1.3, similar-review §5 and CONTEXT.md cite host statements as "teacher banned", "pseudo-labelling banned" and "request_id as categorical banned". Those come from the inbox pastes.
   - The live threads contain none of them ([SITE-TABS](sources/00-sharechat-kaggle/sharechat/writeups/SITE-TABS-2026-11-23.md), [760657](sources/00-sharechat-kaggle/sharechat/writeups/discussions/760657-using-request-id-only-during-training-distillation.md), [760845](sources/00-sharechat-kaggle/sharechat/writeups/discussions/760845-is-pseudo-labeling-on-test-rows-allowed.md)).
   - The live host answer is narrower: only request_id-derived features are banned, and IDs as categoricals plus OOF/train-only statistics are explicitly allowed ([758071](sources/00-sharechat-kaggle/sharechat/writeups/discussions/758071-request-id-grouping-features-allowed.md)).
   - Keep teachers and pseudo-labels out, because the Overview "Important Note" alone fails them, but cite the right basis.
3. **The CV-to-public mapping is not 1:1.**
   - Arsen: local temporal 0.8417 vs public 0.8351. Compliant self-reports top out at 0.8353.
   - Our 0.839 CV does not by itself mean public above 0.835.
   - research-findings frames the target as "~0.835-0.84". Treat 0.84 as an upper bound until one public read exists (TL;DR #1).
4. **The blend reference was wrong.**
   - Earlier blend deltas (+0.0005, "+0.0079 over XGB") are against sid's `base` 0.83172, not the champion 0.83816 ([path-review](path-review-20261123.md)).
   - Against the champion the blend adds only about +0.00025 (PLAN 2.1).
   - This raises the relative value of within-leg bagging (TL;DR #2, #5) over cross-leg blending.
5. **A ranking that goes up.** The time-consistency screen was "low, insurance" in research-findings §4.9 and similar-review C10. The RecSys 2023 9th place (same sponsor) shows dropping drifting features was needed to make local and LB agree. It is still cheap and still insurance, but worth doing before final_fit.
6. **Confirmed, with sources now pinned:**
   - KKBox statistics +0.036: basic 0.67284 vs +stats 0.70885.
   - RecSys 2024 future-info cost of 0.020-0.117 AUC.
   - Layer 6 logloss numbers.
   - The existing docs' figures match the primary sources.
