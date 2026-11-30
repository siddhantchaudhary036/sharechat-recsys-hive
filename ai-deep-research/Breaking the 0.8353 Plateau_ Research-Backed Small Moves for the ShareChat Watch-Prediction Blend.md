# Breaking the 0.8353 plateau: research-backed small moves for the ShareChat watch-prediction blend (25 Nov 2026)

The best remaining moves tonight are cheap ones. In priority order: change how the 22 legs are averaged (a row-local power mean), fix the training/serving lag of the neighbour features and copy them into several GBDT legs, and add a new label-free feature family, "affinity relative to the item/author's typical audience". Architecture or loss changes are much less promising, because every model family already converges to Spearman 0.97–0.99 and the same per-segment profile. My verdicts on your proposals: keep #1 and #2 merged, keep #3 only as a tightly bounded offset test, demote #4 to an hour-detrended variant, and drop #5.

## TL;DR

- **Highest value per GPU-minute:** (a) replace the arithmetic probability mean with a row-local power mean (p≈1.5–2) or a row-wise trimmed mean. This costs 0 GPU. (b) Use N1b neighbour features with a training lag drawn from the test's 0–78 h bank-age distribution (arm B), and append them to 3–4 GBDT legs, not one. (c) Add author/item-relative latent-affinity z-scores, computed label-free from train, with 16% random "unseen-item" masking in the style of DropoutNet (Volkovs et al., NeurIPS 2017).
- **Worth a single bounded test:** segment logit offsets (proposal 3). Only cross-segment pairs can move, and a residual LightGBM on the blend logit (effectively one MCGrad round) already gave +0.00000. So compute the oracle bound on H1 first, and kill if it is <0.0001.
- **Do not spend GPU on:** extremizing/temperature on the final blend (global AUC is invariant to any monotone transform of the final score), more MCGrad-style boosting, PU/examination corrections (no legal position signal exists), user-cold-start methods (user IDs never repeat and new users are easier), SSL/retrieval architectures (TabReD shows retrieval degrades under temporal shift; your SSL was −0.00044), and proposal 5.

## Key Findings (what the literature says about this regime)

1. **ShareChat's own result points to embeddings, not trees vs nets.** In the FIRE 2023 case study (Jeunen et al., arXiv 2312.01760), MMoE beat CatBoost on video play (ROC-AUC 0.8096 vs 0.7907). The abstract credits neural nets' ability to "handle large training data size, user- and item-embeddings" for "more accurate models than GBDTs", and the body attributes the gap mainly to historical/embedding features, via the aggregate h_i = v_i · mean(v_ij) over the last 20 engaged items. Your 49 off-diagonal dots (+0.0061) were exactly this lever, and it is spent. The paper offers no further feature tricks for masked tabular data; the residual lever is relative affinity, i.e. how this user's affinity compares with the item's usual audience (Idea 3).
2. **RecSys Challenge 2023 (ShareChat data) winners used three things, all of which you have done or tested:**
   - Layer 6 (1st) used a 6-block tabular Transformer with quantile-binned numerics and contrastive SSL.\[1\] SSL mattered there because the model overfit after epoch 3 on ~3.4M labelled rows.\[1\] Your SSL ablation was −0.00044, so that mechanism does not transfer.
   - Upstage (9th, arXiv 2310.03778) placed with "a single LightGBM model, without additional ensembling" (final score 6.059065). They dropped features with adversarial AUC ≥ 0.75, de-noised arithmetic-grid features, and used time-aware frequency/CatBoost encodings. You have done all three (drift-pruning, grid denoising, TE). This confirms you have harvested the published ShareChat-specific tricks.
3. **Temporal shift literature favours ensembles and simple MLP+embeddings over retrieval.**
   - TabReD (Rubachev et al., ICLR 2025, arXiv 2406.19380) finds GBDT and MLP-PLR ensembles best on industrial time-split data.\[2\]\[3\] Retrieval models fall behind: in Cai & Ye's rerun of the TabReD temporal split, TabR gains +1.47% and ModernNCA +2.27% over the MLP baseline, against XGBoost +3.26%, LightGBM +3.28% and TabM +3.31%.
   - Cai & Ye (ICML 2025, arXiv 2502.20260) show that most of the damage comes from training lag. Removing lag helped all three methods they tested (average +1.62%), and the retrieval-based ModernNCA gained most (+2.19%, vs MLP-PLR +1.58% and TabM +1.07%).
   - For you this means two things. N1b's value depends on neighbour freshness, which test cannot have. And TabR/ModernNCA-style legs should not be expected to add much.
4. **Ensembling math under global AUC.** AUC is invariant to any strictly monotone transform of the final score. So extremizing and logit scaling of the pooled forecast (Satopää et al. 2014; Baron et al. 2014) cannot change AUC.\[4\]\[5\] Only the aggregation rule (which leg dominates in which region) and segment-dependent shifts can. Your observation that the probability mean beat the logit mean (0.84183 vs 0.84179) is a one-parameter signal that the power-mean exponent matters. Since the logit mean sits near p=0 and arithmetic at p=1, the trend points to p>1.
5. **Multicalibration evidence is weak for already-blended models.**
   - MCGrad (Meta, KDD 2026, arXiv 2509.19884) boosts LightGBM on the base logit plus segment features over early-stopped rounds (20–35 on its public ACS benchmarks). Across 120 production models it improved AUROC for 80.2% of them (79.3% in a second period of 65 models), but the median relative AUROC gain was only +0.17%, and the 90th-percentile change was −0.20% to −0.39%.
   - Your residual LightGBM on the blend logit (+0.00000) is effectively round 1 of this procedure. A 2–4-parameter offset is the only variant left with a plausible risk/reward.
6. **Ensemble distillation is the one "new architecture" lever with consistent CTR evidence.** Zhu et al. (CIKM 2020, arXiv 2011.04106) report that a plain DNN student distilled from a 3-teacher ensemble surpassed it: AUC 0.7879 vs 0.7871 on Avazu and 0.8073 vs 0.8071 on Criteo, the same order as your blend gains. It is on your never-run list, but it costs a cross-fitted teacher (Idea 8).

## Ranked ideas

Ranking = expected blend gain × probability × feasibility tonight. Gains are in V2 blend AUC. All numbers are my estimates, given that your recent effects sit at 0.00001–0.0003 noise level.

### 1. Row-local power-mean / trimmed-mean aggregation of the existing legs
- **Data fact:** the legs correlate 0.97–0.99, the probability mean beats the logit mean by 0.00004, and the positive rate is ~5%. Global AUC is decided mostly by how confident positives are ordered among the many negatives in the upper tail.
- **Mechanism:** the power mean M_p = (mean_i p_i^p)^(1/p) moves weight toward the legs that are most confident on each row. p=0 is geometric (≈ logit mean), p=1 is arithmetic, p>1 is upper-tail-seeking. A row-wise trimmed mean (drop the highest and lowest of 22 for each row) instead removes per-row outlier legs (e.g. TabR/transformer at sd ~0.0005). Both use only the row's own leg outputs, so they are row-independent; this is not rank averaging over test.
- **Research:** Satopää et al. (IJF 2014) and Baron et al. (Decision Analysis 2014) on pooling rules.\[6\] Note: extremizing itself is useless here (Key Finding 4); only the pooling exponent matters.
- **Recipe:**
  - Grid p ∈ {0.5, 1, 1.5, 2, 3}, plus the trimmed mean (trim 1 and 2 legs per side) and the per-row median.
  - Choose on H1, confirm on H2 and in ≥6/8 time blocks.
- **Kill test:** H2 gain < +0.00003, or sign flips between H1 and H2.
- **Cost:** 0 GPU, CPU only (minutes).
- **Expected gain:** +0.00002 to +0.0001. Probability of a positive result ~50%.
- **Compliance:** row-local, fixed rule. Not fitted per-leg weights, so it does not violate the lead's ban on Caruana weights. Still, declare it as a single global hyperparameter.
- **Why it is not a rerun:** the seven fixed reweightings change which legs dominate globally. The power mean changes the weighting per row, according to confidence.

### 2. N1b with lag-matched neighbours, propagated to several GBDT legs (merges proposals 1 + 2)
- **Data fact:** N1b arm A kept ~41% of its solo gain in the blend, versus the ~1/19 expected for a one-leg feature, so it carries information no leg has. But training rows see banks 4 h old, while test rows see banks 0–78 h old (median ~40 h).
- **Mechanism:** point-in-time correctness. Training features must be built under the same staleness distribution as serving features. Cai & Ye (ICML 2025) found that removing training lag helped the retrieval-based ModernNCA most (+2.19%, vs an average of +1.62% across the three methods tested). So arm A's V2 gain (V2 is 0–13 h) overstates its test value.
- **Recipe:**
  - For each training row, draw a lag L ~ the empirical test bank-age distribution (≈ U(0, 78 h), with the 6 h hole removed). Build the k=10/100 neighbour aggregates from bank rows older than t−L.
  - Validate as you proposed: score V2 with banks aged 12/24/36 h. Also score the K1 fold (0–38 h horizon), which is the only fold whose horizon resembles test.
  - If arm B ≥ arm A at 24/36 h ages, append the same 124 columns to stable-core XGB, Arsen XGB d5/d8 and LightGBM ordinal. They are just extra columns.
  - The gain then enters 4 of 22 legs instead of 1, which partly beats the 1/n dilution.
- **Kill test:** arm B blend gain at the 24 h pseudo-age ≤ 0 in H2, or fewer than 6/8 blocks positive.
- **Cost:** feature building is CPU/GPU-kNN (FAISS GPU, minutes), plus 4 GBDT refits (~5–15 GPU-min each) = ~40–60 GPU-min.
- **Expected gain:** +0.00005 to +0.0002. This is the highest-upside item, at ~40% probability.
- **Compliance:** the bank is train rows only, and there are no test-set aggregates.
- **Why it is not a rerun:** arm B and multi-leg propagation were never run.

### 3. Author/item-relative latent affinity ("is this user unusually well-matched for this video?")
- **Data fact:**
  - The dot products are author-confounded: the mean dot differs strongly between the top author and the rest.
  - The latent sum dot(f30,f46)+f37+f53 is the strongest single quantity (AUC 0.779).
  - feature408–419 is author-conditioned.
  - Trees cannot compute "dot minus this author's typical dot" when there are 30k authors and 75k items. This is the same V-information argument that made the raw dots +0.0061.
- **Mechanism:** within an item's audience, ranking depends on relative affinity, while the absolute level is already captured by item and author effects. Centering by train-estimated, label-free per-item and per-author moments separates the two.
- **Research:** the ShareChat FIRE 2023 history-dot aggregate (Jeunen et al.).\[7\] PEPNet (Chang et al., KDD 2023, arXiv 2302.01115) and STAR (Sheng et al., CIKM 2021, arXiv 2101.11427) both show that conditioning on a strong-bias prior (here, the author or item) helps when segments differ.\[8\]\[9\] DropoutNet (Volkovs et al., NeurIPS 2017) supports training with masked ID-level statistics so the model learns the cold regime.\[10\]
- **Recipe:**
  - Take the top 5 latent sums/dots (by your LR coefficient). For each, compute the train mean and std per item (feature18) and per author (feature23) over all train rows (fit window only for V2). These are label-free.
  - Features: z = (s − μ_item)/σ_item with fallback to the author version, (s − μ_author)/σ_author, and log row-count of the item and of the author. About 20 columns.
  - DropoutNet step: set the item-level stats to NaN for a random 16% of training rows. This matches test's 16% unseen-item share (V2 has only 11%).
  - Add to stable-core XGB first. If positive, add to the TabM engineered block as well.
- **Kill test:** solo stable-core XGB < +0.0001 on H1, or blend gain ≤ 0 on H2.
- **Cost:** CPU feature build ~10 min, plus 1–2 XGB fits (~10–20 GPU-min). TabM adds ~20 min.
- **Expected gain:** +0.00003 to +0.00015 blend. Probability ~35%.
- **Compliance:** these are train-fitted, label-free statistics joined by the row's own IDs. Allowed.
- **Why it is not a rerun:** item/author target encodings use labels and transferred poorly; the watcher prototypes are audience vectors, not moments of the row's own affinity score; and kNN-as-label is label-based. This is label-free normalisation of the strongest quantity.

### 4. Removal-based input selection for the in-house NN legs (TabM c5, then RealMLP/TabR)
- **Data fact:**
  - Arsen's top-250-by-XGB-gain selection lifted his TabM-mini by +0.0005 on this exact data.
  - The numeric block has an effective dimension of only ~25.8, with 298 pairs at |r| > 0.98.
  - Your TabM takes 581 numerics plus the engineered blocks.
- **Mechanism:** PLE bins on hundreds of redundant, drifting columns add variance. The TabReD and TabM (Gorishniy et al., ICLR 2025, arXiv 2410.24210) analyses both point to overfitting control as the main lever for MLP-type models.\[11\]
- **Recipe:**
  - Rank features by stable-core XGB total gain. Keep the top 250 plus all engineered dots and latents, and drop the rest.
  - Retrain TabM c5 with 4 seeds. Repeat for RealMLP if time allows.
  - This changes 2–3 legs, not one.
- **Kill test:** 4-seed V2 below 0.84076 + 0.0001, or blend gain ≤ 0.
- **Cost:** ~20–30 GPU-min per leg on L4/H100.
- **Expected gain:** +0.00003 to +0.0001 blend. Probability ~50%; it is evidence-backed on the same data.
- **Compliance:** fine.

### 5. Segment logit offsets (proposal 3, tightened)
- **Data fact:** the top author has 44–45% of rows (within-segment AUC 0.876 vs 0.808 for the rest). The V2 base rate drifts from 5.22% to 4.56% within 13 h, and the drift need not be equal across segments. There are also 16% unseen items in test vs 11% in V2.
- **Mechanism:**
  - A per-segment logit shift leaves within-segment AUC untouched and changes only the cross-segment pairs (Kallus & Zhou, NeurIPS 2019, xAUC).\[12\]\[13\] It is the 1-parameter special case of multicalibration (Hébert-Johnson et al., ICML 2018).\[14\]\[15\]
  - All legs are already trained with log-loss on features that identify the segment. So any gain comes only from segment-specific drift between the training period and the scoring period.
- **Recipe:**
  - Compute the oracle first: max over δ of AUC(blend + δ·1[top author]) − AUC(blend) on H1.
  - If the oracle is < 0.0001, stop.
  - Otherwise, fit δ on H1, check the sign on H2 and on the K1 fold (0–38 h), and apply δ/2 (shrinkage).
  - Use at most 2 segments (top author; unseen item).
- **Kill test:** the oracle is < 0.0001, or the sign differs between V2 and K1.
- **A subtle risk:** the offset is fitted on fold models but applied to full-refit models, whose training window includes the V2 period. The drift being corrected may therefore already be partly absorbed. This is one more reason for halving.
- **Cost:** 0 GPU.
- **Expected gain:** 0 to +0.0001. Probability ~20%.
- **Compliance:** uses only the row's own author/item flag (train-defined).

### 6. Regime gating for NN legs (PEPNet Gate NU / STAR partitioned head on is_top_author)
- **Data fact:** the 0.876 vs 0.808 split recurs in every family. feature418's AUC is 0.762 in top-author rows vs 0.658 in the rest.
- **Mechanism:**
  - In TabM, input interactions are shared across regimes. PEPNet's Gate NU (two layers, sigmoid scaled to [0, 2]), fed with the prior features (is_top_author, unseen-item flag, author log-count), rescales the embedding input and the last hidden layer per regime.\[16\]
  - STAR's shared × domain-specific weights are the heavier alternative.\[8\]
  - Trees already split on this, so the gain is NN-only. But a better NN raises the 3–4 NN legs if you reuse the module.
- **Recipe:** Gate NU on the concatenated PLE embeddings plus one on the final hidden layer. Train 4 epochs, 2 seeds first.
- **Kill test:** 2-seed V2 < 0.84076, or no blend gain.
- **Cost:** ~25 GPU-min.
- **Expected gain:** 0 to +0.00008. Probability ~25%.
- **Compliance:** fine.

### 7. Hour-detrended popularity counters (refined proposal 4)
- **Data fact:** counters 255–286 follow a ~12 h day/night cycle and are the most train/test-separating. feature279 is bimodal, a mixture flip rather than a scale change. Ratios within 189–252 gave +0.00014 solo but only +0.00001 in the blend.
- **Mechanism:** dividing each counter by its train mean at the same clock hour (feature3) removes the global traffic cycle. This is a train statistic applied row-locally. Short-window/long-window ratios inside one block remove the level, leaving trend. Domain-adaptation bounds (Ben-David et al. 2010) favour features whose marginals match.
- **Recipe:**
  - For each dropped counter c: c / mean_train(c | hour), and log(c_short+1) − log(c_long+1) within the same window block.
  - CPU-screen with adversarial AUC < 0.6 (matched hours) and univariate AUC > 0.58. Add only the survivors to stable-core XGB.
- **Kill test:** fewer than 5 features survive, or blend gain ≤ 0.
- **Cost:** CPU screen ~15 min, plus 1 XGB fit.
- **Expected gain:** 0 to +0.00005. Probability ~20%. The prior evidence from ratios is weak.
- **Compliance:** fine.

### 8. Ensemble → NN distillation (never run)
- **Data fact:** the 22 legs agree at 0.97–0.99. The blend (V2 0.84183) beats the best leg (0.84121) by ~0.0006, which is the "dark knowledge" a student could absorb.
- **Mechanism:** soft targets from an ensemble regularise the student; in Zhu et al. (CIKM 2020) the distilled DNN beat its 3-teacher ensemble by +0.0008 AUC on Avazu and +0.0002 on Criteo. DeepGBM (Ke et al., KDD 2019) distils GBDT structure into NNs for the same reason.
- **Recipe:**
  - 2-fold time-blocked cross-fit of 3 strong, fast legs (stable-core XGB, Arsen TabM top250, our XGB). This gives OOF teacher probabilities on all train rows.
  - Train a TabM student with loss = BCE(y) + 0.5·BCE(teacher). Add it as a leg.
- **Kill test:** student V2 solo < its non-distilled twin, or blend ≤ 0.
- **Cost:** ~60–90 GPU-min. This is the most expensive item and should run only if 1–4 finish early.
- **Expected gain:** 0 to +0.0001. Probability ~25%.
- **Compliance:** the teacher uses only row features and train labels. It is not request-based, so it is legal.

### 9. GBDT-leaf × factorization leg (FFM/LR on XGB leaf indices; never run)
- **Data fact:** the blend lacks low-correlation legs. Every NN/GBDT is at Spearman ≥ 0.97.
- **Mechanism:** the Facebook GBDT+LR recipe (He et al., ADKDD 2014) and the Criteo 1st-place "3 Idiots" FFM fed with features from 30 trees of depth 7.\[17\]
- **Evidence it helps blends rather than single models:** in Outbrain (3rd place), GBDT-leaf features did not improve the best single model (CV 0.69586 → 0.69588), yet the weighted average of the two scored 0.6971. Another competitor saw FFM degrade.\[18\]
- **Recipe:** 30–50 trees of depth 6–7, trained on the first half of the fit window. Use the leaf indices (plus the 16 low-cardinality categoricals) in libffm/xLearn with k=4–8. CPU, minutes.
- **Kill test:** leg AUC < 0.825, or blend ≤ 0.
- **Cost:** ~0–10 GPU-min.
- **Expected gain:** 0 to +0.00005.
- **Compliance:** fine.

### 10. Native-categorical treatment of feature110/131/134/135 in NN legs
- **Data fact:** these columns have 10–40 integer codes with non-monotone watch rates, a nominal signature. PLE treats them as ordinal.
- **Recipe:** in TabM, move them from PLE to learned categorical embeddings (d=8). In XGB, set enable_categorical with max_cat_to_onehot=1.
- **Cost:** piggy-backs on Idea 4's TabM run.
- **Expected gain:** 0 to +0.00003.
- **Compliance:** fine.

## Refined verdicts on Sam's proposals 1–5

- **1. N1b arm B chosen on pseudo-horizon: KEEP (strengthened).**
  - Lag sampling should match the full test bank-age distribution, not a fixed 4–72 h band. Validate on banks aged 24/36 h and on K1.
  - The literature agrees: under temporal shift, retrieval-type features are the most lag-sensitive (Cai & Ye 2025; TabReD).\[2\]\[19\]\[20\]
- **2. Add N1b to the best XGB: KEEP, widen.** Add it to 3–4 GBDT legs at once. The columns are free once built, and the multi-leg presence is what counters the 1/22 dilution.
- **3. Segment offsets: KEEP as a bounded 0-GPU test only.**
  - Require the oracle gain ≥ 0.0001 on H1 before fitting anything.
  - The fitted top-author stacking lost 0.0005–0.0007, and residual boosting on the blend gave +0.00000. Both are richer versions of the same correction, so the expected value is near zero.
- **4. Ratio/velocity features in drifting blocks: DEMOTE, refine** to the hour-detrended version (Idea 7). The direct ratio evidence on your data is +0.00001 in the blend.
- **5. Pick #2 as a horizon hedge: DROP.** The 40/60 test blocks both span the full 78 h, so public and private share the same horizon mix. A horizon hedge does not distinguish them; just choose the best V2/H2 file plus the most different strong file.

## Attractive but would not work here, and why

- **Extremizing or temperature-scaling the final blend.** Global AUC is invariant to monotone transforms of the final score, so these change nothing.
- **Full MCGrad / multicalibration boosting.** Its median production AUROC gain was +0.17% relative (Meta, 120 models), on un-blended models.\[14\]\[21\] Your residual LightGBM on the blend logit already gave +0.00000.
- **PU learning, examination/position-bias models.** These need position or request structure, and no row column encodes position (max |corr| 0.0023). Request-derived signals are banned.
- **User cold-start methods (DropoutNet on users, meta-embeddings).** 93% of test users are unseen, user TE transfer is 0.505, and new users are already easier (0.84104 vs 0.83561). There is no warm-user signal to protect. DropoutNet helps only on the item-stat side (Idea 3).
- **Retrieval-heavy legs (more TabR/ModernNCA).** In Cai & Ye's rerun of the TabReD time split, TabR (+1.47%) and ModernNCA (+2.27%) trail XGBoost (+3.26%) and TabM (+3.31%) over the MLP baseline. Your TabR (0.83932) agrees.
- **Contrastive SSL / DAE pretraining.** Layer 6 needed SSL because its Transformer overfit after epoch 3;\[1\] your ablation was −0.00044. Train-only DAE pretraining is legal but targets a problem you do not have.
- **MMoE / multi-task.** This drives ShareChat's production gains,\[7\] but you have a single label and no auxiliary targets.
- **Test-time adaptation, domain adaptation on test features, pseudo-labels.** All transductive, hence prize-ineligible.
- **Horizon-slope offset (logit += β·hours since train end).** It is row-local, but β can only be estimated up to 38 h (K1). Extrapolating to 78 h is unverifiable tonight.

## Caveats

- All gain estimates are judgement calls. Single-run effects below ~0.0001 are within seed noise for TabM and transformers, so insist on H1→H2 sign agreement and ≥6/8 positive blocks.
- The unexplained ~0.005 CV-to-public gap is not addressed by any idea here, except partly Ideas 2, 3 and 5 (lag- and unseen-item-matching). Treat V2 gains as upper bounds on test gains.
- Literature numbers come from other datasets (Criteo, Outbrain, Meta-internal, TabReD) and should be read as direction, not magnitude.

## Sources

1. [Robust User Engagement Modeling With Transformers and Self Supervision](https://www.cs.toronto.edu/~mvolkovs/Recsys_2023.pdf)
2. [Preprint TABRED: ANALYZING PITFALLS AND FILLING THE GAPS IN TABULAR DEEP](https://arxiv.org/pdf/2406.19380)
3. [TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks \[Quick Review\]](https://liner.com/review/tabred-analyzing-pitfalls-and-filling-the-gaps-in-tabular-deep)
4. [Modeling Probability Forecasts via Information Diversity](https://arxiv.org/html/1406.2148.pdf)
5. [When pooling forecasts, use the geometric mean of odds — EA Forum](https://forum.effectivealtruism.org/posts/sMjcjnnpoAQCcedL2/when-pooling-forecasts-use-the-geometric-mean-of-odds)
6. [Two Heads Are Better Than One:Aggregating Weaker LLMs for Better Forecasts](https://arxiv.org/html/2609.33257v1)
7. <https://arxiv.org/pdf/2312.01760>
8. [One Model to Serve All: Star Topology Adaptive Recommender for Multi-Domain CTR Prediction](https://www.catalyzex.com/paper/one-model-to-serve-all-star-topology-adaptive)
9. [\[2302.01115\] PEPNet: Parameter and Embedding Personalized Network for Infusing with Personalized Prior Information](https://arxiv.org/abs/2302.01115)
10. [DropoutNet: Addressing Cold Start in Recommender Systems](https://proceedings.neurips.cc/paper_files/paper/2017/file/dbd22ba3bd0df8f385bdac3e9f8be207-Paper.pdf)
11. [TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling](https://mlanthology.org/iclr/2025/gorishniy2025iclr-tabm/)
12. [\[PDF\] The Fairness of Risk Scores Beyond Classification: Bipartite Ranking and the xAUC Metric](https://www.semanticscholar.org/paper/The-Fairness-of-Risk-Scores-Beyond-Classification:-Kallus-Zhou/710e0e9b32b8009597ee40998862c6f41f856eee)
13. [Disparate Censorship & Undertesting: A Source of Label Bias in Clinical Machine Learning](https://arxiv.org/pdf/2208.01127)
14. <https://arxiv.org/pdf/2509.19884>
15. [Calibration](https://dswok.com/Metrics-and-losses/Calibration)
16. [Kuaishou PEPNet scales embeddings and DNN units… · AGI Hunt](https://agihunt.info/en/papers/2302.01115)
17. [3 Idiots' Approach for Display Advertising Challenge by Yu-Chin Juan, Yong Zhuang, and Wei-Sheng Chin - kaggle-2014-criteo pdf - PDF Archive](https://www.pdf-archive.com/2015/10/30/kaggle-2014-criteo/)
18. [Outbrain Click Prediction](https://www.kaggle.com/c/outbrain-click-prediction/discussion/27923)
19. [Understanding the Limits of Deep Tabular Methods with Temporal Shift](https://arxiv.org/pdf/2502.20260)
20. [\[Paper Note\] Understanding the Limits of Deep Tabular Methods with Temporal Shift](https://en.papernotes.org/ICML2025/time_series/understanding_the_limits_of_deep_tabular_methods_with_temporal_shift/)
21. [MCGrad: Multicalibration at Web Scale](https://arxiv.org/html/2509.19884)
