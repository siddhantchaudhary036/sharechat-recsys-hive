# ShareChat RecSys (Kaggle): What Past Competitions Say About Raising a Compliant ROC-AUC Above 0.835

Past competitions suggest the team is already close to the compliant ceiling. The most likely gains tonight are about +0.0005 to +0.0015 on the public leaderboard, not +0.01. The best plan is to bag the peak-LR transformer as a new family in the equal-weight blend, retrain XGB with time-consistency feature-block pruning (the IEEE-CIS and Upstage adversarial-validation method), and choose the two final submissions by walk-forward validation, not by the public score. The gap to the 0.867–0.923 teams is almost certainly the banned request-size signal. In the RecSys 2024 organisers' paper (Kruse et al.), the winner's AUC fell from 88.64 to 76.99 when features that "contained future information, such as how popular the article was going to be" were removed, which shows how much context leakage can be worth.

## TL;DR

- **Tonight (doable, compliant):**
  1. Bag 3–5 seeds of the transformer at peak LR 6e-4 and add it as its own family in a family-equal probability blend.
  2. Run a train-internal adversarial / time-consistency screen over feature blocks, drop drifting blocks, refit XGB, and add it as a separate leg.
  3. Submit a logit-mean variant as a cheap blend check.

  Expected combined gain is about +0.0005–0.0015 public.
- **What does not transfer:** Most "big win" tricks from similar competitions are either already tried by the team (target encoding, ID embeddings, contrastive SSL, stackers) or banned here (train+test DAE, Santander-style test value counts, Amex-style knowledge distillation on test, rank-averaged Ridge stacks, future/context features). Calibration post-processing (Gabibboost, Ainvest) is AUC-invariant.
- **Headroom:** A compliant row-level model on this data probably tops out around 0.837–0.839 public (≈0.843–0.845 on walk-forward validation V2). The 0.0008 gap to the best compliant-looking public team is within the noise between highly correlated submissions. Do not chase it with public-LB-tuned blends.

## Key Findings

### 1. What the RecSys 2023 ShareChat winners actually did

**Layer 6 (1st).**
- Model: a 6-block tabular Transformer (embedding dim 128, 8 heads, quantile-binned numeric features as tokens).\[1\]
- Training: joint supervised + contrastive loss (α=0.6), then supervised-only fine-tuning.\[2\]
- Optimiser: AdamW, batch 4096, warm-up over 2,000 iterations to 3e-4, then cosine decay.
- Augmentations: feature corruption (5–25% of features), embedding Bernoulli masking (rates 0.05–0.25) and dropout "model perturbation".
- Hyperparameters were chosen on 5-seed ensembles.
- Log-loss ablation: LightGBM 0.3615, XGBoost 0.3582, supervised Transformer 0.3471, +augmentation 0.3448, joint contrastive 0.3297. By augmentation: feature corruption 0.3417, embedding perturbation 0.3438, model perturbation 0.3455, FC+EP 0.3337, all three 0.3297.\[2\]

Why it matters here: their gain came from a heavily overfitting 2M-parameter model on 3.4M rows, where self-supervised learning acted as regularisation.\[2\]\[3\] The team's single-objective InfoNCE/contrastive attempt (−0.00044) and input corruption did not reproduce it. The untried twist is the **two-phase schedule**: joint pretrain, then supervised-only fine-tune, with all three augmentations combined. That is a post-deadline project, not a tonight project.

**Intel (2nd).**
- Privacy-preserving feature classification, plus bipartite user–ad GNN embeddings (supervised and self-supervised) and similarity-graph GNN embeddings, fed to LightGBM/XGBoost.\[4\]
- Final model: an ensemble of 3 GBDTs on different feature sets.\[5\]

This depends on ID graphs. With about 95% of evaluation users unseen and ID encodings already failing for the team, it does not transfer.

**Upstage (9th, single LightGBM).** This is the most transferable recipe.
- Adversarial validation per feature; dropped features with adversarial AUC ≥ 0.75.
- Validated on the last training day.
- "Denoised" artificially noised continuous features: their unique values form an arithmetic grid (Δ≈0.0385 or 0.5711), so dividing by Δ gives integers.
- Leaderboard progression: vanilla 6.467 → +frequency encoding 6.265 → +denoising 6.219 → +CatBoost encoding/feature engineering 6.072 → tuned 6.059.
- CatBoost looked better locally but worse on the leaderboard.\[6\]

Note: dividing by Δ is a monotone rescale and cannot change a GBDT's splits on that column by itself. Their gain came from using the integers in crosses and frequency encodings.

**Gabibboost (best academic team).**
- Ensemble of CatBoost, LightGBM, HistGB and hybrids, plus a "distribution shift post-processing" and an interval rescaling (a=0.0012, b=1.0060).\[7\]\[8\]\[9\]
- Ainvest (4th) similarly calibrated with y' = y/(y+(1−y)/w), w=0.958.\[10\]

Both are monotone transforms of the whole output, so they leave **global ROC-AUC unchanged**. They helped there only because that metric was log-loss-based (NCE).

### 2. Lessons from other competitions, mapped to this data

| Source | What winners did / measured | Maps here? |
|---|---|---|
| IEEE-CIS Fraud 1st (Deotte/Yakovlev) | "Time consistency": per the NVIDIA Technical Blog, Deotte built 242 single-feature models, "each model was trained using one feature on the first month... and then predictions were tested on the last month"; inconsistent features were dropped (e.g., block V322–V339) | **Yes**: matches the team's lead that latent sums are stable while other blocks decay |
| Upstage RecSys 2023 | Adversarial AUC ≥ 0.75 → drop feature\[6\] | **Yes**, done train-internally (early vs late train) to stay clearly compliant |
| Microsoft Malware | Giba (Kaggle discussion): version features gave "train CV AUC 0.74+ and public/private test around 0.69x", and pseudo time-split validation "decreased the validation AUC to 0.71". In the same thread a team ranked 1084 on public reported finishing 4th on private | **Yes** as a shake-up warning: trust walk-forward validation |
| Porto Seguro 1st (Jahrer) | DAE with 15% swap noise; blend of 5 NNs on DAE activations + 1 LightGBM; Jahrer: "even tuning of linear blending weights failed. So I stick with all w=1" | Partly: the DAE must be fit on train only here (Jahrer used train+test). Equal-weight blending agrees with the team's finding |
| Facebook ads (He et al. 2014) | GBDT leaf indices as categorical features into LR cut normalized entropy by >3.4%; almost all gain came from the first 500 trees\[11\] | Weak: the team's stackers on top of XGB already failed. Only a different twist (leaf tokens into an NN) is untried |
| NVIDIA RecSys 2020/2021 | XGBoost + K-fold target encoding (smoothing 20), count encoding, difference lags. 2021: 5 XGB + 3 NN, stacked | No: target/count encodings already failed because of cold users\[12\]\[13\] |
| Amex 14th (Deotte) | Transformer trained by knowledge distillation from LightGBM on train OOF + test predictions, then fine-tuned\[14\] | Only the train-OOF part is compliant; the test part is pseudo-labelling (banned) |
| Santander 1st | Per-feature value-frequency "magic", after removing fake test rows\[15\] | No: needs test counts; this data has no synthetic-row structure |
| RecSys 2024 (Ekstra Bladet) 1st ":D" | Transformer + LightGBM + CatBoost; winner AUC 89.24. Kruse et al.: removing future-info features dropped AUC 88.64 → 76.99 | Shows that context/leak features dominate in these challenges, i.e., request size here |

### 3. Ensembling highly correlated legs: what the evidence says

- **Gains from clever blending of correlated GBDT/NN legs are tiny:**
  - Playground S5E11: hill climbing improved the winner's ensemble by 0.00013 after one iteration and 0.00025 after five; 6th place went CV 0.928071 → 0.92853, private 0.92923 → 0.92947.\[16\]
  - S6E3 (Deotte 1st, 150 models): ensemble OOF AUC 0.91985 vs best single TabM 0.918788, about +0.001 for 150 diverse models.\[17\]
- **Regularised linear stackers now beat hill climbing, and positive-only weights are safer.** Deotte (S6E3): "using Log Reg or Ridge performs better than HC".\[17\] The hillclimbers README quotes him: restricting to positive weights is "safer and more likely to generalize" on small data.\[18\] The team's V2 window is small (~13h), which explains why Caruana and stackers lost to equal weights.
- **Probability vs logit vs rank averaging:**
  - Amazon Employee Access: weighted probability average 0.91121 private beat rank-weighted 0.90916.\[19\]
  - Histopathology: simple average 0.9709 beat power-2 0.9702 and rank 0.9689.\[20\]
  - Outbrain: a weighted arithmetic average of logits gave 0.68418 vs 0.67932 best single (MAP@12, not AUC).\[21\]
  - Rank averaging is banned here anyway. Logit or probability means are per-row transforms and compliant.
- **Diversity from data views and feature subsets:** Amex 21st ensembled ~60 prediction sets "with diversity obtained from different models, feature sets, and data views", and older models trained on feature subsets made the cut.\[22\] This is the most credible remaining blend lever, but the team's 0.975–0.99 logit correlations mean the ceiling is low.

### 4. Final-submission selection

- Deotte (S6E3) picked both finals by CV: "both achieved a better CV score than my Hill Climbing ensemble".\[17\]
- S6E2 1st: the very highest-CV variant was slightly overfit; a model dropped for that reason improved private.\[23\]
- IEEE-CIS 41st: the blend (public 0.9586 / private 0.9363) beat the single big LGBM (0.955 / 0.9339).\[24\] This is the case for submitting a robust blend rather than a single leg.
- RSNA 3rd skipped its two best-public submissions because CV and simulated private were worse.\[25\]

**Noise check (my calculation, Hanley–McNeil approximation).** The public ~40% of test has roughly 20.7k positives and 394k negatives at AUC 0.835, so the standard error of an absolute public AUC is ≈0.0018. For two submissions correlated at ρ≈0.98, the paired-difference SE is roughly √(2(1−ρ))×0.0018 ≈ 0.0004. Public differences under ~0.0008 between your variants are therefore barely distinguishable from noise.

## Ranked Table of Untried, Compliant Ideas

| # | Idea | Source | Expected public gain | Time / cost | Risk | Tonight? |
|---|---|---|---|---|---|---|
| 1 | Bag 3–5 seeds of transformer at peak LR 6e-4, add as its own family; family-equal probability mean | Layer 6 (5-seed ensembles, transformer core); Porto Seguro equal weights | +0.0003–0.0008 | 1–3h H100 | Low | **Yes** |
| 2 | Train-internal time-consistency / adversarial block pruning, refit XGB as new leg | IEEE-CIS 1st; Upstage (AUC≥0.75); Microsoft Malware | +0.0002–0.0015 (high variance) | 1–2h GPU XGB | Medium | **Yes** |
| 3 | Blend-space variants: family-equal vs row-equal, probability vs logit mean | Outbrain logit average; Amazon / Histopathology | 0 to +0.0003 | Minutes | Low | **Yes** |
| 4 | "Stable-core" XGB: latent sums + embeddings + crosses + only the time-consistent blocks, with heavier regularisation | IEEE-CIS time consistency; Malware "features that don't change much over time" | Diversity leg; +0–0.0005 in blend | 1h | Low–Med | **Yes** |
| 5 | Train-only DAE (swap noise 15%) activations → TabM/XGB leg | Porto Seguro 1st | 0 to +0.001 | 3–5h | Medium (corruption/SSL already weak here) | Stretch |
| 6 | Grid-denoising of masked numeric columns (detect Δ, integerise) for NN inputs only | Upstage RecSys 2023 | ~0 to +0.0003 | 30–60 min | Low | Stretch |
| 7 | Two-phase Layer 6 schedule: joint contrastive (α=0.6, FC+EP+MP) pretrain → supervised fine-tune | Layer 6 1st | 0 to +0.002 (uncertain) | 6–12h + HPO | High | **Post-deadline** |
| 8 | Train-OOF distillation of the 19-model ensemble into one TabM/transformer (no test rows) | Amex 14th (compliant half only) | 0 to +0.001 | Needs full OOF; 1 day | Medium | **Post-deadline** |
| 9 | GBDT leaf indices as tokens into transformer/TabM | Facebook 2014 | 0 to +0.0005 | 4–6h | Medium | **Post-deadline** |

## Top 5 Recipes for Tonight

**1. Bagged peak-LR transformer as a new family.**
- Train 3–5 seeds at peak LR 6e-4 with the current tokenized-transformer setup, full refit on all 1.54M rows. Use the epoch count fixed from V2; do not early-stop on test.
- Average the seeds in probability space to make one "transformer-6e-4" family prediction.
- Build the blend as the mean of family means (XGB, CatBoost, TabM, transformer-6e-4, Arsen GBDTs, TabR/RealMLP), not the mean of 19 legs. That stops the many XGB/LGB variants from dominating.
- Check on V2 first. Accept it if V2 ≥ the current blend −0.0001; the main purpose is lower variance.
- Compliance: row-only inputs, equal weights; no rank transform.

**2. Time-consistency block pruning (train-internal).**
- Define blocks: each 13-column counter window, the popularity counters 255–286, the 313–622 sub-blocks (e.g., 28-column lag groups, with 488–512 kept separate), author-conditioned 408–419, account-age, hour, each embedding/bias set, and the cross dots/latent sums.
- Score each block's temporal stability in two ways:
  - (a) Deotte-style: XGB on the block alone, fit on the first ~36h and scored on the last ~13h vs in-window CV AUC. Flag blocks whose AUC drops sharply.
  - (b) Upstage-style: a classifier predicting "late train vs early train" from the block. Flag blocks with drift AUC ≥ 0.75 whose removal does not hurt V2.
- Retrain the best XGB (depth 6, lr 0.05, num_parallel_tree 3) without the flagged blocks. Keep it if V2 is within −0.0002 of the full model, because it is then a more time-robust leg for the 78h test horizon.
- Compliance: uses train only. Do not use a train-vs-test adversarial model if there is any doubt about "statistics fitted on test".

**3. Blend-space sanity variants.**
- Compute V2 for (i) the current probability mean of 19, (ii) the family-equal probability mean, and (iii) the family-equal logit mean.
- Expect differences under 0.0002. Use this only to pick, never to fit weights.
- Compliance: logit and probability means are per-row; rank averaging stays out.

**4. Stable-core XGB diversity leg.**
- Features: latent sums, 49 cross dots, PCA components, biases, plus only the blocks that pass step 2.
- Settings: stronger regularisation (min_child_weight ×4, colsample 0.5) and the same num_parallel_tree 3.
- It should score ~0.001–0.002 lower alone but decorrelate slightly. Include it only if it raises the V2 blend.

**5. Choosing the two finals.**
- Final A: the best V2 blend (likely family-equal, including the transformer-6e-4 bag).
- Final B: a structurally different robust variant, e.g., the same blend with the time-pruned XGB replacing the full-feature XGB family, or the current 0.83529 submission if nothing beats it on V2.
- Do not select a variant only because it is +0.0003 on public. That is within paired noise.

## Ideas That Likely Do NOT Transfer

- **Target, count and CatBoost encodings, and ID embeddings (NVIDIA RecSys 2020/2021, Upstage):** already failed. With about 95% of evaluation users unseen, user-side history encodings have no support.
- **Graph/GNN features (Intel 2nd):** rely on user–item edges; cold users and failed item encodings make them a poor fit.
- **Santander "magic" counts and Porto Seguro train+test DAE:** need statistics fitted on test, which is banned. Only a train-only DAE is allowed, and the team's corruption/SSL results suggest a small upside.
- **Amex test-set distillation, pseudo-labelling, RecSys 2021 stage-2 models built with validation-period features:** banned.
- **Calibration / "pessimistic rescaling" / distribution-shift post-processing (Gabibboost, Ainvest):** global monotone transforms leave ROC-AUC unchanged.
- **Ridge on rank-transformed predictions (Playground S5E12 winner), rank averaging:**\[26\] banned here. Level-2 stackers already lost to equal weights on the team's small validation window.
- **Hill climbing with negative weights:** small, noisy gains elsewhere (≈0.0001–0.0005). The team already saw Caruana lose and LR get a negative weight, which is the classic overfit signature.
- **Multi-task heads (WeChat 2021-style: four actions with weights 1:2:3:4):**\[27\] this competition has a single "watched" label, so there are no auxiliary targets.

## Remaining Headroom (Honest Estimate)

- **Blend is saturated.** The best single legs are already at V2 ~0.8410 and the blend ceiling is ~0.842 at either 4 or 20 legs. Comparable competitions show 100+-model ensembles adding about +0.001 over the best single model.
- **Feature space looks largely mined.** The strongest signal, frozen recommender-tower logits (latent-sum AUC 0.779; LR on dots+biases 0.811), is already captured, and many feature-engineering directions came back neutral.
- **Likely compliant ceiling:** 0.837–0.839 public, i.e., +0.001 to +0.004 over 0.83529. The upper end probably needs post-deadline work (Layer 6-style two-phase SSL transformer, train-OOF distillation).
- **Tonight:** realistically +0.0005 to +0.0015.
- **The 0.867–0.923 cluster** is consistent with the +0.055 request-size signal. RecSys 2024 shows the same pattern: removing future/context features cost the winner ~11.7 AUC points. No compliant technique from past competitions closes that gap.

## Caveats

- Kaggle writeup quotes were read from search-result text, not full pages, because Kaggle pages render with JavaScript. The Layer 6 and Upstage numbers come from the full papers.
- RecSys 2023 was scored on log-loss/NCE, so its gains do not translate one-to-one into ROC-AUC.\[6\]
- Whether the public 40% is a time-ordered slice is unknown here. In IEEE-CIS it was: per Kaggle discussion #101040, "the public leaderboard represents the first 20% of the test set (as determined by TransactionDT)". If the same holds here, time-robust legs matter more for private than public scores show.
- "Train-vs-test adversarial validation" could be read as fitting statistics on test. The train-internal version avoids that ambiguity.
- Expected-gain figures are judgement calls based on the cited magnitudes and the team's own results, not measurements on this data.

## Sources

1. [RecSys Challenge 2023 1st Place](https://layer6.ai/publications/recsys-challenge-2023-1st-place-robust-user-engagement-modeling-with-transformers-and-self-supervision/)
2. [Robust User Engagement Modeling With Transformers and Self Supervision](https://www.cs.toronto.edu/~mvolkovs/Recsys_2023.pdf)
3. [Maksims Volkovs on LinkedIn: RecSys 2023 - Challenge - RecSys](https://www.linkedin.com/posts/maksimsvolkovs_recsys-2023-challenge-activity-7110283799904620544-pqxT?trk=public_profile_like_view)
4. [GitHub - intel/recsys2023-intel-submission](https://github.com/intel/recsys2023-intel-submission)
5. [Team Intel Ranked #2 in ACM RecSys Challenge 2023! - Intel Community](https://community.intel.com/t5/Blogs/Tech-Innovation/Artificial-Intelligence-AI/Team-Intel-Ranked-2-in-ACM-RecSys-Challenge-2023/post/1534325)
6. <https://arxiv.org/html/2310.03778>
7. [Pessimistic Rescaling and Distribution Shift of Boosting Models](https://dl.acm.org/doi/pdf/10.1145/3626221.3627288)
8. [(PDF) Towards the Evaluation of Recommender Systems with Impressions](https://www.researchgate.net/publication/363645705_Towards_the_Evaluation_of_Recommender_Systems_with_Impressions)
9. [Pessimistic Rescaling and Distribution Shift of Boosting Models for Impression-Aware Online Advertising Recommendation](https://dl.acm.org/doi/10.1145/3626221.3627288)
10. [GitHub - colorblank/recsys-challenge-2023 · GitHub](https://github.com/colorblank/recsys-challenge-2023)
11. [Practical Lessons from Predicting Clicks on Ads at Facebook](https://quinonero.net/Publications/predicting-clicks-facebook.pdf)
12. [Winning Solution of RecSys2020 Challenge: GPU Accelerated Feature Engineering and Training for…](https://medium.com/rapids-ai/winning-solution-of-recsys2020-challenge-gpu-accelerated-feature-engineering-and-training-for-cd67c5a87b1f)
13. [Winning the RecSys2021 Challenge by a Diverse Set of XGBoost and Neural Network Models](https://medium.com/nvidia-merlin/winning-the-recsys2021-challenge-by-a-diverse-set-of-xgboost-and-neural-network-models-4c5422a642d8)
14. [14th Place Gold](https://www.kaggle.com/competitions/amex-default-prediction/writeups/chris-deotte-14th-place-gold-nn-transformer-using-)
15. [Santander Customer Transaction Prediction](https://www.kaggle.com/c/santander-customer-transaction-prediction/discussion/89562)
16. [1st place - A lot of features, a lot of models, and a little bit of luck](https://www.kaggle.com/c/playground-series-s5e11/writeups/1st-place-a-lot-of-features-a-lot-of-models-an)
17. [1st Place - GPT5.4, Gemini3.1, ClaudeOpus4.6 - KGMON Playbook!](https://www.kaggle.com/competitions/playground-series-s6e3/writeups/1st-place-gpt5-4-gemini3-1-claudeopus4-6-kgm)
18. [GitHub - Matt-OP/hillclimbers: A python module that uses hill climbing to iteratively blend machine learning model predictions. · GitHub](https://github.com/Matt-OP/hillclimbers)
19. [GitHub - kaz-Anova/ensemble\_amazon: Code to share different ensemble techniques with focus on meta-stacking , using data from Amazon.com - Employee Access Challenge kaggle competition · GitHub](https://github.com/kaz-Anova/ensemble_amazon)
20. [Histopathologic Cancer Detection](https://www.kaggle.com/c/histopathologic-cancer-detection/discussion/80979)
21. [How Feature Engineering Can Help You Do Well in a Kaggle Competition](https://www.kdnuggets.com/2017/07/feature-engineering-help-kaggle-competition-3.html)
22. [21st Solution and Code Sharing](https://www.kaggle.com/competitions/amex-default-prediction/writeups/angus-ryota-joe-21st-solution-and-code-sharing)
23. [1st Place Solution — Diversity, Selection, and Trusting the CV–LB Relation](https://www.kaggle.com/competitions/playground-series-s6e2/writeups/1st-place-solution-diversity-selection-and-t)
24. [41st place solution](https://www.kaggle.com/competitions/ieee-fraud-detection/writeups/lets-try-not-to-drop-1000-places-41st-place-soluti)
25. [3rd Place Solution (Part of data processing and Image-level model)](https://www.kaggle.com/c/rsna-breast-cancer-detection/discussion/391725)
26. [1st Place Solution](https://www.kaggle.com/competitions/playground-series-s5e12/writeups/1st-place-solution-hill-climbing-ridge-ensembl)
27. [AdaTask: A Task-aware Adaptive Learning Rate Approach to Multi-task Learning](https://arxiv.org/pdf/2211.15055)
