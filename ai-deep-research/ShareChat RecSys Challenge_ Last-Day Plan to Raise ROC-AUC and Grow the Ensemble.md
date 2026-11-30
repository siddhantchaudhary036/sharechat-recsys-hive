# ShareChat RecSys Challenge: Last-Day Plan to Raise Public/Private ROC-AUC and Grow the Ensemble

The highest expected-value use of the remaining ~10 hours is not a new model family. It is (1) checking whether the drifting day/night popularity block (feature255–286) is hurting you out of time, (2) adding a few *strong* new full-refit legs (a bagged peak-LR transformer, feature-subset/negative-downsampled XGB bags, top-k TabM) to the existing equal-weight probability mean, and (3) spending your 2 final picks on one broad equal-weight blend plus one drift-hedged variant. Realistically, expect +0.0002 to +0.0008 public AUC. That is enough to pass #46 (0.83609, +0.0008 above you) only if most of it materialises, and it is close to the noise floor of the public split itself.

## TL;DR
- **Do today:** run a 1–2 h XGB ablation that drops or hour-normalises (train statistics only) the cyclic popularity block 255–286, plus an IEEE-CIS-style time-consistency screen. Then add 3 strong, cheap leg families (6-seed transformer at peak LR 6e-4, full refit; XGB bags with column subsampling and negative downsampling; TabM on top-250 features). Rebuild the **equal-weight probability mean** over legs with V2 ≥ ~0.8398 and submit it. Each step is backed by published evidence (TabReD, IEEE-CIS 1st place, TalkingData 1st place, the forecast-combination literature) and by your own measurements.
- **Ensemble growth:** your legs are 0.975–0.988 logit-correlated. Adding more legs can therefore only reduce the ~2% "independent" share of error variance, which is why going from 4 to 20 legs gave just +0.0005 on V2. Add strength, not count. Keep equal weights (or bagged Caruana shrunk 50% toward equal). Treat logit vs probability averaging as a tie, and never use rank averaging (it is on your compliance ban list).
- **Final 2 picks:** Pick A = the best broad equal-weight blend (today's new one if its paired V2 delta is ≥0 and public ≥ 0.8352, otherwise the 0.83529 file). Pick B = a deliberately different hedge on the biggest unknown (time drift): the drift-robust variant (popularity block removed or normalised). Don't spend Pick B on a near-duplicate. Public differences under ~0.0002 between your blends (0.83529 vs 0.83526 vs 0.83525) are noise.

## Key Findings

**1. You are at the blend ceiling. Remaining gains come from leg strength and out-of-time robustness, not from more diversity.**
- Local evidence: the V2 half2 blend ceiling is ~0.8420 whatever the pool size (4-leg Caruana 0.84154 vs 20-leg 0.84201). Blend weight flows to the strongest legs, and logit correlation is 0.975–0.988.
- Theory: for M legs with pairwise correlation ρ, ensemble error variance ≈ ρσ² + (1−ρ)σ²/M. At ρ ≈ 0.98, an infinite ensemble removes at most ~2% of error variance. This is why more weak-but-different legs (DCN-v2 0.83605, PairTower 0.83643) cannot move the ceiling.
- Benchmark evidence: TabArena finds that cross-family post-hoc ensembles beat single models, and that a model's ensemble contribution does not track its solo rank. But it also finds that RealMLP and ModernNCA get inflated ensemble weights from *validation overfitting*, while TabM is comparatively resistant.\[1\]\[2\] That fits your result that optimised weights lose to equal weights on public.

**2. Equal weights beating Caruana is the expected outcome, not a fluke.**
- The "forecast combination puzzle" (Stock & Watson; Smith & Wallis 2009; Claeskens et al.) is the repeated finding that simple averages beat estimated "optimal" weights out of sample.\[3\]\[4\]\[5\] The reason is that weight estimation adds variance and bias. When the true gain from optimal weights is small, as it is with near-collinear legs, estimation error dominates.\[6\]\[7\]
- Caruana et al. (ICML 2004) and "Getting the Most Out of Ensemble Selection" (ICDM 2006) both report that forward selection overfits the hillclimb set, especially with small hillclimb sets and large libraries. Their fixes are bagged selection, sorted initialisation and cross-validated selection.\[8\]\[9\]\[10\]\[11\]\[12\]
- Your 25 Nov results (Caruana 0.83491 vs equal mean 0.83529) match this. Your hillclimb set (V2 half1, ~194k rows, ~10k positives) is temporally offset from test, so weight estimates carry a time-shift bias as well as variance.

**3. Time shift is the main unexplained risk, and the literature says sophisticated shift methods don't help. Feature hygiene and data freshness do.**
- TabReD (Rubachev, Kartashev, Gorishniy & Babenko, arXiv 2406.19380) describes itself as "a collection of eight industry-grade tabular datasets" and reports that "evaluation on time-based data splits leads to different methods ranking". On those splits, "GBDT and MLP with embeddings (MLP-PLR) are the overall best models." The OOD methods (DeepCORAL, and DFR, which fine-tunes on the latest training instances) "do not improve upon the MLP baseline". XGBoost's margin over MLPs shrinks under temporal shift, and seed spread is larger on time-split test sets.\[13\]
- So do not expect a shift-robust architecture to close your ~0.006 CV-to-public gap. The levers that have worked in comparable competitions are feature hygiene and freshness.
- The IEEE-CIS 1st place team (Chris Deotte / Konstantin Yakovlev) used "time consistency" screening. Their "1st Place Solution – Part 2" write-up describes it as: "train a single model using a single feature (or small group of features) on the first month of train dataset and predict isFraud for the last month". Features whose validation AUC was not above 0.5 were dropped; for example, "the block V322-V339 failed 'time consistency' and was removed from our models."
- Facebook's "Practical Lessons from Predicting Clicks on Ads" shows that performance degrades as the delay between training and test grows ("data freshness matters"). Their contextual features depend more on freshness than historical features do.\[14\]\[15\]
- Your data has a clear candidate for a drifting feature. Popularity counters 255–286 follow a ~12 h cycle, and f279 hit a median of 5.1M on the first test night versus 400k for train nights. Trees extrapolate flat beyond the training range, and PLE/quantile bins saturate at the top bin. Rows in that regime are out of distribution for every leg at once, which is exactly the kind of error ensembling cannot average away.

**4. The sponsor's own paper confirms your best signal is the right one and explains why NN-over-GBDT won't happen here.**
- ShareChat's FIRE'23 paper, "On Gradient Boosted Decision Trees and Neural Rankers: A Case-Study on Short-Video Recommendations at ShareChat" (Jeunen, Mehrotra et al., arXiv 2312.01760, DOI 10.1145/3632754.3632940), trains on 7 days and tests on the next day. It reports Video Play ROC-AUC 0.8096 for MMoE vs 0.7907 for CatBoost, on ~500 features with ~5% positives. Its abstract says neural nets' "ability to handle large training data size, user- and item-embeddings allows for more accurate models than GBDTs", while "GBDTs … can provide an equally accurate model at a lower cost."
- It builds historical features as dot products between the candidate item embedding and the mean of the user's last-20 engaged-item embeddings.\[16\] That matches your finding that off-diagonal user×video dot products (univariate AUC 0.779) are the dominant signal.
- It attributes the neural advantage to "better handling of historical categorical features due to embeddings" and to scale. MMoE gained from 20M→9B rows while CatBoost stagnated, and "the performance of both … is similar on smaller datasets."\[16\]
- You have 1.5M rows and ~95% unseen users. Both neural advantages are absent, which explains why your XGB (0.84100) and TabM (0.84076–0.84109) are tied rather than NN-dominated.

**5. Layer 6's 2023 recipe (transformer + contrastive SSL) does not transfer here, and your local evidence should win.**
- Layer 6 (Lu & Volkovs, RecSys Challenge 2023 1st place) credit self-supervised learning with reducing overfitting and enabling larger models.\[17\]\[18\]\[19\]\[20\]
- You measured contrastive SSL at −0.00044 and input corruption as negative. With ~1.5M rows and pretrained-recommender embeddings already supplying the representation, SSL has little to add. Do not revisit it today.

**6. Public information on this specific competition is thin.**
- ShareChat staff posts on LinkedIn confirm the competition (kaggle.com/competitions/sharechat).\[21\] They describe it as building "a model that predicts how likely a user is to engage with a post" on "real, anonymised data from Indian users", with prizes of ₹1,00,000 / ₹50,000 / ₹30,000 and a fast-tracked interview process. It is a recruiting competition.\[22\]\[23\]
- A public notebook list on GitHub (avikds) includes "ShareChat RecSys Challenge: Latent Geometry, Out-of-Time Temporal Modeling, and Multi-Model Stacking".\[24\] The title suggests at least one other team validates out-of-time, but that is an inference from a title only.
- I could not independently confirm the public/private percentage, whether the split is random or by time, or the text of Arsen Zakaryan's, aryadev7's or Kunal Aarse's notebooks. None of these Kaggle pages were indexed or fetchable. Treat the "40% public" figure as coming from your brief, not as verified here.

## Details

### Section 1 — Do today (next ~10 h), ranked by expected gain per hour

**0. Housekeeping (15 min, zero risk): count your remaining submission slots in UTC.**
- Kaggle's daily submission limit normally resets at 00:00 UTC, which is 05:30 IST. The deadline (23:59 IST, 25 Nov) is 18:29 UTC.
- Any of your "25 Nov" submissions made before 05:30 IST counted against the 24 Nov UTC quota. You may therefore have more than one slot left. Check the submissions page timestamps before planning around a single slot.
- Also confirm on the leaderboard page header what percentage of test is public. That page normally states it, and it is the one fact that changes the selection logic.\[25\]\[26\]

**Action 1 — Drift ablation of the popularity block + time-consistency screen (≈1.5–2 h on GPU, ≈$1–3).**
- *Recipe:* using your exact XGB config (depth 6, lr 0.05, num_parallel_tree=3, 797 cols), train on V2 fit rows in three variants:
  - (a) baseline;
  - (b) all of 255–286 dropped;
  - (c) 255–286 replaced by hour-of-day–normalised versions, x / median_train(x | hour) and log(x) − mean_train(log x | hour), with medians and means computed on **train only** (compliant: a global train statistic applied row-locally).
- Score each on V2 half2 **and** on the 48–60 h horizon slice, where you measured −0.00222 decay.
- In parallel, run the IEEE-CIS time-consistency screen: for each feature (or each 13-column counter block), fit a tiny single-feature GBDT on the first ~24 h of train and score AUC on the last ~13 h.\[27\] Flag anything whose out-of-time AUC is ≤0.5 or that flips sign/importance relative to in-time.
- *Decision rule:* if (b) or (c) is within −0.0002 of baseline on V2, prefer it for Pick B. V2 cannot contain the 5.1M-night regime, so a flat V2 score plus removed extrapolation risk is a net win out of time. If it costs more than −0.0005 on V2, keep the block in Pick A and use (c) only as a hedge leg.
- *Expected gain:* 0 to +0.001 on private/public (highly uncertain); ~0 on V2.
- *Evidence:* IEEE-CIS 1st place time-consistency selection; TabReD (time splits change rankings); your own data (f279 shift; unexplained ~0.004–0.005 of the CV-to-public gap; adversarial validation showing test is no more different than day-to-day, which means the shift is cyclical/level-driven rather than structural).\[28\]\[29\]\[30\]\[31\]
- *Compliance note:* choosing features from **train-only** out-of-time tests is clean. Choosing them from test-distribution inspection is a grey area under "no statistic fitted on test", so justify the decision with the train-only screen.

**Action 2 — Bag the peak-LR transformer and full-fit it (≈1.5–2.5 h on H100, ≈$5–10).**
- *Recipe:* 6 seeds at peak LR 6e-4 (your +0.00089 single-seed finding), same 81-token 6×128 architecture, and the same fixed epoch count rescaled for full train. Then add the seed-averaged prediction as **one** leg.
- *Expected gain:* +0.0001 to +0.0003 to the blend. The +0.00089 is ~1.8 seed-sd (sd 0.0005), so it is suggestive, not proven. The transformer is your most different strong family (it got 0.06 Caruana weight at 0.83995), and lifting it toward 0.8410 is the cheapest way to add *strength* to a different family.
- *Evidence:* deep-ensemble robustness under shift (Ovadia et al., NeurIPS 2019, which included online-ad data; Snoek's NeurIPS 2019 workshop slides on the paper summarise: "Deep ensembles are more robust to dataset shift & consistently perform the best across most metrics; relatively small ensemble size (e.g. 5) is sufficient"); your local seed-bagging gains (+0.003 for XGB early on).
- *Risk:* LR 6e-4 may be less stable on full data. Keep the old transformer as fallback.

**Action 3 — XGB diversity bags via column subsampling and negative downsampling (≈1–2 h GPU, ≈$2–4).**
- *Recipe:* 5 XGB runs with your best config but colsample_bytree 0.6, subsample 0.8, and different seeds. Then 5 more runs on **negatively downsampled** data: all positives plus a 30–50% random sample of negatives, different seed per bag, rounds rescaled. Average each set into one leg.
- AUC is invariant to the monotone calibration shift that downsampling causes, but the average must be taken in a common space. Either convert each bag back with p' = p / (p + (1−p)/w), where w is the negative sampling rate, or average in logit space, where the shift is a constant offset.
- *Expected gain:* +0.0000 to +0.0002. Bagging over rows and columns de-correlates GBDT legs more than seed changes alone.
- *Evidence:* TalkingData 1st place (flowlight & komaki, private LB 0.98432) downsampled negatives until positives and negatives were equal, which their slides describe as discarding 99.8% of negatives and cutting training data from about 200M rows to about 1M. They bagged models over downsampled datasets, each generated "with a different random seed" (their GitHub repo's bagging_size parameter). He et al. (Facebook) found negative downsampling can improve models when recalibrated. The Amex 1st place LightGBM used feature_fraction 0.05 with DART, an extreme column-subsampling regime.
- *Skeptical note:* at your 5% positive rate, downsampling throws away much less redundancy than at TalkingData's 0.2%. Expect diversity, not a single-model gain. Your XGB single-seed sd is ~0.0001, so a gain smaller than that is invisible.

**Action 4 — Top-k feature selection for your in-house TabM and XGB (≈1.5 h, ≈$3–5).**
- *Recipe:* rank features by XGB gain averaged over your 4 walk-forward folds (not one fold; single-fold HPO didn't transfer). Train TabM (k=32, 3×512, PLE 32 bins, 4 epochs) on the top 250 and top 400, 4 seeds each.
- *Expected gain:* +0.0000 to +0.0003. Arsen's top-250 selection lifted his TabM to your best leg (0.84109 vs your 0.84076).
- *Evidence:* your local Arsen result. Home Credit Default Risk winners (deepsense.ai: 10,000+ features → 2,000 by importance) also used importance-based selection. TabReD notes feature-rich industrial data contains many uninformative or correlated features that affect model choice.\[28\]\[30\]\[31\]\[32\]

**Action 5 — Refit round scaling sanity check (30 min, CPU).**
- When refitting on full train (1.537M rows vs the 1.15M V2 fit), scale boosting rounds by ~1.1–1.3× the early-stopped count. That is roughly the data ratio raised to a sub-linear power.
- A widely shared TalkingData practice (as summarised in a solution write-up) is "retrain on all data using 1.2 times the number of trees found by early stopping".\[33\]
- Check what your full-refit XGB used. If it used 1.0×, a 1.2× variant is a free extra leg; average the two rather than choosing.
- *Expected gain:* 0 to +0.0002.
- *Evidence on recency:* your recency-weighting results were mixed, and the extra rows are the freshest 13 h (Facebook freshness).\[14\] Full refit is the right default. Do not upweight the last hours beyond what full refit already does unless the V2 test shows a gain above 0.0002.

**Action 6 — Assemble and submit the "broad strong" blend (30 min).**
- *Recipe:* equal-weight **probability** mean over all full-refit legs with V2 ≥ ~0.8398. Treat each seed-bag as one leg so that Arsen v1's 8 legs do not silently carry 8/19 of the weight.
- Compute on V2 half2: (i) per-leg equal, (ii) per-family equal (GBDT / TabM / transformer / TabR+RealMLP), (iii) logit mean. Choose by a paired bootstrap over V2 half2 rows (≥1,000 resamples).
- Submit the one that beats the current 19-leg equal mean on paired bootstrap with P > 0.7. If none does, submit (i).
- *Expected gain:* +0.0001 to +0.0005 total, combining Actions 2–4.

**Statistical reality check (my calculation, Hanley–McNeil approximation).**
- Assume public is ~40% of 1.037M rows: ~415k rows, ~20.7k positives.
- At AUC ≈ 0.835, the standard error of a single submission's public AUC is ≈0.0017. Private (60%) is ≈0.0014.
- Paired differences between your 0.99-correlated blends have far smaller SE, but the 0.00001–0.00004 spreads among your three 25 Nov blends are certainly noise.
- The 0.0008 gap to #46 is within plausible public→private reshuffling for *different* teams' models.\[34\]\[35\] A robust blend can move into or out of that band on private without any further work.

### Section 2 — Ensemble growth strategy

**What to add (in order):**
- (1) the bagged LR-6e-4 transformer;
- (2) top-k TabM (in-house), 4 seeds;
- (3) XGB column/negative-downsample bags;
- (4) 1.2×-rounds XGB refit;
- (5) the hour-normalised-popularity XGB as a hedge leg.

Do **not** add DCN-v2 (0.83605), PairTower (0.83643) or HCT-ODST (0.83659). At ρ ≈ 0.98 and −0.004 below the top legs, equal weighting makes them net negative, and Caruana already gives them ~0 weight.

**How many seeds:**
- TabM single-seed sd ~0.00007 and BatchEnsemble k=32 already average internally, so 4 seeds is enough.
- XGB: 5 seeds or bags.
- Transformer (sd ~0.0005): 6–8 seeds is the minimum before it is a reliable leg. This is where seeds buy the most.
- Ovadia et al. (per Snoek's NeurIPS 2019 workshop slides) found deep ensembles "more robust to dataset shift" and that a "relatively small ensemble size (e.g. 5) is sufficient."

**How to weight:**
- Equal weight per *leg-bag*, optionally per family. If you want optimised weights, use bagged Caruana (Caruana et al.): 50 bags, each selecting from a random 50% of legs, with replacement and sorted initialisation.\[10\] Then shrink 50/50 toward equal weights.\[11\]\[36\]
- That compromise is the standard response to the forecast-combination puzzle.\[37\] Your public evidence (equal > Caruana by 0.0004) says to shrink heavily.

**Logit vs probability:**
- For AUC with near-calibrated, highly correlated legs, the two orderings barely differ. One simulation (pyplatypus issue #304) found probability and logit means disagreed on 0.10% of rows. The mlwave Kaggle Ensembling Guide notes geometric means can sometimes outperform plain averages.\[38\]\[39\]
- Your public-validated choice is probability mean (0.83529). Only switch if logit mean wins on V2 half2 paired bootstrap by ≥0.0001.
- Never use rank or percentile averaging, even though Kaggle ensembling guides recommend it for AUC.\[39\]\[40\] It is on your own compliance ban list.

**Stacking:** your level-2 stackers were all ≤0, and an 8th-place Playground write-up explicitly warns that "final Logistic Regression or higher-level stacking can easily overfit when many correlated OOFs are used."\[41\] Don't stack.

### Section 3 — Final 2-submission selection

- **Pick A (expected-value pick):** the broadest strong equal-weight blend. That is today's submission if it scores ≥0.8352 public *and* ≥ baseline on V2 half2 paired bootstrap; otherwise the 0.83529 19-leg probability mean. Do not pick on public deltas below ~0.0002 when V2 disagrees.
- **Pick B (hedge pick):** diversify on the axis of greatest uncertainty, which is time drift and the unknown split method. Use the same broad blend, but with the GBDT legs replaced by the drift-robust versions (popularity block dropped or train-hour-normalised) from Action 1. If Action 1 cannot be refit in time, fall back to the 0.5 ours + 0.5 Arsen blend (0.83525). That fallback is at least structurally different (balanced by source) from Pick A.
- **Why not "best public + second-best public":** your top three public files differ by 0.00004 and are ~0.999 correlated. Picking two of them wastes the second slot.
- **If the public/private split is by time:** the private 60% is likely further from train. Then the CV-to-public gap and the horizon-decay measurements imply private will run lower for everyone, and drift-robust features matter more. That strengthens Pick B.
- **If the split is random:** both picks will track public closely, and Pick A is the expected winner.
- Kaggle practitioners commonly advise trusting CV over public when the two disagree.\[42\]\[43\] One documented case (a Competitions Master's chaii write-up) lost a gold medal by not selecting the higher-CV submission.\[42\]\[44\] Here CV and public agree on the direction (equal-weight broad blends), which is reassuring.

### Section 4 — Longer-shot ideas (ranked; mostly after deadline or only if Actions 1–4 finish early)

1. **DART boosting (XGB/LGB).** The Amex 1st place LightGBM used boosting='dart' with feature_fraction 0.05.\[45\] DART decorrelates trees and is often a different-enough GBDT leg. It is slow (2–4× training time) and gains are typically ≤0.0003. Possible today only on H100 with fixed rounds.
2. **Periodic (PLR) numeric embeddings in TabM/MLP.** Gorishniy et al. (NeurIPS 2022) show PLE and periodic embeddings both help MLPs, and TabReD lists MLP-PLR among the best methods under time shift.\[28\]\[46\]\[47\] You already have PLE-32. PLR would be a variant leg with modest expected gain (≤0.0002) and an HPO cost.
3. **GBDT leaf indices / OOF as NN input, or XGB→NN distillation.** This is the GBDT+LR idea from He et al. (Facebook).\[48\] It gives more correlation with XGB, not less. Only worth it if it lifts TabM above 0.8412 on V2.
4. **Segment-specific blend weights (top author ≈ 45% of rows).** f418 behaves differently within the top author (AUC 0.762 vs 0.658), but segment-weighting adds estimation error, the same trap as Caruana. Treat it as low priority.
5. **Label-free neighbour aggregates, KMeans content clusters, creator "debut rate".** Your KMeans TE and ID encodings were neutral. With item overlap ~74% but user overlap 6–7%, item-side aggregates are the only plausible ones, and author/item TE never helped. Expect ≤0.0001.
6. **DAE/SCARF/VIME pretraining, TabICLv2, PEPNet gating.** Your own SSL result was negative, and TabReD reports that sophisticated DL rarely beats MLP/GBDT under time shift.\[28\] Skip.\[30\]\[49\]

### Section 5 — Explicitly do NOT do

- **Compliance risks:**
  - Anything derived from request_id: size, position, within-request ranks, OOF proxies of these, or distilled teachers. These are the source of the top-45 cluster's +0.05.
  - Pseudo-labelling test.
  - Test-fitted normalisation, including hour-normalisation computed on test hours.
  - Rank or percentile averaging.
- **Already disproven locally:**
  - ID encodings of any kind;
  - contrastive SSL in the transformer (−0.00044) and input corruption;
  - pairwise/hinge losses;
  - level-2 stackers;
  - k=64 TabM;
  - WSD schedule for seed ensembles;
  - kNN correction;
  - single-fold HPO;
  - adding weak legs (<0.8395 V2) at equal weight.
- **Process traps:**
  - Spending the last slot on a tiny reweighting of the same 19 legs. Its public delta will be noise (≤0.0001).
  - Selecting both finals from near-identical blends.
  - Re-tuning on V2 half2 after you have used it to pick weights. Use the paired bootstrap once, then stop.

## Recommendations (timeline)

| Time (IST) | Action | Compute | Go/no-go |
|---|---|---|---|
| 12:00–12:15 | Verify UTC slot count; read public % on leaderboard | — | — |
| 12:15–14:15 | Action 1 drift ablation + time-consistency screen | GPU ~$2 | Keep (b)/(c) if within −0.0002 V2 |
| 12:15–14:45 (parallel) | Action 2 transformer 6-seed LR 6e-4 on V2, then full refit | H100 ~$8 | Include if bag ≥ 0.8402 V2 |
| 14:45–16:45 | Actions 3–4 XGB bags + top-k TabM, full refits | GPU ~$6 | Include if ≥ 0.8398 V2 |
| 16:45–17:15 | Action 5 rounds check; Action 6 blend + paired bootstrap | CPU | Submit if P(better) > 0.7 |
| ~18:00 | Submit new broad blend (slot 1) | — | — |
| ~20:00 | If slots remain: submit drift-hedge blend to see public | — | Informational only |
| by 23:00 | Select Pick A (broad strong) + Pick B (drift hedge) | — | Leave 1 h margin |

## Caveats
- All expected-gain ranges are judgement-based extrapolations from your local effect sizes and published results. Most of them are at or near your seed-noise floor (~0.0001 for XGB/TabM, ~0.0005 for a single transformer), so several will be indistinguishable from zero on public.
- The popularity-block hypothesis is the one idea aimed at the unexplained CV-to-public gap. It is still unproven: V2 cannot contain the first-test-night regime, so you are deciding partly on priors.
- I could not access the competition's Rules, Leaderboard, Discussion or Code pages, or the named public notebooks. Rules details (public %, split method, slot reset) come from your brief and Kaggle convention, not from verified competition text.
- The ShareChat FIRE'23 numbers (0.79–0.81) come from a different, much larger production dataset with ID embeddings, so they are not a ceiling or a target for this competition.\[16\]
- Kaggle practitioner guides (mlwave, Medium write-ups, Playground solutions) are secondary sources. They are used here as corroboration of practice, not as controlled evidence.

## Sources

1. [TabArena: A Living Benchmark for Machine Learning on Tabular Data](https://alphaxiv.org/overview/2506.16791v1)
2. [TabArena: A Living Benchmark for Machine Learning on Tabular Data](https://www.alphaxiv.org/abs/2506.16791)
3. [On the Forecast Combination Puzzle](https://arxiv.org/pdf/1505.00475)
4. [Feature-based intermittent demand forecast combinations: bias, accuracy and inventory implications](https://arxiv.org/pdf/2204.08283)
5. [The forecast combination puzzle: A simple theoretical explanation](https://lirias.kuleuven.be/server/api/core/bitstreams/9b3a6fad-89a2-4e68-8cc5-bad8316e305b/content)
6. [Full article: Combining Forecasts](https://www.tandfonline.com/doi/full/10.1080/07350015.2026.2661980)
7. [(PDF) The forecast combination puzzle: A simple theoretical explanation](https://www.researchgate.net/publication/265186991_The_forecast_combination_puzzle_A_simple_theoretical_explanation)
8. [(PDF) Ensemble Selection from Libraries of Models](https://www.researchgate.net/publication/221345642_Ensemble_Selection_from_Libraries_of_Models)
9. [Getting the Most Out of Ensemble Selection](http://www.niculescu-mizil.org/papers/enssel_most_long.pdf)
10. [Ensemble selection from libraries of models — Lacuna](https://lacuna.tiptreesystems.com/work/ensemble-selection-from-libraries-of-models/wrk_d613535af06ad08d03aeba43ab414adc)
11. [Ensemble Selection from Libraries of Models Rich Caruana caruana@cs.cornell.edu](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf)
12. [(PDF) Getting the Most Out of Ensemble Selection](https://www.researchgate.net/publication/220766367_Getting_the_Most_Out_of_Ensemble_Selection)
13. [Preprint TABRED: ANALYZING PITFALLS AND FILLING THE GAPS IN TABULAR DEEP](https://arxiv.org/pdf/2406.19380)
14. [Practical Lessons from Predicting Clicks on Ads at Facebook · Papers I Read](https://shagunsodhani.com/papers-I-read/Practical-Lessons-from-Predicting-Clicks-on-Ads-at-Facebook)
15. [Practical Lessons from Predicting Clicks on Ads at Facebook (2014)](https://gnodgnaf.github.io/GBDT-LR-facebook.html)
16. <https://arxiv.org/pdf/2312.01760v1>
17. [Layer 6 AI on LinkedIn: RecSys 2023 - Challenge - RecSys](https://www.linkedin.com/posts/layer-6-ai_recsys-2023-challenge-activity-7110284308199739393-hkdE?trk=public_profile_like_view)
18. [Publications](https://layer6.ai/publications/)
19. [Tomi Poutanen on LinkedIn: RecSys 2023 - Challenge - RecSys](https://www.linkedin.com/posts/tomipoutanen_recsys-2023-challenge-recsys-activity-7110470528729051136-FFIH?trk=public_profile)
20. [Robust User Engagement Modeling With Transformers and Self Supervision](https://www.cs.toronto.edu/~mvolkovs/Recsys_2023.pdf)
21. [Sandip Mohanty - ShareChat](https://www.linkedin.com/in/sandip-mohanty-84241412b/)
22. [Anil Kumar (AK) - ShareChat](https://www.linkedin.com/in/anilsharechat/)
23. [Ankush Sachdeva - ShareChat](https://www.linkedin.com/in/ankush-sachdeva/)
24. [GitHub - avikds/Kaggle-Notebooks-Avik: A collection of my Kaggle notebooks, featuring end-to-end dataset analyses, competition solutions, hackathons, and research projects across AI, Machine Learning, and Deep Learning. · GitHub](https://github.com/avikds/Kaggle-Notebooks-Avik)
25. [HSE RecSys Challenge 2022](https://www.kaggle.com/competitions/hse-recsys-2022/leaderboard)
26. [Leaderboard - ITI5212 Rec Sys 2025](https://www.kaggle.com/competitions/iti-5212-rec-sys-2025/leaderboard)
27. [1st Place Solution - Part 2](https://www.kaggle.com/competitions/ieee-fraud-detection/writeups/fraudsquad-1st-place-solution-part-2)
28. <https://arxiv.org/html/2406.19380v3>
29. [Leveraging Machine Learning to Detect Fraud: Tips to Developing a Winning Kaggle Solution](https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution/)
30. [Paper page - TabReD: A Benchmark of Tabular Machine Learning in-the-Wild](https://huggingface.co/papers/2406.19380)
31. [\[2406.19380\] TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks](https://arxiv.org/abs/2406.19380)
32. [Wait, so loans need to be repaid? The home credit risk prediction competition on Kaggle - deepsense.ai](https://deepsense.ai/blog/wait-so-loans-need-to-be-repaid-the-home-credit-risk-prediction-competition-on-kaggle/)
33. [GitHub - KevinLiao159/TalkingData: TalkingData AdTracking Fraud Detection Challenge on Kaggle Competition · GitHub](https://github.com/KevinLiao159/TalkingData)
34. [GitHub - davidthaler/shakeup: Scrapes Kaggle leaderboards and computes measures of the difference between the final results and the last public leaderboard standings. · GitHub](https://github.com/davidthaler/shakeup)
35. [How I Got Started With Kaggle Competitions (It’s Not That Hard)](https://medium.com/data-science/how-i-got-started-with-kaggle-competitions-its-not-that-hard-7666f25e9f93)
36. [Winning the KDD Cup Orange Challenge with Ensemble ...](http://proceedings.mlr.press/v7/niculescu09/niculescu09.pdf)
37. [Forecast combinations: an over 50-year review](https://arxiv.org/pdf/2205.04216)
38. [Ensembling a classification: the obvious average is right and the other obvious one is worse than one model · Issue #304 · maju116/pyplatypus · GitHub](https://github.com/maju116/pyplatypus/issues/304)
39. [Kaggle Ensembling Guide](https://mlwave.com/kaggle-ensembling-guide/)
40. [KAGGLE ENSEMBLING GUIDE](https://evah.github.io/2017-02-05/ensemble/)
41. [8th Place - L5 Ensemble](https://www.kaggle.com/competitions/playground-series-s6e5/writeups/l5-ensemble)
42. [Getting Started on Kaggle](https://www.kaggle.com/docs/competitions)
43. [Kaggle competitions to kickstart data science learning](https://datasciencedojo.com/blog/upcoming-kaggle-competitions/)
44. [Kaggle Journey to Competitions Master](https://amontgomerie.github.io/2022/02/10/kaggle-journey.html)
45. [Kaggle-American-Express-Default-Prediction-1st-solution/S5\_LGB\_main.py at master · jxzly/Kaggle-American-Express-Default-Prediction-1st-solution · GitHub](https://github.com/jxzly/Kaggle-American-Express-Default-Prediction-1st-solution/blob/master/S5_LGB_main.py)
46. [On Embeddings for Numerical Featuresin Tabular Deep Learning](https://arxiv.org/html/2203.05556v4)
47. [TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks \[Quick Review\]](https://liner.com/review/tabred-analyzing-pitfalls-and-filling-the-gaps-in-tabular-deep)
48. [Practical Lessons from Predicting Clicks on Ads at Facebook - Programmer Sought](https://programmersought.com/article/44374150710/)
49. [TabReD: Analyzing Pitfalls and Filling the Gaps in Tabular Deep Learning Benchmarks - Paper Detail](https://deeplearn.org/arxiv/540909/tabred:-analyzing-pitfalls-and-filling-the-gaps-in-tabular-deep-learning-benchmarks)
