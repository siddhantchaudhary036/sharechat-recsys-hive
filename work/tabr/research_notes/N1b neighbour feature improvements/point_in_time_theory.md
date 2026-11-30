# Point-in-time-correct (past-only) neighbour features and train/serve skew, applied to N1b

_Researcher notes, Claude Code, 2026-11-25. Scope: theory and evidence for computing cross-row features the same way at training and serving time, ways to simulate serving staleness during training, and how to validate a fix whose value lies mostly beyond V2's 0-13 h horizon. Local copies of papers are under `research/sources/` (see `research/sources/INDEX.md`). In-house numbers come from `LOG.md` and are marked [LOG]. Anything I could not verify from a primary source is flagged._

## Q1. Prediction-shift theory (CatBoost ordered TS and ordered boosting): does it carry over to label-free cross-row aggregates?

### Takeaway
The CatBoost argument is about target leakage. A statistic built using a row's own label (or, under leave-one-out, using the label in a way that still encodes y) has a different conditional distribution on training rows than on test rows. The fix is the ordering principle: each training row's statistic uses only rows that come before it. The formal theorem (residual bias from reusing the row's own label) does not apply to label-free aggregates. The general requirement does carry over, though: a feature must be the same function of the same available information at training and at serving time. With a real time order (CatBoost's `has_time`), the ordering principle is exactly "past-only". N1 breaks this in a different way, through staleness and information-set mismatch rather than label leakage. A label path also exists, via counters that accumulate later outcomes, but our probes suggest it is not dominant.

### Cited Findings
- **Greedy TS causes target leakage and conditional shift.** CatBoost defines greedy target statistics (TS) as computed with the row's own target y_k. It calls this target leakage, which "leads to a conditional shift: the distribution of x̂ᶦ|y differs for training and test examples". — [Prokhorenkova et al., CatBoost, NeurIPS 2018](https://arxiv.org/abs/1706.09516) (local copy `research/sources/06-nn-methods/tabular-dl/papers/catboost-1706.09516.pdf`)
- **Extreme example.** Take unique categories with P(y=1|category)=0.5. One split on the greedy TS classifies training perfectly, but every test example gets the prior p, so test accuracy is 0.5. — [CatBoost paper](https://arxiv.org/abs/1706.09516)
- **Property P1, the requirement to generalise.** P1 is E(x̂ᶦ | y = v) = E(x̂ᶦ_k | y_k = v), i.e. the statistic's class-conditional distribution must match between training and test examples. Property P2 is efficient use of all training data. — [CatBoost paper](https://arxiv.org/abs/1706.09516)
- **Holdout TS satisfies P1 but wastes data.** Leave-one-out TS does not prevent leakage. With a constant category, x̂_k = (n⁺ − y_k + a·p)/(n − 1 + a), so one threshold separates the classes perfectly. — [CatBoost paper](https://arxiv.org/abs/1706.09516)
- **Ordered TS.** CatBoost uses "artificial time", a random permutation σ, and takes D_k = {x_j : σ(j) < σ(k)} for a training row and D_k = D (all training data) for a test row. It is "inspired by online learning algorithms which get training examples sequentially in time", so "the values of TS for each example rely only on the observed history". — [CatBoost paper](https://arxiv.org/abs/1706.09516)
- **Variance trade-off.** With one permutation, "preceding examples have TS with much higher variance than subsequent ones". CatBoost therefore uses several permutations. More permutations lower logloss by 0.19% (s=3) and 0.38% (s=9) relative to s=1. — [CatBoost paper](https://arxiv.org/abs/1706.09516)
- **Magnitudes for TS choice** (Table 4, relative logloss increase vs ordered TS, all in Ordered boosting mode):
  - Greedy: +1.1% (Adult) to +57% (Upselling); +13% on Click, the KDD Cup 2012 click data.
  - Holdout: +0.9% to +8.3%; +1.5% on Click.
  - Leave-one-out: +1.6% to +27%; +2.7% on Click.
  - The authors say the conclusions were "very similar" when the same TS were combined with Plain boosting.
  - — [CatBoost paper](https://arxiv.org/abs/1706.09516)
- **Magnitudes for prediction shift of boosting itself** (Plain vs Ordered boosting, Table 3, logloss change of Plain):
  - Adult +1.1%, Internet +3.9%, Epsilon +0.6%, Appetency +0.5%, Upselling +0.1%.
  - Click −0.05%, Churn −0.06%, Amazon −0.6%, Kick −0.2%.
  - "Ordered mode is particularly useful on small datasets", with the largest gains on sets under 40K rows, because the bias shrinks as data grows.
  - — [CatBoost paper](https://arxiv.org/abs/1706.09516)
- **Real time order is available in CatBoost.** The parameter `has_time` means "Use the order of objects in the input data (do not perform random permutations…)". A Timestamp column sets the order. The default is False (random permutations). — [CatBoost training parameters docs](https://catboost.ai/docs/en/references/training-parameters/common)
- **General leakage definition.** Kaufman, Rosset & Perlich (KDD 2011) define leakage as introducing information about the target that "should not be legitimately available to mine from". They propose avoiding it with a data-management discipline they call "learn-predict separation". (Seen via abstract and search snippets only, full text not read.) — [dblp record, KDD 2011](https://dblp.uni-trier.de/rec/conf/kdd/KaufmanRP11.html); [Wikipedia: Leakage (machine learning)](https://wikipedia.com/wiki/Data_leakage)
- **Feature-store practice encodes the same rule.** Feast point-in-time joins "scan backward in time from the entity dataframe timestamp". The TTL "is relative to each timestamp within the entity dataframe". Rows outside the TTL are not joined. A `created_timestamp <= entity_timestamp` filter keeps "backfilled values from leaking into training data, and … reproduce[s] what the online store would have served at each event time". — [Feast docs: point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins)
- **In-house: the N1 information sets differ.** Fit rows' neighbours were 54% future, median |dt| 7.3 h. Valid rows' neighbours were 0% future, median 15.2 h. — [LOG] `LOG.md` 2026-11-25 13:15 (`work/tabr/n1_analysis.py` → `results/n1_analysis.json`)
- **In-house: the shift points to staleness, not leakage.**
  - (nbr k10 mean − own) is MORE predictive on valid rows (|AUC−.5| .03-.06) than on fit rows (.01-.02).
  - Its mean shifts by −0.02..−0.04 SD on valid vs fit, growing to 5-9 h.
  - feature418/53/430/515 vary within items (within-item SD 12-26% of total; feature53 corr with time +0.14). feature54 is constant within items.
  - — [LOG] `LOG.md` 2026-11-25 16:20

### Inferences
- **Two mechanisms, only one of them CatBoost's.**
  - (a) Label leakage through label-free features. If a time-varying neighbour column is a cumulative engagement counter, a future neighbour of the same video has a counter that already includes the query row's own outcome. That is a genuine P1 violation of the greedy-TS kind, and it would make the feature look more informative on fit rows than on valid rows.
  - (b) Information-set mismatch (staleness). On fit rows the aggregate means "items like me, around now, on both sides". On serving rows it means "items like me, h+ hours ago". Both P(f|x) and P(y|f,x) differ, which is covariate shift plus a change in what the feature means.
  - The in-house probe shows the opposite of (a): the feature is more informative on valid rows. So (b) dominates. The past and future deltas cancel on fit rows, which teaches XGB a weaker or differently shaped relation than the one that holds at serving.
- **P1 generalises to a testable diagnostic for N1b.** For each N1b column f and for y ∈ {0,1}, compare E[f | y] (or the standardised mean difference between classes) on fit rows against V2 rows.
  - Ordering principle satisfied: the fit-vs-valid gap should be about the size seen for plain row-level features.
  - Currently violated: N1's (nbr − own) shows a −0.02..−0.04 SD shift and a 2-3x informativeness ratio.
- **CatBoost accepts one mismatch.** Test rows use D_k = all training data, more history than any training row had. Our analogue is bank size: early fit rows have small past-only banks.
  - Bank size can be left mismatched, as CatBoost does, as long as early-row noise is controlled. N1b already sets NaN below 200 past rows.
  - Age/horizon is the mismatch that matters for us: the CatBoost paper never faced a serving gap, because its test rows were not "h hours later". Its theory therefore gives no guidance on horizon-matched gaps. That comes from forecasting practice (Q2/Q3).
- **Expected size of the effect.** The large CatBoost percentages (holdout +1.5%, greedy +13% logloss on Click) apply to target statistics. A label-free staleness mismatch should be much smaller.
  - This matches N1's measured solo deficit of −0.00027 vs plain XGB on V2 [LOG].
  - It also matches the N1b estimate of −0.00001..+0.00008 on V2 [LOG].
  - For the scale of the Plain-vs-Ordered boosting term: Click, a large click-prediction set, shows −0.05%, i.e. negligible at our 1.5M rows.

### Gaps
- I found no paper that formally extends the CatBoost prediction-shift theorem to label-free cross-row aggregates or kNN-derived features. The extension above is my own reasoning.
- I did not read the full Kaufman et al. text. The "no time machine" or legitimacy wording could not be confirmed from the search.
- Whether feature418/53/430/515 are cumulative outcome counters (mechanism a) or exposure counters is not established in-house. It decides how much of N1's fit-row signal is label-derived.

## Q2. Time-aware feature engineering in practice: horizon-gap lags, simulated forecast horizons, time-aware encodings, point-in-time joins. Magnitudes of gains from fixing skew

### Takeaway
Practice converges on one rule: compute each training row's cross-row features only from data that would exist at its prediction time, with the same lag or gap the deployed model will face. Forecasting winners do this with horizon-specific "direct" models: features for an n-step-ahead model are lagged by n. Feature stores do it with point-in-time joins and, at Chronon, deliberately serving-matched staleness (midnight snapshots). Published magnitudes of the gain from fixing skew are sparse and mostly anecdotal:
- +2% install rate from refreshing a 6-month-stale table (Google Play);
- about 1% normalised entropy from weekly to daily retraining (Facebook);
- −2.4% leaderboard loss for a step that bundled time-aware encodings with other FE (Upstage, RecSys 2023 ShareChat), while local validation barely moved.

### Cited Findings
- **Upstage (9th place, RecSys Challenge 2023 on ShareChat data).**
  - Frequency encoding: they compared counts over "the previous day", "the previous week" and "up to one day ago", and kept the previous week as best.
  - Target encoding: they used "CatBoost encoding, a target encoding variation that supports time-aware encoding", where "the category of the target day was transformed after fitting the encoder based on the data up to the previous day".
  - — [Kim & Lee, arXiv 2310.03778](https://arxiv.org/abs/2310.03778) (local copy `research/sources/01-recsys2023-sharechat/recsys2023/papers/09-upstage-lightweight-boosting-adversarial-validation-2310.03778.pdf`)
- **Upstage Table 1, with local validation logloss and leaderboard score** (both lower is better):

  | step | local logloss | leaderboard |
  |---|---|---|
  | (1) vanilla LightGBM | 0.375506 | 6.466970 |
  | (2) + frequency encoding | 0.368485 | 6.264767 |
  | (3) + denoising | 0.361400 | 6.218796 |
  | (4) + CatBoost encoding + additional FE | 0.361309 | 6.071975 |

  - Step (4) moved local validation by −0.025% but the leaderboard by −2.4%. It bundles CatBoost encoding with "additional feature engineering", so the time-aware encoding gain cannot be isolated.
  - A CatBoost model "reported a good performance on local validation but poor performance on the leaderboard" (0.359850 local, 6.106765 LB).
  - — [arXiv 2310.03778](https://arxiv.org/abs/2310.03778)
- **Google, Rules of ML.**
  - Training-serving skew is caused by "a discrepancy between how you handle data in the training and serving pipelines", "a change in the data between when you train and when you serve", and feedback loops.
  - Rule #10: "Play once had a table that was stale for 6 months, and refreshing the table alone gave a boost of 2% in install rate."
  - Rule #29: "YouTube home page switched to logging features at serving time with significant quality improvements" (no number).
  - Rule #31: if a joined table changes slowly, snapshot it hourly or daily "to get reasonably close data".
  - Rule #32: reuse code between training and serving.
  - — [Google, Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml)
- **Facebook, "Practical lessons from predicting clicks on ads" (ADKDD 2014).**
  - Setup: train on one day, test on each of the 6 following days.
  - "Prediction accuracy clearly degrades for both models as the delay between training and test set increases … NE can be reduced by approximately 1% by going from training weekly to training daily."
  - For context, "the majority of feature engineering experiments only manage to decrease Normalized Entropy by a fraction of a percentage."
  - — He et al. 2014, local copy `research/sources/04-kaggle-ctr/_background/papers/he2014-facebook-gbdt-lr-practical-lessons.pdf`
- **Airbnb Zipline / Chronon.**
  - The `accuracy` toggle is `SNAPSHOT` (values refreshed once a day, reflecting midnight) or `TEMPORAL` (real time when serving, "point-in-time-correct fashion while backfilling").
  - "Backfills will be midnight accurate rather than intra day accurate" for batch GroupBys, done "for the purpose of online/offline consistency". In other words, training data is made deliberately stale to match what serving sees.
  - — [Chronon docs, GroupBy](https://chronon.ai/authoring_features/GroupBy.html)
  - Zipline material (seen only through search summaries) calls online-offline consistency, i.e. training-serving skew, the most critical problem. It lists time skew (event time vs ingestion time) as a core backfill nuance. — [Strata NY 2018 Zipline talk page](https://conferences.oreilly.com/strata/strata-ny-2018/public/schedule/detail/68114.html); [Chronon announcement, Airbnb Engineering](https://medium.com/airbnb-engineering/chronon-a-declarative-feature-engineering-framework-b7b8ce796e04) (secondary or unfetched; treat as unverified detail)
- **M5 Accuracy, direct per-horizon models.**
  - A top-3-4% solution trained "a separate model for each day of the forecasting horizon, and for each n I recalculated the features so that the n-day-ahead model is trained on data that has been lagged by n days".
  - The author rejected recursion because "the recursive approach was only performing well on the training period by coincidence".
  - No scores are reported.
  - — [btrotta/kaggle-m5](https://github.com/btrotta/kaggle-m5)
- **M5 Accuracy winner (In & Jung, IJF 2022).** Averaged direct and recursive LightGBM models, called DRFAM. (Seen only via search abstract; no per-horizon numbers.) — [RePEc record](https://econpapers.repec.org/RePEc:eee:intfor:v:38:y:2022:i:4:p:1386-1399)
- **Favorita, 5th place.** Sliding time windows of several lengths, with features extracted per window, feeding 16 LightGBM models, one per future day. They share features but not parameters. (Search snippet of forum post; first-place details not confirmed.) — [fast.ai forum: 5th place Favorita](https://forums.fast.ai/t/5th-place-solution-of-favorita-grocery-sales-forecasting/10009)
- **Ben Taieb et al. 2012 (NN5, 111 series).** Multiple-output strategies performed best among the recursive, direct, DirRec, MIMO and DIRMO strategies. (Abstract via search; numeric tables not retrieved.) — [arXiv 1108.3259](https://arxiv.org/abs/1108.3259)
- **Purging and embargo (López de Prado).**
  - Purging drops training rows whose label window overlaps the test fold.
  - An embargo adds a buffer after the test fold against serial-correlation leakage.
  - One secondary source estimates purging removes about 10% of training rows at horizon 5 with fold size 50, and close to 50% at horizon 50 with fold size 100.
  - (Secondary sources only.)
  - — [Wikipedia: Purged cross-validation](https://en.wikipedia.org/wiki/Purged_cross-validation); [quant-lessons: purging and embargo](https://5x5x5x5.github.io/quant-lessons/backtest/purging-embargo/)
- **TabReD (Rubachev et al.).**
  - Random splits vs time splits change model rankings. "XGBoost decreas[es] its performance margin to MLPs when evaluated on temporally shifted test sets … This might indicate that GBDTs are less robust to shifts, conversely performing better on random splits, by possibly exploiting time-based leakage."
  - 11 of 100 datasets in prior benchmarks contained leaks.
  - — [TabReD, arXiv 2406.19380](https://arxiv.org/abs/2406.19380) (local copy `research/sources/06-nn-methods/tabular-dl/papers/tabred-2406.19380.pdf`)

### Inferences
- **The ±4 h exclusion is an embargo, not point-in-time correctness.** N1's symmetric window is a López-de-Prado-style embargo: it stops near-duplicate leakage but still lets fit rows read the future. Feast and Chronon would call N1's fit-row features non-point-in-time-correct. N1b's "bank rows older than t − 4 h" is the point-in-time-correct version.
- **Upstage is the closest precedent** (same data family, GBDT). They matched the encoder gap to their serving gap ("data up to the previous day") and chose a windowed count. Their large LB gain with flat local validation is consistent with our situation: the value of the fix shows up beyond the validation horizon. The bundled step makes this suggestive, not proof.
- **Chronon SNAPSHOT is the industrial version of "horizon-matched staleness".** It accepts less fresh features in training so that training and serving staleness match exactly. That argues for matching N1b's fit-row gap to the serving gap, not merely making it past-only.
- **Expect a small V2 effect.** Every quantified fix in this section is either anecdotal (Play +2%) or about model or data freshness (Facebook NE ~1%), not about a single feature group. N1's columns carry 14.5% of gain [LOG], but the V2 effect of fixing their skew should be small. N1b's estimate is around +0.00004 [LOG]. Most of the value should appear at 24-78 h horizons.

### Gaps
- I found no first-hand write-ups with numbers for Rob Mulla's "simulate the horizon" advice, Rossmann, Web Traffic, Ubiquant or Optiver. They were not retrieved within the call budget.
- I found no public numbers for Uber Michelangelo's skew fixes.
- No source quantifies per-horizon error of direct vs recursive models on M5 (the IJF paper may; not read).
- The Upstage step (4) gain cannot be attributed to time-aware encoding alone.

## Q3. Staleness and horizon mismatch: horizon-matched lag augmentation, "training lag", and feeding feature age as input

### Takeaway
There is solid evidence that a temporal lag between training data and test hurts:
- Cai & Ye: reducing the lag gives +1.62% average, +2.19% for the retrieval model ModernNCA.
- Facebook: NE degrades with each day of delay.
- In-house: the proxy AUC is flat to 36 h, then −0.00065 at 36-48 h and −0.00222 at 48-60 h.

There is also strong practitioner precedent for matching training-feature lag to the serving horizon (M5 and Favorita direct models, Chronon snapshots). I found no peer-reviewed study that directly evaluates randomly sampling a per-row lag L from the serving-horizon distribution. The closest controlled number is in-house B2_past: gap ~U(0,24 h) plus a gap embedding gave +0.00009 solo on V2 in TabR.

Feeding age or time as an input has modest published support: Cai & Ye's Fourier time embedding gave +0.54% average. That support is only valid if the training ages cover the test ages.

### Cited Findings
- **Cai & Ye (ICML 2025) on the original TabReD protocol.** Training covers t ≤ T_val, validation T_val < t ≤ T_train, test t > T_train. This "introduces a temporal lag between training and test set". Their protocol "minimize[s]" the training lag "to zero" and aligns validation with the test interval. — [Cai & Ye, arXiv 2502.20260](https://arxiv.org/abs/2502.20260) ([HTML v2](https://arxiv.org/html/2502.20260v2))
- **Cai & Ye results.**
  - Reducing lag: "a total average improvement of 1.62%", ModernNCA +2.19%.
  - Lower validation bias: average +0.59%, TabM +0.83%.
  - Proposed split vs original (Table 1, 8 datasets): mean +2.18%. Per method: MLP +3.50%, FT-T +2.78%, TabR +2.20%, ModernNCA +2.49%.
  - A random split scores similarly on the mean (+2.17%), but its std changes by +154% vs +16.7%.
  - Table 6, vs split (c): ModernNCA +2.63% with split (b).
  - Validation in the opposite time direction, split (d): −0.91% vs split (b).
  - — [arXiv 2502.20260v2 HTML](https://arxiv.org/html/2502.20260v2)
- **Cai & Ye on temporal embedding.** A Fourier-series temporal embedding gives average +0.54% (MLP +1.31%, MLP-PLR +0.01%, ModernNCA +0.30%). Plain time as a numeric feature averaged −0.05% (Num) / −0.39% (Time); PLR gave +0.25%. No quantitative degradation-vs-lag curve is given. — [arXiv 2502.20260v2 HTML](https://arxiv.org/html/2502.20260v2)
- **TabR candidate freshness.** Training TabR on a fraction of Weather data and then "adding the remaining unseen training data to the set of candidates without retraining" improves RMSE (Figure 6). The authors call this "a preliminary exploration". — Gorishniy et al., TabR, local copy `research/sources/06-nn-methods/tabular-dl/papers/gorishniy2023-tabr-retrieval.pdf`
- **Facebook NE vs delay.** Normalised entropy degrades monotonically from 1 to 6 days of delay between training and test day. Weekly → daily retraining is worth ~1% NE. — He et al. 2014, local copy `research/sources/04-kaggle-ctr/_background/papers/he2014-facebook-gbdt-lr-practical-lessons.pdf`
- **Staleness augmentation (secondary only).** One practitioner page describes drawing training-time feature values from an earlier timestamp, with the lag "sampled from the production freshness distribution", so the model tolerates stale inputs. A peer-reviewed source for this exact recipe was not found. — [systemoverflow: silent staleness and training-serving skew](https://www.systemoverflow.com/learn/ml-feature-stores/feature-freshness/failure-modes-silent-staleness-and-training-serving-skew) (seen only via search summary; unverified)
- **Freshness budgets.** A 2026 paper formalises per-feature freshness budgets and staleness bounds for online feature stores. Its abstract reports no model-accuracy-vs-lag numbers and no training-with-stale-features method. — [Rajula, arXiv 2610.02259](https://arxiv.org/abs/2610.02259)
- **Monolith (ByteDance).** Argues batch-trained models cannot interact with feedback in real time. The abstract gives no staleness numbers. — [arXiv 2209.07663](https://arxiv.org/abs/2209.07663)
- **In-house horizon decay** (CPU proxy XGB, same target rows [60,72 h), fit on 12 h windows at growing distance):

  | horizon | AUC | vs 0-12 h |
  |---|---|---|
  | 0-12 h | 0.81914 | n/a |
  | 12-24 h | n/a | −0.00003 |
  | 24-36 h | n/a | −0.00037 |
  | 36-48 h | n/a | −0.00065 |
  | 48-60 h | n/a | −0.00222 |

  "A quarter of test is beyond 60h." — [LOG] `LOG.md` 2026-11-24 23:30 (`work/drift/decay.py`)
- **In-house N1 deficit vs plain XGB by hours after fit end.** −0.00004 at 0-2 h, growing to −0.00042 at 9-14 h. — [LOG] `LOG.md` 2026-11-25 13:15
- **In-house B2_past** (TabR, training context past-only, gap ~U(0,24 h) + gap embedding). V2 0.83941 vs control 0.83932 (+0.00009, inside seed noise ~0.0008). Combined with CF contexts as C23: +0.00027, with both seeds up. — [LOG] `LOG.md` 2026-11-25 10:15
- **Recency sample weights, in-house proxy.** Inconclusive: hl24 gained +0.00160 on V2 but −0.00014 on the test-like FAR fold (24-42 h horizon). The gain concentrates where the horizon is shortest. — [LOG] `LOG.md` 2026-11-24 23:30

### Inferences
- **N1b's age support will not cover test.** With a fixed 4 h gap, fit-row neighbours will mostly be 4 h to roughly 20 h old. This is about V2-like: V2 rows sit 0-13 h after the bank end and showed a 15.2 h median. Test rows at horizon h see neighbours at least h hours old, with h up to 78 h and median about 40 h.
  - The neighbour-age column N1b adds will therefore be out of training support for most test rows.
  - Trees extrapolate the last bin as a constant, so the model will apply its "oldest-age" trust level to 40-80 h-old neighbours.
  - Being past-only fixes the direction mismatch (future vs past) but not the horizon mismatch.
- **Rough size of the risk** (linear extrapolation, speculative). N1's deficit grows about −0.000036 per hour (−0.00004 → −0.00042 over ~10.5 h). Extended to a 40 h median, that is roughly −0.0014 solo at test, far larger than N1's V2 blend gain (+0.0001). The base-model decay is flat to 36 h and then accelerates [LOG], so the true curve is likely non-linear. This is a reason to verify before any N1-family test submission, not a number to rely on.
- **Horizon-matched lag augmentation is the principled fix.** Per fit row, draw L from the serving-gap distribution and use bank = rows older than t − max(4 h, L). It mirrors M5/Favorita direct models and Chronon snapshots. It is feasibility-limited because train spans only 72 h:
  - A row at time t can only take L ≤ t − (time needed for ≥ 200 past rows).
  - If rows are roughly uniform in time (an assumption), only about 36% of train rows (t > 46 h) can take the test median L = 40 h.
  - So L must be drawn from the test-horizon distribution truncated at t − t_min. The longest-horizon examples will come only from the last third of train.
- **Cheaper equivalent: frozen-cut snapshots.** Pick cut times every 6 h (C ∈ {12, 18, …, 66 h}). For each fit row, take cut c = the largest cut ≤ t − L, with L sampled as above, and use bank = rows < c.
  - This reproduces serving exactly: a frozen bank queried h hours later.
  - It needs at most ~11 kNN indexes instead of per-row time-filtered search.
  - It also gives a natural "horizon" feature t − c, identical in meaning at test, where it is t − train_end.
- **Feed the age, but cover its support.** Keep the neighbour-age column and add the query horizon (t − bank_end). The model can then learn trust as a function of staleness, the "age-of-information" idea. This works only if training horizons span the test range. Otherwise drop age features from the test-time model or cap them.
  - Evidence for the cap rule is indirect: Cai & Ye found plain time as a number hurt (−0.05% / −0.39%) while a structured embedding helped (+0.54%).
- **Growth columns should be stationary in staleness.** (own − nbr) for a within-item counter grows with age, so at test it will sit far outside its fit-row range. Use a rate, (own − nbr)/age_hours, or a log-ratio per hour alongside the raw difference. Its distribution then depends less on h. This is untested and my own suggestion.

### Gaps
- No peer-reviewed study of random per-row lag augmentation for cross-row features, with numbers, was found.
- No published quantitative "feature age as input" result for tabular CTR was found beyond Cai & Ye's time embedding. Their embedding is calendar time, not feature age.
- Cai & Ye report average percentage improvements across TabReD datasets. Their metric mix (AUC and RMSE) makes the percentages not directly comparable to our AUC deltas.
- Whether XGB benefits from an age column at all, versus horizon-matched features without age, is unknown and needs an arm.

## Q4. Validating a fix whose value lies mostly beyond the validation horizon (V2 covers 0-13 h; test 0-78 h)

### Takeaway
The literature offers process advice, not a validated estimator for performance beyond the validation horizon:
- Compare holdout vs next-day vs live (Rules of ML #37).
- Align validation with the test interval and keep the lag small (Cai & Ye).
- Use sliding-window time splits (TabReD).
- Evaluate at several delays (Facebook).

The practical tool is a pseudo-horizon fold inside train. Keep V2's labels, but compute valid-row neighbour features from a bank that ends L hours before the fit end, for L ∈ {0, 12, 24, 36} h, and score the fixed booster. This simulates test-like staleness without touching test data. Our decay.py proxy already uses this pattern.

### Cited Findings
- **Rules of ML #37.** "Large drops in performance between holdout and next-day data may indicate that some features are time-sensitive". A next-day vs live discrepancy "probably indicates an engineering error". Rule #33: train through Jan 5, test from Jan 6. — [Google, Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml)
- **Cai & Ye on validation.** Aligning validation with the test interval and reducing validation bias gives +0.59% average. Validating in the opposite direction loses 0.91%. The insight "relies on a constant time span" and is weaker on non-uniformly sampled datasets. — [arXiv 2502.20260v2 HTML](https://arxiv.org/html/2502.20260v2)
- **TabReD.** Uses three sliding-window time splits vs three random splits of equal size. Random splits "could present overly optimistic performance estimates" and change rankings and spreads. Seed spread is larger on time splits. — [TabReD, arXiv 2406.19380](https://arxiv.org/abs/2406.19380)
- **Facebook.** Evaluates one trained model on each of 6 consecutive days to trace degradation vs delay. — He et al. 2014, local copy `research/sources/04-kaggle-ctr/_background/papers/he2014-facebook-gbdt-lr-practical-lessons.pdf`
- **Purged CV.** Best treated as a model-selection tool that "does not replace walk-forward validation". (Secondary.) — [quant-lessons: purging and embargo](https://5x5x5x5.github.io/the-way-of-grace/backtest/purging-embargo/)
- **In-house precedent.**
  - decay.py scores the same target rows with proxies fit at growing distance.
  - The monotone-XGB check used a "48-60h horizon slice" CPU proxy.
  - The FAR fold (fit [0,30 h), valid [54,72 h), horizon 24-42 h) was built to mimic test.
  - — [LOG] `LOG.md` 2026-11-24 23:30 and 2026-11-25 15:15

### Inferences
- **Pseudo-horizon V2 design** (cheap: no retraining, CPU or one small job).
  - (1) Train each candidate (plain XGB, N1, N1b, N1b-H with horizon-matched L) on V2 fit rows as usual.
  - (2) For V2 valid rows, recompute the neighbour features from bank_L = fit rows older than (fit_end − L), for L ∈ {0, 12, 24, 36} h. To separate age from bank size, also run a fixed-width bank window [fit_end − L − 23 h, fit_end − L), so every L uses a 23 h bank.
  - (3) Score the fixed boosters. Plain XGB is constant across L. Report Δ(N1x − XGB) per L and per existing horizon slice.
  - This uses train rows only, needs no test statistics, and keeps predictions row-independent.
- **Acceptance criteria** (my proposal, to be ratified by the hive):
  - N1b-family Δ vs plain XGB stays ≥ 0 at L = 24 and 36 h.
  - The per-slice deficit slope does not grow with horizon. Currently N1 goes −0.00004 → −0.00042 over 0-14 h.
  - The candidate does not lose on V2 at L = 0 (the hive keep rule applies there).
- **P1-style diagnostics, run before any GPU spend:**
  - (a) Mean shift of each N1b column, valid vs fit. Target: |shift| below ~0.01 SD, down from N1's 0.02-0.04 SD.
  - (b) Informativeness |AUC − .5| per column on fit rows vs valid rows. Target: ratio near 1, vs N1's ~2-3x.
  - (c) Adversarial validation, fit vs V2, on N1b columns alone. Target: AUC no higher than the row-level features' baseline at a matched clock hour.
  - (d) Fraction of test rows whose neighbour age exceeds the 99th percentile of fit-row ages. A high fraction (my heuristic: >10%) means horizon-matched augmentation is required.
- **Rough noise floor.** Single-run noise is about ±0.0001 [LOG]. Pseudo-horizon deltas should be read across ≥ 2 seeds and judged on direction and consistency across L, not on a single number.

### Gaps
- I found no literature on statistically estimating performance at horizons beyond the validation window (for example extrapolating decay curves) for tabular CTR models. The pseudo-horizon design is standard practice by analogy (M5/Favorita sliding cut dates, Facebook delay curves), not a validated estimator.
- At L = 36 h the pseudo-horizon fold's bank comes from the first ~23 h of data. Those hours may have less mature history features, the same caveat decay.py noted, which confounds staleness with data maturity.

## Q5. Concrete recommendations for N1b, with numbers

### Takeaway
N1b (past-only, +4 h gap, + age, + growth) is the theoretically correct first step: it restores P1-style consistency in direction. On its own it leaves a horizon mismatch: training ages run roughly 4-20 h, test ages roughly 0-80 h+.
- Before spending GPU, run the free P1 diagnostics and the pseudo-horizon check.
- Add a horizon-matched-lag arm (N1b-H) using frozen-cut snapshots.
- Make the growth columns rate-based.
- Expect at most about +0.0001 on V2. Judge the variants mainly on the pseudo-horizon fold at L = 24-36 h.

### Cited Findings
- N1 on V2: 0.84073, solo −0.00027 vs plain XGB, both seeds down. N1 columns are 14.5% of gain, and 8 of 124 columns carry it. Blend: base4 + N1 gives +0.000098 (w 0.30); full pool + N1 gives +0.000067 (w 0.19). — [LOG] `LOG.md` 2026-11-25 (N1 entries)
- N1b as coded: query bank = rows older than t − 4 h; < 200 past rows → NaN; adds neighbour age (k10, hours); arm n1b_grow adds own − nbr for feature418/53/430/515. Estimate: equal-mean −0.00001..+0.00008, centre ~+0.00004. — [LOG] `LOG.md` 2026-11-25 16:20 (`work/tabr/n1_modal.py run_n1b`)
- Ordered TS vs holdout or leave-one-out: the principle of using only prior data gains 0.9-27% logloss for target statistics. Effects for label-free features are expected to be far smaller. — [CatBoost paper](https://arxiv.org/abs/1706.09516)
- Direct horizon-lagged features are standard in forecasting: per-horizon lag = n. — [btrotta/kaggle-m5](https://github.com/btrotta/kaggle-m5); [fast.ai forum: 5th place Favorita](https://forums.fast.ai/t/5th-place-solution-of-favorita-grocery-sales-forecasting/10009)
- Serving-matched staleness in backfills is standard: Chronon SNAPSHOT is midnight-accurate. — [Chronon docs](https://chronon.ai/authoring_features/GroupBy.html)
- Lag reduction helps retrieval models most: ModernNCA +2.19% (Section 4.1) / +2.63% (Table 6 vs split c). — [Cai & Ye](https://arxiv.org/html/2502.20260v2)

### Inferences
These are recommendations in priority order. All are mine, built on the findings above, and none has been run.

1. **Free CPU diagnostics first, on the saved kNN matrices or a 60k-row sample**, as in n2_probe:
   - (a) Fit-vs-valid mean shift of (nbr − own) and of the raw aggregates under N1b fit-row features. Pass: |shift| ≤ 0.01 SD (N1: 0.02-0.04).
   - (b) Informativeness ratio |AUC−.5|_valid / |AUC−.5|_fit. Pass: 0.8-1.25 (N1: about 2-3x).
   - (c) The fit-row neighbour-age distribution (p50/p90/p99) vs the neighbour ages test rows will see (h + within-bank age, h ~ 0-78 h). If more than ~10% of test rows exceed the fit p99, item 3 becomes mandatory before any test use of the age column.
2. **Run N1b as coded on V2 as the control for the family.** Expected Δ vs N1: small and positive, centre about +0.00004 [LOG]. A loss would point to bank-size or noise effects on early rows. In that case raise the NaN threshold from 200 to roughly 1-2k past rows, or drop the first ~6 h of fit rows from training, as the CatBoost variance argument suggests for early ordered rows.
3. **N1b-H, a horizon-matched arm (frozen-cut variant).**
   - Cuts every 6 h. Per fit row, sample L from the deployment-gap distribution, truncated to what is feasible: L ≤ t − (time for ≥ 200 past rows). Bank = rows before the largest cut ≤ t − max(4 h, L).
   - For a V2 run, use L ~ U(4, 13) h to mirror V2's own serving gap. For the final full fit, use L from the test horizon distribution (0-78 h, median ~40 h; empirical from test timestamps, which only uses timestamps, not test statistics of features or labels; confirm this reading of the rules with the hive), truncated as above.
   - Add the horizon column (t − cut) next to neighbour age.
   - The V2 score of the test-matched variant does not test its purpose. Judge it on item 5.
4. **Growth columns as rates.** For feature418/53/430/515 add (own − nbr)/max(age_h, 1) or log((own+1)/(nbr+1))/max(age_h, 1) next to the raw difference. At test, the raw difference shifts with h while a rate should not. Compare n1b_grow raw vs rate on the pseudo-horizon fold.
5. **Pseudo-horizon V2 check for every arm.** Bank cut L ∈ {0, 12, 24, 36} h before fit end, plus fixed-width 23 h bank windows. Fixed boosters, ≥ 2 seeds. Pass: Δ vs plain XGB ≥ 0 at L = 24 and 36 h, and a flat per-slice deficit (N1 today: −0.00004 → −0.00042 over 0-14 h). Report N1 alongside: if N1's Δ at L = 36 h is strongly negative (linear extrapolation suggests about −0.001), N1 should not be used on test as-is, whatever its V2 blend weight.
6. **Do not spend on ordered boosting or CatBoost Ordered mode for this problem.** Its gains vanish at our data size (Click: −0.05% logloss for Plain vs Ordered) [CatBoost paper]. The relevant transfer is the ordering principle for feature construction, which N1b and N1b-H already implement.
7. **Budget and rules.** Items 1, 4 and 5 can be done on CPU with saved matrices. Items 2 and 3 each need one V2 GPU/CPU job under the one-job-at-a-time rule. All banks are train rows only, no test statistics or pseudo-labels are used, and request_id is not used.

### Gaps
- The neighbour-age distribution for fit rows under N1b is not yet measured. The "4-20 h" figure is my estimate from V2's 15.2 h median.
- I assumed train rows are roughly uniform over 72 h when estimating that ~36% of rows can take a 40 h lag. The real time density, with its 12 h day/night cycle, will change this.
- Whether using the empirical test-timestamp distribution to shape L counts as a "test statistic" under the competition rules should be confirmed. It uses only timestamps, not features or labels, but this is a judgment call for the hive or Siddhant.
- No external evidence quantifies how much of N1's V2 deficit is due to direction (future neighbours) vs age. N1b vs N1b-H on the pseudo-horizon fold is the experiment that separates them.
