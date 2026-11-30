# ShareChat RecSys (Kaggle) — Full Factual Brief for an External Researcher

**As of:** 2026-11-25, about 12:00 IST. Submissions close 2026-11-25 23:59 IST.
**Purpose:** a complete, neutral record of the competition, the data, what the team tried, how deeply each attempt was carried out, and the measured results. The brief gives no recommendations. Where the team's records contain a hypothesis or interpretation, it is labelled **team interpretation**.
**Sources:** the team's experiment log (141 entries), path tracker, lessons file, research notes, EDA notes, and the public notebooks and discussion threads it collected. Numbers are copied from those records; none were recomputed for this brief.
**Update, 19:00 IST (Claude Code):** two sections added. **§A** (right below) is a one-page index of ideas already tested and closed, with the team's reading of why each failed. **§12** (end) records LOG #142–#171 (12:20–19:00). §0–§11 are unchanged from the 12:00 version; where §12 corrects them, it says so. Unlike the rest of the brief, §A gives verdicts.

---

## A. Already tried — check here before proposing

**How to use this:** if an idea matches a row, it was run and closed. Re-propose it only with a stated reason the result would differ *on this data*, and say which number in the row you expect to change. "Mechanism" is the team's interpretation, backed by the measurement in the same row.

### A.1 Ruled out by the rules (not a modelling question)

| Idea | Why it is out |
|---|---|
| Anything built from `request_id`: features, request/slate grouping in a loss (e.g. LambdaRank by request), request size or position, teacher→student distillation through request_id | Host ruling (thread 760657): the model "should not have features derived from request_id/request grouping". Same basis covers losses and distillation. |
| "Legal" request-size / position proxies (models trained to predict request size from row features) | Their training labels exist only through request_id. Also small: +0.0008 on a 0.8297 CPU diagnostic, never on V2 (§2.4). |
| Rank or percentile averaging of test predictions; any statistic fitted on test rows; pseudo-labels | Ranking test rows uses other test rows, which breaks row-independence. Probability or logit means only. |
| Privileged-information distillation (a teacher that also sees an item's future engagement among other users within train) | Siddhant 25 Nov ~19:50: not pursued. Same method family as the banned request_id distillation (other rows' labels tied to this row reach its training target), and it behaves like target encoding fitted on future data, which did not transfer. Plain ensemble distillation (teacher = out-of-fold predictions from row features only) is a different case and stays open. |
| A graded label (watch time, watch fraction, likes) | No such column. Train has only `watched` and the banned `request_id`. |

### A.2 Tested and closed

| Idea | Tried as | Result | Mechanism (team reading) | Where |
|---|---|---|---|---|
| Ranking / pairwise / AUC-surrogate losses | NN add-on softplus pair loss; NN hinge as main loss; HCT-ODST port (hinge + aux + SWA); XGB `rank:pairwise` (one global group, pair_method mean, 8 pairs/row, normalization off) | NN −0.00025 (4/4 folds), −0.0008 V2; HCT V2 0.83659, weight 0; XGB V2 **0.83646 vs 0.84048** logistic twin; its blend delta −0.000008, no weight helps on h2 | Logistic loss is strongly proper, so it already optimises AUC at this sample size. With 5% positives only ~9.5% of random pairs are informative; with 8 pairs/row ~66% of negatives get no gradient per round. XGB peaked at round 16. | LESSONS 24 Nov; LOG #139, #167, #168 |
| Fitted blend weights / Caruana / level-2 stacking | Caruana on V2 halves; LR / splines / LightGBM stackers; residual LightGBM on the blend logit | Public: equal mean 0.83529 vs Caruana 0.83491 / 0.83495. Stackers ≤ Caruana; residual +0.00000 | Forecast-combination puzzle: near-equal, highly correlated legs (corr 0.97–0.99), so weight-estimation error exceeds the gain | §6.16 |
| Another model's score as a feature or offset | Linear embedding score as XGB feature; XGB on LR-logit `base_margin`; TabR on XGB logit; bilinear residual; XGB on transformer logit | −0.00013 (took 32% of split gain); **−0.00194**; −0.00361; −0.00481; +0.00009 (the only positive) | A strong summary column crowds out finer splits; an offset built from the learner's own inputs adds no information (LR weight −0.025 on h1) and forces staircase fits | LOG #151, #153 |
| Embedding transforms after the 49 user×video dots | Raw 448 dims; PCA; k-means TE; Hadamard; cosines; norms; bilinear; watcher prototypes; PairTower 310→32 bottleneck; in-batch InfoNCE | All ≤ +0.0001 (PCA +0.0001 and latent sums +0.00027 kept); dropping raw dims **+0.00038**; InfoNCE +0 | The vectors come from ShareChat's production two-tower model; its u·v is close to a sufficient statistic of what they know about engagement. Once the dots exist, the transforms tried added no *usable* information for trees (the dots themselves did: +0.0061, a re-encoding that trees could not compute; Xu et al. 2020, V-information) | §6.5, §6.9, §6.19 |
| A separate raw-embedding "view" (NN on the 448 dims only) | Muse retrieval path, 150k sandbox | 0.8139 alone vs XGB 0.8333; Pearson 0.821 with XGB; too weak to add | Diverse but weak; strength beats decorrelation (4+ logged cases) | §6.11 |
| New NN architectures on the same features | PairTower, DCN / DCN-v2, TabR (×2), RealMLP, HCT-ODST, tokenized transformer | Each ≤ +0.00006 in the blend; Spearman 0.97–0.99 with existing legs; TabR legs −0.00003..−0.00008 in the equal mean (dropped) | Same features, same learnable function; every family has the same per-segment profile (top author ~0.876, rest ~0.808) | §6.9–6.14, §9.3 |
| ID target encodings, counts, native categoricals | sid W1 (counts, TE, native cats, user, dates); LightGBM native IDs; past-only item/author TE | ≤ +0.00014; LightGBM capped at 38–69 trees; TE does not transfer train→test window (LOG #12, 23 Nov 11:10: public 0.79559 vs OOT 0.873) | Users: only 5.6% of V2 rows have a user seen in the fit window. Item popularity drifts. In-row history counters (60–252) already carry the information | §6.4, §12.7 |
| Label channels from retrieval / neighbours | Item / content TE, trend (recent vs long-run), audience affinity, kNN-as-feature with labels | Increments over XGB: TE −0.00007, trend −0.00014 (unstable, ~−7 SD), affinity −0.00002; kNN-as-feature −0.004 | Rare positives (~2.5 per 50 neighbours); video neighbours are 81% the same item | LOG #152, #160 |
| More seeds / row bags for GBDTs | Seed bags; colsample/subsample bags (5a); 40% negative down-sampling (5b) | Seed spread on V2 0.00006 (.84048/.84042/.84054/.84043); bags as legs 0.84097 / 0.84100, kept, but no further gain in sight | A GBDT at eta 0.05 with subsampling is already a stable estimator | LOG #171 |
| Further regularisation of the stable-core XGB | mcw 160 + colsample .4; forest 5; all 630 cols | 0.84093 / 0.84097 / 0.84094 (single seeds) vs leg 0.84121; folded in: blend −0.000002 | The regularisation gain is used up | LOG #171 |
| Monotone constraints | 29 features (25 latent sums + 4 counters) passing a strict direction test | −0.00013 (both seeds); tails, where it binds, −0.00026; helps *less* at 48–60 h | Only 0.029% of test rows leave the train range; trees already extrapolate flat; constraints also block interactions | LOG #147 |
| Recency weighting / drift fixes by time | XGB half-life 24 h / 12 h; NN recency; recent-data cooldown | hl24 −0.00014 on the test-like FAR fold; hl12 −0.00014; NN dead | No feature-label decay inside train (late vs in-window edge ratio 0.87–1.33); V2 halves do not decay. The drift present is in the inputs, handled by drift-pruning | §6.17, LOG #165 |
| Counter rescaling / counter drift hedge | feature255–286 ×12, ×100, /12, shuffled | −0.00006 (shuffle −0.00007) | feature279 is bimodal; the "5.1M vs 400k" median is a mixture flip, not a scale change | LOG #144 |
| Counter ratios + recovered denominators | fe_hunt, 767 cols | +0.00014 solo, +0.00001 in the blend | The trees already use the parent columns | LOG #146 |
| Re-weighting the same 19 full-fit models | Equal, Arsen-only, half/half, class 50/50, family-equal, 50/50 ours/Arsen (± tabr2) | 7 files, public 0.83525–0.83529 | Blend saturated on this model set | LOG #159, #163 |
| DART | pruned XGB, DART eta .1, drop .1 | 0.83956 alone (kept only for +0.00001 in TS_A) | Regularisation variant | LOG #171 |
| Grid denoising (Upstage) | Scan of all 584 numerics | 0 of 584 sit on a non-integer grid | Nothing to denoise | LOG #171 |
| Per-segment logit offsets (cross-segment score levels) | Offsets for top author / seen user / seen item, fit on V2 h1, judged on h2 | h2 −0.000016 to −0.000154; offset signs flip between halves; in-sample ceiling on h2 ≤ +0.00007 | Segment levels move inside V2 in directions one half does not predict; the misordering is real but tiny | LOG 19:30 |
| Ratios inside the 8 dropped drift blocks (Sam's idea A) | 2528 within-block ratios screened; 40 best into the stable-core CPU harness | screen 0 pass; harness seed 0 +0.00037, seed 1 −0.00066 | Drift in those blocks is multivariate; ratios drift about as much as parents (median adv 0.519 vs 0.532) and add no stable signal | LOG 20:45 |
| Transformer seed / LR axis | 6 seeds, LR 6e-4, cosine horizons | Seed axis spent; LR bag no held-out gain | Variance already averaged | §6.10 |

### A.3 What has worked (for contrast)

| Change | Gain | Where |
|---|---|---|
| XGB replacing a capped LightGBM | +0.0104 CV | §9.1 |
| Correct off-diagonal embedding crosses (49 dots) | +0.0061 XGB / +0.0054 NN | §9.1 |
| Latent sums; PCA | +0.00027; +0.0001 | §9.4 |
| Importing Arsen's v1 + v2 models | +0.00034 public | §9.1 |
| Equal weights instead of Caruana | +0.0003–0.0004 public | §6.16 |
| Drift-pruning (drop 8 drifting blocks, 137 cols) | +0.00015 vs fe_new | LOG #165 |
| Stable-core XGB (548 cols, mcw 80, colsample .5, forest 3) | leg 0.84121 vs sid XGB 0.84100; blend B6 +0.00005, TS_A +0.00010 vs S1 | LOG #171 |
| N1b arm A (past-only neighbour features) | 0.84116 vs 0.84100 solo (7/8 blocks); equal mean +0.000066 (8/8) | LOG #169 |

### A.4 Bar for a new proposal (19:00, ~5 h to the deadline)

1. Legal under §1.3 and A.1.
2. Not a row of A.2, or it names the number there it expects to change and why.
3. Names the fact about this data it exploits (§2, §12).
4. States the expected **blend** gain, not the solo gain. One leg in a ~22-leg equal mean is diluted ~1/n; public noise between files is ~0.0004.
5. Fits the clock: V2 result, full refit (Siddhant's OK) and file build before the 21:30 cutoff proposed for the final two files.

---

## 0. How to read this document

### 0.1 Score types

| Label | Meaning |
|---|---|
| **public** | Kaggle public leaderboard, about 40% of test rows. The other 60% (private) decides the final ranking. |
| **V2** | One walk-forward fold: fit on train rows [0, 1,150,000), validate on rows [1,150,000, 1,537,638). That is 387,638 rows, about the last 13 h of train. From 25 Nov 00:45 this is the only CV used. |
| **4-fold** | Mean over four walk-forward folds K1 / V1 / K3 / V2 (definitions in §4). This was the main CV from 23 Nov evening to 25 Nov 00:45. |
| **H1 / H2 (V2 halves)** | Blend gate. Blend weights are picked on V2 rows [1.15M, 1,343,819) (half 1) and scored on rows [1,343,819, N) (half 2). |
| **5-block harness** | An older CV: 5 time-block folds plus a tail holdout. Used on day 1 only. Its numbers cannot be compared with walk-forward numbers. |
| **tail-OOT** | One holdout: the last ~12 h of train (fit 1,281,788 rows, valid 255,850). Used on day 1 only. |
| **sandbox** | First N rows in time order (60k / 150k / 240k), one 80/20 split. Not comparable with anything else. |
| **univariate AUC** | ROC-AUC of one column or derived quantity on a train sample. This is not a model score. |

### 0.2 Depth tags

Each experiment below carries a depth tag, so the reader can tell a full evaluation from a quick screen:

- **[full 4-fold]**: all 4 walk-forward folds, full fold rows.
- **[V2 only]**: one fold, full rows.
- **[K3 only]**: one fold (fit [0, 1.0M)), full rows. Used as a one-fold screen.
- **[sample]**: a row subsample. The size is stated each time.
- **[smoke]**: a pipeline test; the number is not a verdict.
- **[offline]**: recomputed from predictions that already existed, with no new training.
- **[not run]**: proposed, designed or coded, but never executed.

Seed counts are given as "M seeds" or "2-seed bag". Costs are Modal GPU dollars as the log states them.

### 0.3 Known measurement caveats

These caveats apply throughout the brief:

1. Several GBDT numbers (XGBoost, CatBoost, and the ported Arsen models) early-stop on the same validation rows they are scored on. These numbers are mildly optimistic. The TabM NN numbers from 24 Nov onward use a fixed epoch count and are not affected. The log measured the "oracle epoch" bonus for TabM at about +0.00003 to +0.00005.
2. Measured seed noise on V2:
   - TabM single seed sd ≈ 0.00007; 2-seed means 0.84006–0.84071 across seed pairs.
   - XGBoost single seed sd ≈ 0.00010 per fold.
   - Transformer seed spread ≈ 0.0005 on one fold.
   - Many effects below are smaller than these noise levels.
3. Walk-forward CV has run about **0.0055 above public** (CV 0.84048 → public 0.83495 for the first blend submitted). §9.2 has the details.

---

## 1. The competition

### 1.1 Task and metric

- **Task:** predict P(watched) for each impression row: one video post shown to one user on ShareChat. The target is binary `watched`.
- **Metric:** ROC-AUC, one global AUC over all rows of the scored subset. It is not computed per user or per request.
- **Submission:** a CSV with columns `id,watched`, one row per test id (1,037,090 rows).

### 1.2 Data shape

| File | Size | Rows × cols |
|---|---|---|
| train.parquet | 3.46 GB | 1,537,638 × 624 (incl. label) |
| test.parquet | 2.47 GB | 1,037,090 × 624 |
| sample_submission.csv | 11.33 MB | 1,037,090 |

- Positive rate in train: about 4.98% (76,553 positives).
- Column names are masked as `feature1 … featureN`. The Data tab gives **no column descriptions and no column-group descriptions**.
- One unmasked column, `request_id`, exists. It must not be used (see §1.3).
- Time span (from a public notebook and team checks):
  - train covers about 72 h, 2026-10-25 18:00 → 10-28 18:00;
  - test covers about 78 h, 10-28 18:00 → 10-31 24:00;
  - test has a ~6 h hole with almost no rows, around Oct 29 18:00–24:00.
- How test is divided into public and private is not documented: random vs. by time is unknown. The question was asked on the forum (thread 759717) and is unanswered.

### 1.3 Rules that shape the solution space

**Serving-time / row-independence (a prize condition):**
- Each row must be predicted independently, using only that row's own features, or statistics fitted on **train**.
- Features derived from other rows are prize-ineligible. That covers request grouping, aggregates over test, and one row's prediction influencing another.

**Organizer clarifications** (forum threads 758071, 759267, 759936, 760657, 760704):
- **Not allowed:**
  - request_id-derived features (request size, position in request, within-request ranks or means);
  - request_id as a categorical;
  - a teacher model that uses request features, distilled into a row model;
  - pseudo-labelling test rows.
- **Allowed:**
  - target encoding computed on train;
  - global train statistics;
  - any precomputed history aggregate that is already a column of the row.
- The team's own compliance list also bans rank or percentile averaging of model outputs in the blend, and any statistic fitted on test.

**Limits and review:**
- At most 5 submissions per day.
- Up to 2 final selections.
- Top teams must hand over reproducible code and a write-up, and are reviewed for compliance.
- Non-compliant teams are skipped in the final ranking.

**Other rules:**
- India-based eligibility.
- Max team size 5.
- A separate ShareChat registration form is required.
- No private sharing of code or data outside the team.
- External data is allowed if it is publicly and freely available.

**Timeline:**
- Launched 11 Nov 2026.
- Submissions close **25 Nov 23:59 IST**.
- Private LB on 30 Nov.
- Finale in Bangalore on 5 Dec; attendance is required for a prize.

### 1.4 Sponsor context

- ShareChat's own paper (arXiv 2312.01760, FIRE'23) reports Video Play ROC-AUC of 0.79 (CatBoost) to 0.81 (MMoE) on a similar row-level setup with far more data.
- The same sponsor ran RecSys Challenge 2023, which used masked tabular ad data. The 1st-place solution (Layer 6) was a tokenized Transformer with contrastive self-supervision.

---

## 2. What is known about the data

The data has no descriptions, so everything here was inferred by the team from train statistics. All of it is **team interpretation** unless marked as verified.

### 2.1 Column families

**Time:**
- **feature1:** the impression timestamp, in ms.
  - Label AUC 0.507.
  - It separates train from test perfectly (AUC 1.000), since 100% of test rows are later than the train maximum.
- **feature3:** hour of day.
  - Watch rate ranges from 0.045 (03–04 h) to 0.059 (10 h).
  - sin/cos encodings showed no linear signal.
- **feature57 / 58 / 59:** epoch timestamps.
  - Units: feature57 is mostly seconds, feature58 seconds, feature59 milliseconds.
  - Converted to ages in days, feature57 has a median of ~405 days, so it is hypothesised to be account age.
  - `d58_59 = f58 − f59/1000` has univariate AUC 0.585 and does not drift between train and test.
  - A float32 cache destroys these columns: the epoch values round to ~2 min. They must be kept as int64 or as ages.

**String IDs:**
- feature5 = user (421,120 values in train).
- feature18 ≡ feature24 = item/post (~75k values; the two columns are identical).
- feature23 = author/creator (30,224 values; the top author has 44–45% of all rows).
- feature15 and the low-cardinality strings feature7, 9–12, 14, 19–21.
- feature19 and feature21 share an identical null pattern (51% null); their null-indicator AUC is 0.562 flipped.

**Embeddings (verified by a full-file census):**
- feature26–32 are 7 user vectors and feature40–46 are 7 video vectors. Every one is exactly 32-d (no variable length).
- Nulls: user side ~0.65%, video side ~0.016%.
- feature33–39 and feature47–53 are scalars hypothesised to be per-model user and video intercepts (biases).

**Integer counters:**
- The 88 Int64 columns behave like counters, cumulative statistics and ages, not hidden IDs.
- Example: feature189–252 show a monotone dose-response with |Spearman| 0.5–0.97.
- Counter "window" blocks come in groups of 13, starting at feature60 / 73 / 86 / ….

**Deep numeric region feature313–622:**
- 310 columns with an effective dimension of 22.5 (participation ratio of the correlation spectrum).
- It contains lagged or shifted copies: the 388–412 and 413–437 blocks are copies offset by 28 columns (feature399 ≥ feature427 in 100.00% of rows), and 586↔606, 522↔609 and others are near-duplicates.
- Block 488–512 is the strongest block: a tiny GBDT on it alone scores 0.7757.
- Block 588–622 has about 2 effective dimensions.
- No missingness signal anywhere in 313–622.

**Popularity counters feature255–286:**
- These separate days most strongly.
- They follow a ~12 h day/night cycle rather than a trend. Example: feature279 median ~400k at night, ~50k by day, and 5.1M on the first test night.

### 2.2 Strongest single signals (univariate AUC, train samples)

| Quantity | AUC |
|---|---|
| dot(feature30, feature46) + feature37 + feature53 ("latent" sum) | **0.779**, the strongest single quantity measured |
| dot(feature32, feature43) + feature39 + feature50 | 0.741 |
| dot(feature32, feature43) | 0.709 |
| dot(feature30, feature46) | 0.704 |
| feature418 / feature419 | 0.706 / 0.704 |
| feature417 / 410 / 411 | 0.69–0.70 |
| f83/f73 (counter ratio) | 0.646 |
| dot(feature31, feature44) | 0.635 |
| diff(feature399, feature427) (lag diff) | 0.609 |
| video-vector norm (pair 4) | 0.607 |
| d58_59 | 0.585 |
| "diagonal" dots 26·40 … 32·46 | 0.507–0.549 |

Notes on these signals:
- **The informative user×video pairs are off-diagonal** (32↔43, 30↔46, 31↔44). The day-1 pipelines used the diagonal pairs. **Team interpretation:** u·v + b_u + b_v reproduces a pretrained recommender's logit.
- Plain logistic regression on the 49 dot products plus 14 biases scores 0.811. On the dots alone it scores 0.728.
- **Author regime:** the feature408–419 family is author-conditioned. feature418 scores AUC 0.762 within the top author's rows and 0.658 on all other rows. Control columns 430 and 352 show no such gap.

### 2.3 Entity novelty across time (verified)

- Users barely persist. In the second half of train, 99.3% of rows have users unseen in the first half.
- Share of validation rows whose user appears in the fit window:

  | K1 | V1 | K3 | V2 | Test vs train |
  |---|---|---|---|---|
  | 2.9% | 3.9% | 4.9% | 5.6% | 7.0% |

- A public notebook reports train/test user overlap of 6.25% and item overlap of ~73.7%.
- Author and item target encodings are stable over time: the early↔late correlation is 0.955 for author and 0.984 for item. User target encoding has essentially no support.
- In V2, 94.5% of rows have unseen users and 11% have unseen items. On those rows TabM scores 0.84104 for unseen users and 0.83561 for returning users. The new-user rows are slightly *easier*.
- Distinct entities: 434.7k distinct user vectors (3.5 rows per user) and 1.14M distinct video vectors. Only 0.5–0.7% of V2 rows have a user or video vector seen in the fit window.

### 2.4 Request structure

This was measured to understand the leaderboard. **The team never used it in any submitted model.**

- In train, 83.6% of requests contain no watched row.
- Watch rate falls with request size: 15.3% at 1 row, 3.3% at 5, 0.88% at 10, 0.18% at 20.
- Within a request, feature1 (time) and feature5 (user) are constant in 100% of requests. About 275 columns are constant within a request, including feature2–17 and feature60–153.
- No row column encodes position within a request (max |corr| 0.0023).
- **Diagnostic only** (CPU XGB, fit hours 0–48 → validate 48–72):

  | Arm | AUC |
  |---|---|
  | Row-local features | 0.82969 |
  | + out-of-fold-predicted request-size and position proxies (legal) | 0.83051 (+0.0008) |
  | + true request size (**banned**, diagnostic only) | 0.88452 (+0.0548) |

### 2.5 Train vs test shift

Adversarial validation at matched clock hours (30k vs 30k rows, 3-fold; feature3/57/58/59 excluded):

| Period gap | Train vs train | Train vs test |
|---|---|---|
| 24 h | 0.966 | 0.965 |
| 48 h | 0.970 | 0.963 |
| 72 h | n/a | 0.968 |

- Any two days are easy to tell apart, but test is no more different from train than one train day is from the next.
- The top-30 signal features show mean shifts ≤ 0.039 pooled std, with identical null rates.
- An early version of this check reported AUC 0.985. That number was confounded by hour of day and a tie bug, and was superseded.

---

## 3. Leaderboard landscape (public LB)

**Snapshot on 24 Nov, 110 teams:**

| Band | Score range | Notes |
|---|---|---|
| Top 45 teams | 0.867 – 0.923 | No team between 0.8361 and 0.8678 |
| Compliant-looking cluster | 0.8337 – 0.83609 | #46 = 0.83609; many teams at 0.8351–0.8354 |
| This team (24 Nov) | 0.83495 (#62) | |
| This team (25 Nov) | **0.83529** | gap to 0.83609 = −0.0008 |

- Three teams disclosed both a high LB score and a lower compliant score:
  - Arsen Zakaryan: 0.88621 vs 0.83537 (+0.051).
  - Omkar Kadam: 0.88347 vs 0.82758 (+0.056).
  - Another team said request_id gives "about +0.05".
- **Team interpretation:** the 0.867+ pack uses request context. The relevant frontier for prizes is the compliant one, about 0.836 public.
- The leaderboard shows each team's best entry only, so the compliant scores of the top teams are not observable.
- An entry labelled "Benchmark Submission" at 0.88706 is listed under a participant's name. Nothing documents what it uses.
- Public notebooks (§7) top out at 0.83537 public for a compliant pipeline.

---

## 4. Validation schemes used, in order

### 4.1 Tail-OOT (23 Nov morning)

- One split: the last ~12 h of train.
- It ranked candidates badly:
  - v2: OOT 0.87338 → public 0.79559 (leaky target encoding, §6.4).
  - NN v1: OOT 0.82738, but its blend scored public 0.80820, below the GBDT-only blend at 0.81647.

### 4.2 5-block harness (23 Nov)

- 5 time-block folds plus tail.
- Replicated across Kaggle and Modal to 5 decimals.
- Most configs were measured on a LightGBM capped at 38–69 trees (§6.2).

### 4.3 Walk-forward folds (23 Nov evening → 25 Nov 00:45)

Each fold fits on train rows [0, F) and validates on every later train row:

| Fold | Fit rows F | Fit window | Valid window |
|---|---|---|---|
| K1 | 600,000 | ~34 h | ~38 h |
| V1 | 800,000 | ~42 h | ~30 h |
| K3 | 1,000,000 | ~48 h | ~24 h |
| V2 | 1,150,000 | ~59 h | ~13 h |

- Test is 0–78 h after the end of train, median about 40 h.
- The keep rule was one change at a time, +0.0003 on the 4-fold mean with ≥3/4 folds up. Exceptions were made for consistent sub-bar gains (4/4 folds up).
- A V2-only screen agreed in sign with the 4-fold verdict on 14 of 15 arms.

### 4.4 V2 only (from 25 Nov 00:45, by the team lead's decision)

- Keep rule:
  - first +0.0003 on V2;
  - from 02:30–02:40, **any positive V2 gain**.
- Blend weights are picked on V2 half 1 and scored on half 2.

---

## 5. Current state and submission history

### 5.1 All public submissions

| Date | Contents | Validation at the time | Public |
|---|---|---|---|
| 23 Nov | v1 LightGBM, all features, IDs as native categoricals | tail-OOT 0.82331 | 0.81604 |
| 23 Nov | 50/50 v1 + local LightGBM | — | 0.81647 |
| 23 Nov | v2 LightGBM + target/frequency encoding (leaky) | tail-OOT 0.87338 | 0.79559 |
| 23 Nov | same v2 file, submitted twice by mistake | — | 0.79559 |
| 23 Nov | 50/50 (LGB blend) + NN v1 | — | 0.80820 |
| 24 Nov | Caruana logit blend of 4 full-train legs: XGB .50 / TabM .31 / CatBoost .14 / Transformer .06 | 4-fold 0.84048 | 0.83495 |
| 25 Nov | Caruana of our 4 legs + Arsen v2's 5 models | V2 0.84184 (in-sample) | 0.83491 |
| 25 Nov | **Equal probability mean of 19 full-refit models**: ours 4 + Arsen v2 5 + Arsen v1 8 + TabR + RealMLP | V2 0.84174 | **0.83529 (best)** |
| 25 Nov | 0.5 × Arsen v1 (his weights) + 0.5 × Arsen v2 5 | V2 0.84177 | 0.83526 |
| 25 Nov | 0.5 × our 4-leg blend + 0.5 × all 13 Arsen models | V2 0.84176 | 0.83525 |

Notes on the submissions:
- No single model has ever been scored alone on public. Every walk-forward-era submission is a blend.
- The three 25 Nov equal-weight bets landed within 0.00004 of each other on public. V2 ranked them in the same order as public, within 0.00005.
- Arsen's v1 models raised all three bets by about +0.0003 over Arsen v2 alone. Our in-house legs on top of the Arsen models added about +0.00003.

### 5.2 Best individual legs (V2, full rows)

| Leg | V2 AUC | Notes |
|---|---|---|
| Arsen v2 TabM-mini top250 | 0.84109 | ported, his code; epochs chosen on V2 |
| Our XGBoost (1771ead8) | 0.84100 | early-stops on V2 |
| Arsen v2 LightGBM ordinal | 0.84077 | rounds chosen on V2 |
| Our TabM c5, 4 seeds | 0.84076 | fixed epoch, reproducible |
| Arsen v2 TabM-mini rich | 0.84072 | |
| Arsen v2 XGB d3 | 0.84063 | |
| Arsen v1 TabM raw48 | 0.84063 | |
| Arsen v1 XGB d5 | 0.84058 | |
| Our TabM c5, 2 seeds | 0.84034 | |
| RealMLP run 2 / 3 | 0.83988 / 0.83987 | |
| Arsen v1 CatBoost | 0.83987 | |
| Transformer tf_sup, 6 seeds | 0.83995 | 4-fold mean 0.83888 |
| TabR C23 | 0.83959 | |
| Our CatBoost (092d9e81) | ~0.8385 standalone (4-fold) | blend leg |
| HCT-ODST port | 0.83659 | |
| NN2 PairTower | 0.83643 | |
| DCN (sandbox champion, retrained on the walk-forward folds) | 0.83605 | |

### 5.3 Blend ceiling on V2 half 2 (honest)

| Pool | H2 AUC |
|---|---|
| Our 4 legs, Caruana | 0.84154 |
| Arsen v2's 5, equal mean | 0.84195 |
| Arsen 5 + ours 4, Caruana | 0.84202 |
| 20-leg pool | 0.84201 |

---

## 6. Everything the team tried, by family

### 6.1 LightGBM kernel line on Kaggle CPU (23 Nov)

All versions are single runs on full rows, scored by tail-OOT.

| Version | What | Result | Depth / status |
|---|---|---|---|
| v1c | LightGBM, all features | crashed (KeyError) | — |
| v1d | LightGBM, all features; 35 geometry features on diagonal embedding pairs; IDs as native categoricals | OOT 0.82331, best_iter 69; **public 0.81604** | 1 run |
| local1 | Similar LightGBM on a local machine, 642 features | OOT 0.82278, best_iter 83; corr 0.982 with v1 | 1 run |
| v2 | + OOF time-block target encoding (smoothing 30) and frequency encoding for user / item / author / feature6 / feature20; 127 leaves | OOT 0.87338, best_iter 234; **public 0.79559** | 1 run. The TE was computed on all train before the split, so it leaked |
| v3 / v3b | v2 + 448 raw embedding dims + null flags | OOM-killed (float64 upcast) | no score |
| v3c | same as v3, fixed loader | OOT 0.87383 (carries the leaky TE) | 1 run, never submitted |
| v4 / v4b | raw dims, no TE | crashed (no data source; NameError) | no score |
| v4c | raw dims, no TE | OOT 0.82174, best_iter 38 | 1 run, never submitted |

Proposed and **not run**: a seed-averaged v2, TE with smoothing 300+, and a "TE-lite" variant.

### 6.2 Feature-engineering configs on the 5-block harness (23 Nov)

- **Model:** LightGBM with v1d parameters and IDs as native categoricals. It early-stopped at **38–69 trees** in every run.
- **Depth:** 1 run each, full rows, 5 folds.

| Config | Fold mean ± std |
|---|---|
| A: base, IDs, diagonal geometry (642 features) | 0.82048 ± 0.00253 |
| B: A + 448 raw embedding dims | 0.82044 ± 0.00247 |
| FE_F1_prod (per-dimension product statistics) | 0.82059 ± 0.00234 |
| FE_F1R_nv | 0.82077 ± 0.00252 (best) |
| FE_F1R_tepast (past-only author/item TE) | 0.82068 ± 0.00242 |
| FE_F1R_block (block statistics) | 0.82033 ± 0.00236 |
| FE_F1R_regime (author-regime features) | 0.82053 ± 0.00226 |
| FE_F1R_tepast_regime | 0.82041 ± 0.00221 |
| FE_F2_stack | 0.82062 ± 0.00236 |
| FE_F1R_miss (missing-count) | 0.82065 ± 0.00222 |

- All 9 configs fall within 0.82033–0.82077, which is inside noise.
- Later, the team attributed the flat results to the 38–69-tree cap and to the wrong (diagonal) embedding pairs. These are therefore verdicts about a capped model, not about the features.
- Top author vs rest OOF AUC: 0.861 vs 0.786.

### 6.3 GBDT "zoo" on the 5-block harness (23 Nov)

- **Design:** 34 legs over 8 feature views (16 LGB, 8 XGB, 8 CatBoost, 2 linear). **Only about 11 legs produced results.** The rest were stopped by a stop order or never launched.
- First smoke run: best_iter = 1 on every fold. The cause was a validation Dataset without labels; it was fixed.

| Leg | CV mean |
|---|---|
| lgb_f1_a (= config A) | 0.82048 |
| **xgb_f1_a (same features, IDs as plain integer codes)** | **0.83085 ± 0.00241** (+0.0104 over LGB; 337–480 trees) |
| lgb_f2_a (+ raw dims) | 0.82060 |
| lgb_f2_b | 0.81948 |
| lgb_f3_a / f3_b / f3_c (+ honest TE + frequency) | 0.80811 / 0.80896 / 0.80769 |
| lgb_f4_a (v2's exact features, honest TE) | 0.80722 |
| xgb_f3_a (depth 6, with TE) | 0.81475 |
| cat_f1_a | crashed (float categoricals); the fix was **never re-run** |

- An ensemble of 6 LGB OOF sets scored 0.82113 (+0.0005).
- A stacking attempt scored 0.81495 and was rejected.
- xgb_f1_a's test predictions were **never submitted**.

### 6.4 Target encoding and ID handling (all dates)

| Variant | Model | Result | Depth |
|---|---|---|---|
| Global TE (leaky) | LGB v2 | OOT 0.87338 → public 0.79559 | 1 run |
| Honest out-of-fold TE + frequency | LGB zoo | ≈ −0.013 CV vs no TE | 4 legs, 5-block harness |
| Past-only author/item TE | LGB harness | +0.00020 (neutral) | 1 config |
| Honest TE | XGB zoo | 0.81475 vs 0.83085 without | 1 leg |
| ID encodings (counts, TE, native categoricals) on the XGB | XGB W1 | all ≤ +0.00014, none kept | full 4-fold |
| TE / count blocks as NN inputs | TabM W4 | sidte −0.00007; sidnum −0.00003 | full 4-fold, 2 seeds |
| ID embedding tables in the NN | TabM W2 | −0.00003 | full 4-fold |
| Item/author "watch rate" + counts | residual probe on TabM | −0.00016 | V2, offline |
| CatBoost native ID categoricals (ordered CTR) | CatBoost | overfit at 44 iterations, −0.00007 | K3+V2 screen |
| 39 out-of-block ID encodings as inputs | RealMLP r3 | solo = r2; blend +0.00006 vs +0.00003 | V2 |
| 3 LightGBM legs: native IDs / OOB counts / OOB TE | LightGBM | smoke only: 0.8336 / 0.8361 / 0.8359 on a 100k/50k K3 slice | **smoke**; full V2 **not run** (on hold) |
| KMeans content clusters (k = 64/512) as TE | XGB | +0.00006 alone, +0.00002 on top of PCA | K3+V2 screen |
| Leave-one-day-out ID TE (from a public notebook) | — | — | **not run** |

### 6.5 XGBoost main line (23–25 Nov)

This is the strongest in-house GBDT. It runs on walk-forward folds on an L4 GPU, 2 seeds per arm.

**Starting point** (23 Nov):
- base 0.83172 (4-fold).
- base + 49 correct user×video cross dots: **0.83778 (+0.0061, 4/4)**.
- Dropping the 448 raw embedding dims then gave 0.83816 (+0.00038).

**Earlier waves** (only summaries are logged):
- W1: ID encodings ≤ +0.00014.
- W2: group aggregates −0.0005.
- W2b: slightly negative.
- W4: depth 10 and lossguide trees −0.0014 to −0.0024; recency weights and augmentation ≤ 0.
- 7 crashes cost about $0.90.

**Greedy round** (24 Nov) [full 4-fold, 2 seeds, one change at a time]:

| Change | Δ (4-fold) | Folds up | Kept? |
|---|---|---|---|
| num_parallel_tree = 3 ("forest3") | +0.00105 | 4/4 | yes |
| lr 0.1 → 0.05 | +0.00026 | 4/4 | yes |
| 49 latent sums dot + bias_u + bias_v | +0.00027 | 4/4 | yes |
| depth 8 → 6 | +0.00015 | 4/4 | yes |
| counter rates (24 ratios) | −0.00000 | 2/4 | no |
| lag-28 diffs | +0.00004 | 3/4 | no |
| date features | −0.00003 | 1/4 | no |
| dates without raw 57/58/59 | −0.00000 | 3/4 | no |
| norms of 14 embeddings | +0.00005 | 3/4 | no |
| Arsen-style regularisation (eta .03, mcw 20, subsample .85, colsample .7) | +0.00007 | 4/4 | no |

- The champion after this round, 6c981dcf, scores **0.83988** (K1 0.83887 / V1 0.83910 / K3 0.84071 / V2 0.84086).
- 5 seeds averaged were worth +0.003 by themselves, early on.

**Embedding pass** (24 Nov):

| Block | Result | Depth |
|---|---|---|
| 8 PCA components per embedding set | +0.00010 (4/4), **kept** → **0.83998** (1771ead8; V2 0.84100) | full 4-fold |
| KMeans TE | +0.00002 on top of PCA | K3+V2 screen |
| cross-dot statistics | −0.00003 | K3+V2 screen |
| Learned bilinear rank 4 | 0.798 alone vs plain LR on the dots 0.811; dead at the local gate | local K3 |
| Bilinear v2 (FwFM + residual) | failed the gate (−0.0048) | local K3 |
| Watcher prototypes (item/author audience vectors, 9 columns) | −0.00001 | full 4-fold |
| Linear embedding score (stacked) | −0.00013 (0/4); it took 32% of split gain | full 4-fold |

- Cosines, Hadamard products, self-dots and norms had already been tested as slightly negative or neutral.
- Five ideas from the team's embedding report were **not run**: per-pair scores, (item, user-code) TE, pair-cell TE, supervised directions, and pair kNN.

**Hyper-parameter search** (24 Nov):
- Sample-vs-full rank transfer: 9 settings on a 150k sample vs full rows, Spearman 0.55.
- TPE: 29 trials on all K3 rows, lr 0.1, 1 seed.
  - Best: depth 4, colsample_bynode .45, mcw 138, λ 358.
  - +0.00057 on K3, but −0.00007 on K1/V1 (0/2).
  - **Rejected.** The K3/V2 confirmation was **not run**.
- Cost $1.92.

### 6.6 CatBoost (24 Nov)

- GPU, has_time = True, blended with the XGB in logit space.
- Screens on K3+V2:

| Variant | Blend gain over XGB |
|---|---|
| same features, lr .08 (standalone 0.83838, error corr 0.970) | +0.00002 |
| + ID categoricals (ordered CTR) | −0.00007 (overfit at 44 iterations) |
| cluster categoricals / raw 448 dims / depth 6 / depth 10 | +0.00002 … +0.00006 |
| ID categoricals, ctr complexity 1, lr .08 / .03 / **.015** / .008 | +0.00004 / +0.00010 / **+0.00018** / +0.00017 |

- 4-fold verdict: XGB + CatBoost (lr .015, ~5000 iterations, standalone ~0.8385) at weight 0.20–0.25 gives +0.00024 over the XGB champion (4/4).
- **Team interpretation:** the gain came from making CatBoost stronger, not from decorrelating it. Error correlation stayed at 0.96–0.97.
- Optuna for CatBoost was **not run**.

### 6.7 Early neural nets (23 Nov)

| Model | Setup | Result | Depth |
|---|---|---|---|
| NN v1 | residual MLP 640×3 over numerics + 448 raw dims + 14 dot/cos, entity embeddings for 22 string columns (421k-row user table), loss BCE + 0.3·BPR | tail-OOT by epoch 0.827 / 0.807 / 0.762 / 0.734; its blend scored public 0.80820 | 1 seed |
| NN v2 | lower LR, entity/block dropout, weight decay, checkpoint averaging | tail-OOT 0.82419 | 1 seed |

### 6.8 TabM-style NN (main in-house NN, 23–24 Nov)

**Architecture:**
- BatchEnsemble MLP (TabM): k = 32 members, 3×512, AdamW, lr 1e-3.
- Piecewise-linear encoding (PLE) of numerics with 32 quantile bins fitted on each fold's fit window.
- Inputs:
  - 581 numerics;
  - int64 time features (ages, d58_59);
  - an engineered block: 49 user×video dot/cos/latent crosses, norms, 24 counter rates, 25 lag diffs;
  - per-vector projections of the raw embeddings;
  - 16 low-cardinality categoricals;
  - no ID tables.
- Plain BCE, fixed 4 epochs.
- About 15 s/epoch on H100.

**Waves** [full 4-fold, 2 seeds, paired deltas]:

| Wave | Arm | Δ | Kept? |
|---|---|---|---|
| v0 vs XGB base | — | NN 0.83766 / 0.83783 / 0.83925 vs XGB 0.83008 / 0.83058 / 0.83299 on K1/V1/K3 | — |
| W2 | bins 16 → 32 | +0.00054 (4/4) | yes (0.83903) |
| W2 | k32 | +0.00028 | — |
| W2 | no raw embeddings | +0.00012 | no |
| W2 | ID embeddings | −0.00003 | no |
| W2 | pairwise loss add-on (pair03) | −0.00025 (4/4 worse) | no |
| W2 | input corruption 15% | −0.00147 | no |
| W2 | remove engineered block | **−0.00537** | (shows the block's value) |
| W3 | k 16 → 32 | +0.00034 (4/4) | yes → c4 = 0.83936 |
| W3 | dropout .25 / batch 64 / top-author flag / PLE d16 | +0.00011 / +0.00010 / +0.00003 / +0.00002 | no |
| W3 | lr 5e-4 / width 768 / EMA .999 / learned bilinear | −0.00012 / −0.00012 / −0.00024 / −0.00048 | no |
| W4 | inputs: reg / sid numerics / sid TE / eng2 / group aggregates / sid embedding blocks | +0.00012 / −0.00003 / −0.00007 / −0.00013 / −0.00020 / −0.00029 | none |

**Greedy steps on V2** (24 Nov; 2 seeds unless stated; ~$9.8 total for the day):

| Step | Arm | Result | Kept? |
|---|---|---|---|
| 0 | CIBMTR-HCT loss: all-pairs hinge main loss + BCE 0.27 | −0.00081; worse in all 6 time sextiles | no |
| 1 / 1b | WSD cooldown schedule | each seed ~+0.0004, but seed correlation 0.988 → 0.996, so the ensemble lost 0.00015–0.00018 (also at M = 4) | no |
| 2 | NCL diversity loss λ 0.5 | +0.000005 | no |
| 3 | measured fixed epoch vs oracle epoch vs snapshot averaging | fixed E4 chosen; oracle bonus +0.00005 (M = 2) | protocol |
| 4–5 | **adapter init "normal_chunk"** (one N(0,1) scale per member × feature token) | V2 +0.00023; then 4-fold +0.00025 (4/4 folds, 8/8 seed-fold pairs) | **yes → c5 = 0.83949** (below the bar, kept for consistency) |
| 4 | aux head (MSE, weight 0.27) | +0.00002 | no |
| 6 | c5 at M = 4 seeds | V2 0.84076 (+0.00019 over c4 at M = 4) | confirmed |
| 6 | tie-aware PLE edges | +0.00006; raised seed correlation | no |
| 7 | per-member independent batches | −0.00032 | no |
| 7 | k = 64 | −0.00014 | no |

**Not run** (queued or parked):
- dropout 0.25 on c5;
- target-aware PLE edges;
- PLE version B;
- nan_state indicators (built and CPU-tested);
- pairwise hinge variants pairh10 / hctfull and group-std;
- a PEPNet-style user-gating screen (~$0.3), declined.

**Config bags vs seed bags** [offline, 4-fold]:
- Mixing configs (4–20 runs) gave +0.00024 to +0.00025.
- More seeds of one config were expected to give +0.00035 at 4 runs.
- Decision: use a seed bag of one config.

**Full-train fit** (24 Nov): 8 seeds, 2583 steps (~3.44 epochs on 1.54M rows). This is the test prediction used in the blends.

**Measured facts:**
- Changes that raise seed correlation (WSD, k = 64, independent batches) improve single models but hurt seed ensembles.
- Snapshot averaging was +0.0002 at M = 2 and ≈ 0 at M = 4.

### 6.9 NN2 "PairTower" (24 Nov) [V2 only, 3 arms × 2 seeds, ~$0.8]

**Architecture:**
- User tower over feature26–39 and video tower over feature40–53.
- FvFM weights over the 49 pairs, plus 64 learned head dots.
- Rank-Gauss context MLP; feature313–622 through a 310→32 bottleneck.
- Gated pair scores.
- In-batch user↔video InfoNCE auxiliary loss with logQ correction, λ ∈ {0, 0.1, 0.3}.

**Results:**
- Solo 0.83632–0.83643, −0.0039 to −0.0040 vs c5 (2 seeds).
- Correlation with c5 0.973.
- Best equal blend 0.84001 vs the bar 0.84076 (c5 at 4 seeds).
- Best grid-weight blend 0.84067.
- InfoNCE added 0.0000 at the peak epoch.
- It overfits after epoch 2–3 (train loss 0.149 vs c5 0.159).
- No segment where it beats c5. The largest gaps are on unseen items (−0.0063) and null user vectors (−0.016).
- 4-fold run **not run**. Closed.

### 6.10 Tokenized Transformer (Layer-6 style, 23–24 Nov, ~$13)

**Architecture:** ~81 tokens per row:
- 14 embedding-vector tokens;
- 50 binned numeric-group tokens;
- 16 categorical tokens;
- a CLS token.

6 layers × d128, 8 heads, dropout 0.1, 2.57M parameters.

**Champion tf_sup** (supervised, lr 3e-4):

| Seeds | 4-fold mean |
|---|---|
| 1 | 0.83672 |
| 2 | 0.83803 |
| 4 | 0.83869 |
| 6 | **0.83888** |

- A 1/M fit gives a limit of ~0.8393.
- The 6-seed full fit is the merge leg, with blend weight 0.02–0.06. Leave-one-out costs −0.00001.

**Screens:**
- K3 only, 1–2 seeds unless stated. Seed spread ~0.0005.

| Arm | Result | Depth |
|---|---|---|
| FT-Transformer recipe | −0.00003 | full 4-fold, 1 seed |
| Contrastive SSL joint loss (Layer 6) | −0.00044 | K3, 1 seed |
| correlation-cluster tokens (corr24) | ≈ 0 | K3 |
| drop 34 drift-dead columns | ≈ 0 | K3 |
| 8 CLS readouts | +0.00017 | K3, 2 seeds |
| per-token FFN (RankMixer) | −0.00054 | K3, 2 seeds |
| dropout 0.2 | +0.00005 | K3, 2 seeds |
| BatchEnsemble token adapters (be_k = 4) | equal to one plain seed at 4× cost; cancelled at epoch 6 | K3, 1 seed |
| supervised augmentation / 8 columns per token | +0.00006 / −0.00011 | K3, 1 seed |
| remove engineered crosses | −0.0134 at epoch 2 (killed) | K3 |
| **peak LR 3e-4 → 6e-4 (sup_lr6)** | **+0.00089 (4/4)**, single-seed 4-fold 0.83760 | full 4-fold, 1 seed |
| lr 1e-3 | +0.00008 best-epoch (3/4); +0.00028 snapshot (4/4); not adopted under the pre-declared metric | full 4-fold, 1 seed |
| 6-epoch cosine | −0.00072 | K3, 1 seed |

- sup_lr6 was never seed-bagged or full-fit: **not run**.
- Residual probe: XGB on top of the transformer +0.00009 to +0.00021, vs +0.00055 for TabM v0. **Team interpretation:** the transformer's gap to TabM is variance, not missing signal.

### 6.11 Retrieval models (TabR / ModernNCA style)

**Sandbox phase** (23–24 Nov, CPU only) [sandbox 60k/150k rows, 30 iterations]:
- Champion: TabR head + engineered crosses, k = 50, BPR 0.3. Scores 0.8136 at 60k and 0.8258 at 150k (2 seeds).
- On the same 150k split, XGB scores 0.8333 and the best NN+XGB blend 0.8353.
- Not helpful in the sandbox:
  - ID embeddings;
  - kNN-as-feature (−0.004);
  - PLE bins;
  - PCA whitening;
  - raw dims as a separate view.
- A flag meant to drop ID numerics was a no-op throughout.

**Merge-contract retrain** (24 Nov) [full 4-fold, 2 seeds, fixed epoch]:
- Solo 0.83592 (V2 0.83695).
- Caruana weight 0.

**Fixes** (25 Nov):
- Changes: self-match exclusion, bank = all fit rows, TabM PLE.
- Local screen: +0.002. The GPU run on K3 + V2 (2 seeds) gave tabr2 V2 0.83932 (+0.00237).
- Its correlation with the other legs rose (to 0.98–0.986 logit corr).
- Blend gate −0.00001, weight 0.02.
- The test prediction is included in the 0.83529 submission.

**Reopen** (25 Nov) [V2, 2 seeds, ~$6.9]:

| Arm | Solo Δ | Blend weight |
|---|---|---|
| XGB-logit offset + residual retrieval | collapsed to the offset (0.83571) | — |
| past-only context + gap embedding | +0.00009 | ~0 |
| user/video collaborative-filtering contexts | +0.00006 | 0 |
| key on top-200 XGB features | −0.00011 | 0 |
| **C23 = past-only + CF contexts** | **+0.00027 (0.83959)** | 0.04 (base4), 0 (full pool) |

**CPU diagnostics** (free):
- Neighbour sets for train queries contain 49% future neighbours; valid queries contain 0%.
- Same-user neighbours: 0.03%.
- kNN correction of the 20-leg pool was negative in 12/12 settings on half 2. A +0.00083 on half 1 did not hold forward in time.

**Not run:** label-free neighbour aggregates as XGB inputs (N1, needs GPU); N2 and N3.

### 6.12 DCN-v2 (cross network)

**Sandbox** (CPU, 20 iterations):
- Deep-only MLP ≈ parallel > stacked > cross-only.
- The cross branch is worth ~0; engineered crosses are worth +0.0154.
- 150k mean 0.8257.

**On the merge contract** [full 4-fold, 2 seeds, fixed epoch]:
- DCN solo 0.83513, against c5 0.83949.
- Equal-weight blend −0.00045 (0/4).
- Weight 0.2: +0.00028 held-out (4/4), below the bar, not adopted.
- dcn2 0.83572; Caruana gave it weight 0.057; 7-leg H2 −0.00013.

**Not run:** a "DCN-T" plan (a real cross network over TabM's field embeddings). Parked, $0 spent.

### 6.13 RealMLP (pytabkit RealMLP-TD, 25 Nov, ~$2.2)

- Input surface: the XGB's 797 columns + 8 low-cardinality categoricals.

| Run | Setup | V2 | Blend (H2) |
|---|---|---|---|
| screens round 1 | 300k fit rows, 6 epochs | defaults 0.83647 (2 seeds); n_ens = 4 +0.0009 | — |
| full run 1 | n_ens 4, 8 epochs, label smoothing 0.1 | 0.83971 | +0.00001 (weight 0.02) |
| screens round 2 | 12 one-change arms at 300k rows: width, dropout, lr, embeddings, top-k inputs, raw dims, epochs, batch | none beyond noise | — |
| full run 2 | n_ens 4, no label smoothing, 24 epochs | 0.83988 (best epoch 21) | +0.00003 (weight 0.02) |
| full run 3 | run 2 + 39 out-of-block ID encodings | 0.83987 | +0.00006 (weight 0.05) |
| full refit | run 2 recipe, 1.54M rows | — | in the 0.83529 submission |

- Label smoothing compressed the logits. Pearson correlation read 0.84–0.87, while Spearman was 0.987–0.990.

### 6.14 CIBMTR-HCT 11th-place NN port (25 Nov) [V2, ~$0.2]

- Design: ODST soft-tree layer (56 trees, depth 6), pairwise hinge, aux head, SWA. Ported near-verbatim.
- Results:
  - V2 0.83659; its BCE twin 0.83646.
  - Correlation with XGB/TabM 0.976 / 0.972.
  - Caruana weight 0.
- A longer schedule was **not run**.

### 6.15 Ported external pipelines (Arsen Zakaryan's public MIT code, 25 Nov)

- His code ran unchanged except for the cutoff (V2), then was refit on all rows. ~$4–6 total.

| Model | V2 |
|---|---|
| v2 XGB d3 (lr .025, ≤3500 rounds) | 0.84063 |
| v2 LightGBM, 31 leaves, ordinal codes | 0.84077 |
| v2 TabM-mini rich | 0.84072 |
| v2 TabM-mini raw | 0.84061 |
| v2 TabM-mini top-250 features (by XGB gain) | **0.84109** |
| v1 XGB d5 / d8 | 0.84058 / 0.84042 |
| v1 CatBoost | 0.83987 |
| v1 TabM variants (ple, ple32, rawple, raw42, raw48) | 0.83991 – 0.84063 |

- On Arsen's own split (fit < Oct 27 18:00, valid 527k rows), compared with our legs:
  - his blend 0.84162 vs our Caruana 0.84129;
  - his best NN 0.84102 vs our c5 0.84032;
  - our XGB 0.84077 vs his 0.84050.

### 6.16 Blending and stacking

**Caruana** (logit space, forward selection with replacement, 60 steps) on 4 legs:
- Held-out gain over the best single leg: +0.00047 (H1) and +0.00038 (H2).
- Leave-one-leg-out: XGB −0.00044, TabM −0.00024, CatBoost −0.00003, Transformer −0.00001.
- Within V2 time slices, the gain over XGB was positive in all 4 slices.
- Weighting barely matters on V2:

  | Weighting | V2 |
  |---|---|
  | XGB + TabM 50/50 | 0.84134 |
  | equal 4 | 0.84131 |
  | Caruana | 0.84144 |

**7- and 8-leg pools** (+DCN, dcn2, TabR, transformer lr6): H2 −0.00013. Not adopted.

**Level-2 stacker** [offline CPU, 3 honest holdouts]. Δ vs Caruana:

| Arm | Δ |
|---|---|
| logistic regression on logits | ±0.00001 |
| per-leg cubic splines | −0.0001 |
| monotone LightGBM on logits | −0.0002 … −0.0003 |
| + row meta features (hour, top-author, null count, leg std, …) | −0.0005 … −0.0007 |
| LightGBM residual on the Caruana logit | +0.00000 / +0.00001 / +0.00000 |

- Closed.

**Equal weights vs Caruana on public:** equal 0.83529 vs Caruana 0.83491 / 0.83495.

### 6.17 CV-to-public gap investigation (24 Nov, CPU)

- **Adversarial validation:** no test-specific shift; see the table in §2.5.
- **Horizon decay:** same target rows, proxies fitted further back in time.

  | Horizon | Δ AUC |
  |---|---|
  | 0–12 h | 0 |
  | 12–24 h | −0.00003 |
  | 24–36 h | −0.00037 |
  | 36–48 h | −0.00065 |
  | 48–60 h | −0.00222 |

  - The team estimates this explains ~0.0005–0.0015 of the 0.0055 gap.
  - Caveat: the 48–60 h point uses the first hours of the dataset, where history features may be immature.
- **Recency weighting** (half-life 24 h / 12 h) [200k-row proxy XGB, single seed]:
  - hl24: +0.00056 (3/4) on the walk-forward folds, but −0.00014 on a test-like "FAR" fold (fit [0, 30 h), valid [54, 72 h)), with early stops at 18–45 trees. Not adopted.
  - hl12: −0.00014.
  - The full-model run was **not run**.
- **Validation user novelty:** it already matches test (94–97% new users), so it does not explain the gap.
- **AUC by horizon within K1** (TabM): flat across 6 h bands, 0.8358–0.8412.
- The team drafted a forum post asking others about the gap (scratch only). No record of it being posted.

### 6.18 Feature-engineering hunt (25 Nov, in progress at writing)

**Harness:**
- XGB depth 6, eta 0.1, fit on a random 450k of the V2 fit rows, validated on all V2 rows.
- Base 685 columns: seeds 0.83785 / 0.83798.

**Ran so far** (on an earlier 701-column base):

| Arm | Seed results | vs base |
|---|---|---|
| 60 pairwise ratio features | 0.83745 / 0.83760 | −0.0002 to −0.0004, both seeds |
| 60 ratios ranked by residual correlation | 0.83750 / 0.83777 | below base |

- Univariate probes on 26 stored-ratio columns: recovering the denominator and smoothing raised univariate AUC for some columns, e.g. f332 0.565 → 0.589 and f356 0.574 → 0.592. Others got worse.

**Defined but not run:**
- Arsen's FE block on this base;
- denominator features;
- "velocity" features;
- dropping the cyclic counter block 255–286;
- other ratio rankings;
- residual search;
- injection into the Arsen models.

### 6.19 Other diagnostic checks (CPU, free)

- **Residual probes against TabM c5:**
  - item- and author-side watcher prototypes and watch rates score up to 0.64 univariate;
  - their residual over c5 is −0.00012 to +0.00008, which is ~0.
- **Feature-semantics census** (full file):
  - lists are exactly 32 long; ints are counters, not hidden IDs.
  - feature110 / 131 / 134 / 135 (10–40 unique values, non-monotone rates) look like nominal codes. A native-categorical A/B on them was **not run**.
- **Request-context proxy check:** legal proxies of request size and position add only +0.0008 (§2.4).
- **Raw-dims claim:**
  - An early sample probe claimed raw embedding dims were worth +0.086 over geometry.
  - At full scale, raw dims were neutral for LightGBM. Dropping them helped XGB by +0.00038, and removing them from the NN gave +0.0001.

---

## 7. External public notebooks reviewed

| Author / notebook | Public | Compliance | Content |
|---|---|---|---|
| Arsen Zakaryan, "Row Independent Verified Ensemble" v1 | 0.83537 | row-local, verified | XGB d5 (0.83397 alone) / d8, CatBoost, TabM-PLE variants. Features: ordinal low-cardinality categoricals (no high-cardinality IDs), hour / minute / sin / cos, ages of 57/58/59, 14 norms, dot + cos of all 49 pairs, latent sums, counter ratios and trends, optional raw dims. Single 24 h holdout, then refit with the exact round count. |
| Arsen v2 (24 Nov) | 0.83507 | same | XGB d3, LightGBM ordinal, TabM-mini rich / raw / top-250. Equal mean (Caruana did not beat it). |
| aryadev7 "exp54" | none saved | mostly row-local | leave-one-day-out ID TE + counts; KMeans content clusters (k = 64/512); creator "debut rate"; 14 XGB + 10 CatBoost + 14 MLPs (PLE-like bins, two-tower dot, optional pairwise AUC loss); out-of-time folds. **Its clusters/debut-rate ideas were not run by the team.** |
| Kunal Aarse "fast XGB v3" | 0.83383 | row-local | hashed IDs, raw dims, matched-pair geometry, 42 cross cosines; a "deeper" set with per-dimension u·v and |u−v|; notebook never executed by its author. |
| Avik Das "Latent Tensor Geometry" | 0.81870 | rank-average blend (banned) + pre-holdout TE | LGB / XGB / DLRM; diagonal-pair geometry. |

---

## 8. Ideas recorded but never executed

These are listed only so the reader knows they are untested. They are not ranked.

**GBDT / features:**
- A time-consistency feature screen: drop features whose importance flips between early and late train.
- A native-categorical A/B on feature110 / 131 / 134 / 135.
- A feature-set bag for XGB.
- A min_child_weight sweep as specified.
- A multi-fold HPO objective.
- DART.
- Negative down-sampling.
- Content clusters and creator debut rate from aryadev7.
- Label-free neighbour aggregates as XGB inputs.
- An FFM over XGB leaves.
- Window-shift copies of training data.
- An XGB run with recency half-life 24 h.
- The remaining fe_hunt families (§6.18).

**NN:**
- Target-aware PLE edges.
- Periodic numeric embeddings.
- PLE version B.
- nan-state indicators.
- PEPNet-style user gating.
- DCN-T.
- TabICLv2.
- XGB → NN distillation.
- GBDT OOF or XGB leaf indices as NN inputs.
- DAE, SCARF/VIME pretraining on train only.
- Positive-stratified batching.
- Mixed-dimension ID embeddings.
- Seed bag and full fit of the transformer sup_lr6.
- A longer HCT-ODST schedule.
- Removal-based input selection for the in-house TabM. Our input screens only added inputs; Arsen's top-250 selection lifted his TabM-mini.

**Blending:**
- Top-author segment-specific blend weights.
- A transformer / TabR / CatBoost-leg refit set under the V2 protocol.

**Other:**
- Retrieval distillation into a row-local MLP.
- Single-leg public reads. No model has been scored alone on public in the walk-forward era.

---

## 9. Observed challenges (facts only)

### 9.1 Gap to the compliant frontier

| Point | Public |
|---|---|
| Best public (ours) | 0.83529 |
| Highest visible compliant-looking public score (24 Nov snapshot) | 0.83609 (gap 0.0008) |
| Arsen v1 public notebook | 0.83537 |

- Day-1 to day-2 movement: 0.81647 → 0.83495 (+0.018). This came from:
  - XGB replacing a capped LightGBM (+0.0104 CV);
  - correct off-diagonal embedding crosses (+0.0061 XGB / +0.0054 NN);
  - a walk-forward fold contract + Caruana blend of full-train refits.
- 24 Nov → 25 Nov movement: +0.00034. It came from importing Arsen's v1 + v2 models whole.

### 9.2 CV vs public gap

- Walk-forward CV 0.84048 → public 0.83495 (−0.0055) for the first blend.
- V2 0.84174 → public 0.83529 (−0.0065) for the best submission.
- Arsen reports holdout 0.8405 → public 0.8340.
- Day-1 LightGBM pairs dropped 0.0066–0.0073 from tail-OOT to public.
- What has been checked:
  - Adversarial validation shows no test-specific shift.
  - Validation user novelty matches test.
  - Horizon decay accounts for an estimated 0.0005–0.0015.
- The remainder is unexplained in the team's records. **Team interpretation:** the test days are harder to predict.
- The public/private split method is unknown.

### 9.3 Different learners converge on one ranking

All on the same ~797-column feature surface:

| Pair | Correlation |
|---|---|
| TabM vs XGB | rank corr 0.966–0.969 (day 1) |
| Legs on test | logit corr 0.975–0.988 |
| RealMLP vs others | Spearman 0.987–0.990 |
| TabR (fixed) | 0.98 |
| HCT-ODST | 0.976 |
| PairTower | 0.973 |

- Blend weight has gone to the strongest legs, not to the least correlated ones:
  - CatBoost, the least correlated of the first 4 legs, has leave-one-out −0.00003.
  - HCT-ODST had the lowest correlation and got weight 0.
- Five new in-house learners since 24 Nov 14:00 gained at most +0.00006 in the blend.

### 9.4 Feature surface

- On the strong XGB, every new feature block since the embedding crosses gained ≤ +0.0001. Tested blocks:
  - counter rates, lag diffs, dates, norms;
  - PCA, KMeans, bilinear, prototypes, linear score;
  - ID encodings;
  - pairwise ratios.
- PCA (+0.00010) and latent sums (+0.00027) are the only kept feature additions after the crosses.
- ID-based signals do not transfer, because 93–97% of evaluation users are new.
- Entity-level memory is near empty: 0.5–0.7% of V2 rows have a previously seen user or video vector.
- The deep numeric region has ~22 effective dimensions.
- The largest known signal in the data (request context, about +0.05) is banned.

### 9.5 Effect size vs noise

- Most single-change effects since 24 Nov are 0.00001–0.0003.
- The measured seed noise is of similar size: TabM 2-seed V2 0.84006–0.84071 across pairs; transformer ~0.0005.
- One-fold HPO gains did not transfer to other folds (+0.00057 → −0.00007).

### 9.6 Process and resource constraints

- 5 public submissions per day; the first day used 3 of 5 slots on submissions that regressed.
- A compute rule: at most 1 GPU job and 1 CPU job at a time (relaxed per workspace later).
- Free-credit GPU accounts. Several workspaces hit spend limits mid-run on day 1.
- Per-path dollar caps, e.g. the transformer at $15.
- Full refits needed explicit approval and were blocked for part of 24 Nov.
- The submission CSV must be built from full-train refits of each leg.
- Time lost to process, per the team's records:
  - ~7 h of a kernel misread as running;
  - an invalid CV harness until 23 Nov 15:53;
  - the blend path unowned for ~17 h;
  - Arsen v2 read 13.5 h after release.

---

## 10. Open questions in the team's records

1. What does the remaining ~0.004 of the CV-to-public gap consist of? Is the public/private split random or by time?
2. Are the top teams' compliant scores above 0.836? They are not observable.
3. Is there any legal row-local signal outside the current ~797-column surface? The candidates checked so far gave ≤ +0.0001.
4. Does removal-based input selection (top-k by gain) help the in-house NN, as it did for Arsen's TabM-mini? Not tested.
5. Would larger or differently built GBDT ensembles (more seeds, forest variants, LightGBM with ordinal codes) close the remaining gap? Only Arsen's versions were measured.

---

## 11. Primary external references

- Arsen notebook: https://www.kaggle.com/code/arsen123/sharechat-row-independent-verified-ensemble
- Layer 6, RecSys 2023 1st: https://www.cs.toronto.edu/~mvolkovs/Recsys_2023.pdf
- Upstage, RecSys 2023 9th: https://arxiv.org/abs/2310.03778
- ShareChat FIRE'23: https://arxiv.org/abs/2312.01760
- RecSys 2024 future-info ablation: https://arxiv.org/abs/2409.20483
- TabM: https://github.com/yandex-research/tabm · PLE: https://github.com/yandex-research/rtdl-num-embeddings
- TabReD: https://arxiv.org/abs/2406.19380 · TabArena: https://arxiv.org/abs/2506.16791
- RealMLP / pytabkit: https://github.com/dholzmueller/pytabkit

---

## 12. Since 12:00 IST (LOG #142–#171, 12:20–19:00)

Same conventions as §0. All scores are V2 (fit [0, 1.15M), valid [1.15M, N)) unless marked public.

### 12.1 Neighbour features (tabr path → N1 / N1b)

- **N1** (#142): 124 label-free neighbour aggregates (user-emb and video-emb PCA32 spaces, k = 10 / 100, bank = fit rows, ±4 h excluded) added to the sid XGB.
  - Solo 0.84073 vs control 0.84100 (−0.00027, both seeds). Blend: Caruana pool +0.000067 (w 0.19); equal mean +0.000027.
  - Its solo deficit grows with horizon: −0.00004 at 0–2 h → −0.00042 at 9–14 h. Cause: fit rows saw 54% *future* neighbours.
  - Gate / prune fixes (#149) raised solo (to 0.84097) but lowered the blend gain; the original N1 stayed the pick.
  - Full fit done (#157, test csv sha256 49b25749180c). Pseudo-horizon check (bank aged 12 / 24 / 36 h): equal-mean gain flat at +0.000045–0.000049, so N1 is safe in blends.
- **Retrieval label channels closed** (#152): item TE, trend, affinity all ≤ 0 over XGB; video neighbours are 81% the same item. Retrieval research closed.
- **N1b arm A** (#169): same 124 columns, but training rows see only bank rows older than t − 4 h (the serving rule), plus NaN-aware means.
  - Solo **0.84116 vs 0.84100** (+0.00016), ahead in 7 of 8 blocks, largest gains in late blocks (+0.00043 / +0.00048).
  - Equal mean (sub19 − tabr2 + arm A): +0.000066, 8 / 8 blocks. The first neighbour model to beat plain XGB alone.
  - Fails one pass-table check: the (neighbour − own) fit-vs-valid shift is −0.014..−0.030 SD (training neighbours fresher). Arm B (lags 4–72 h) targets this; A vs B and the full fit were pending at 19:00.

### 12.2 XGB-surface variants (all closed)

| Variant | Solo | Blend | Entry |
|---|---|---|---|
| Counter stress (feature255–286 ×12) | −0.00006 | n/a | #144 |
| fe_hunt ratios + recovered denominators (767 cols) | 0.84033 vs own control 0.84020 (+0.00014) | +0.00001 | #146 |
| Monotone constraints (29 features) | 0.84087 vs 0.84100 | 0 (weight 0) | #147 |
| LR-logit offset (`base_margin`) | 0.83906 vs 0.84100 (−0.00194) | +0.000016 (w .02) | #151 |

The offset / residual ledger (#153): five attempts since 24 Nov; the only positive (+0.00009) used an offset from a strong model built on different inputs.

### 12.3 Deep-research ideas 1–7 (timescreen, #165, #171)

- **Idea 1, time-consistency screen:** no block flagged; late vs in-window edge ratio 0.87–1.33. Signal does not decay inside train.
- **Idea 2, early-vs-late adversarial screen:** 8 blocks at AUC ≥ 0.75 (cyclic counters 255–286, deep blocks 434–475, 504–531, 588–622), 137 columns.
- **Ideas 3–5 + DART, full size on Modal (chow, xgboost 2.1.4):**

  | Leg | Recipe | Seeds | Leg V2 (prob mean) |
  |---|---|---|---|
  | drift_pruned (3) | fe_new 767 − 137 drift cols = 630 | .84048 .84042 .84054 .84043 | 0.84089 |
  | bagcs (5a) | pruned + colsample .6 / subsample .8 | .84051 .84025 .84043 .84063 .84047 | 0.84097 |
  | negds (5b) | pruned, all positives + 40% negatives, recalibrated | .84039 .84041 .84039 .84055 .84033 | 0.84100 |
  | **stablecore (4)** | 685 base − drift cols = 548, mcw 80, colsample .5, forest 3 | **.84109 .84098 .84110** | **0.84121** (best XGB leg) |
  | dart | pruned, DART | .83956 | 0.83956 |

  Stable-core one-change arms (mcw 160 + colsample .4; forest 5; all 630 cols): 0.84093 / 0.84097 / 0.84094. Not adopted.
  **Caveat:** these legs' test predictions come from the model fit on [0, 1.15M), not a full refit.
- **Idea 6, extra Arsen seeds** (krishna): minitop250 s202 0.84130 / s303 0.84099 (his s101 0.84109); mini101, d3_101, corrected_cat seeds done. Stopped on cost before the rest.
- **Idea 7, grid denoising:** dead (0 of 584 numerics on a non-integer grid).
- **XGB `rank:pairwise`** (#167, #168; tested at Siddhant's request after an external suggestion): first run constant (AUC 0.5, 1 round; likely `lambdarank_normalization` on a 1.15M-row single group). Fixed run 0.83646 vs 0.84048 (−0.0040), best round 16. Blend: −0.000008 at equal weight; no weight helps on h2. Dead.

### 12.4 Blends and submissions

| File | What | V2 | Public |
|---|---|---|---|
| 1_all_eq (sub19) | equal mean of 19 full-fit models | 0.84174 | **0.83529** (best) |
| K1_class_n1 | GBDT / NN 50/50, tabr2 → N1 | 0.84180 | 0.83526 |
| H_ours50_arsen50 | ours 6 / Arsen 13, 50/50 | 0.84177 | 0.83527 |
| H2_ours50_arsen50_tabr2 | H + tabr2 | 0.84173 | 0.83526 |
| B6 (not submitted) | sub19 − tabr2 − our xgb + 4 new XGB legs, 21 legs | 0.84183 | — |
| TS_A_drift_robust_22 (not submitted, sha256 8265e6ce3a37) | B6 + dart, 22 legs | 0.84184 (+0.00010 vs sub19) | — |

- All seven fixed-weight files of the same 19 models sit at public 0.83525–0.83529: weighting is exhausted on that model set.
- tabr2 stays dropped (−0.00001 public, −0.00004 V2; Siddhant 17:35).
- Siddhant (17:30): the last 2 submissions of the competition are held until N1b and ideas 1–7 are done; then two fixed-rule files are built from full-fit models, no TabR. Only Siddhant submits.

### 12.5 Rule and process changes since 12:00

- Caruana / fitted weights banned for files (Siddhant 16:10); fixed-rule blends only.
- Agents never submit (Siddhant 15:55).
- "One GPU job at a time" lifted (Siddhant 16:50); 17:30: chow only, ≤ 3 L4 at a time, keep ≥ $10; bruno out of credit; krishna reserved for N1b.
- Proposed (not yet confirmed by Siddhant at 19:00): V2 results for anything going into the final two files by 21:30 IST.

### 12.6 §8 items now executed

Time-consistency screen, DART, negative down-sampling, label-free neighbour aggregates (N1 / N1b), the min_child_weight direction (stable-core). Still not run: XGB with recency half-life 24 h at full size, content clusters / creator debut rate, FFM over leaves, the NN items.

### 12.7 Corrections to §0–§11

- **Entity novelty (§2.3):** the exact-hash of rounded vectors was wrong. By ID code, the share of V2 rows whose entity was seen in the fit window is: item (feature18) 89%, author (feature23) 95%, user (feature5) 5.6%. Items average 20.5 rows; the top author is 44% of rows.
- **Request siblings:** a repeated user vector always has the same timestamp (it is a request sibling); video repeats sit within 4 h. Neighbour features therefore exclude ±4 h, and N1b uses past-only (t − 4 h).
- **§9.3 "five learners ≤ +0.00006":** N1b arm A is the first exception (+0.000066 equal mean, and a solo gain).
- **§9.4 "every block ≤ +0.0001":** drift-pruning (+0.00015) and the stable-core recipe (+0.0002 over sid XGB as legs) are exceptions; both remove or regularise inputs rather than add them.
