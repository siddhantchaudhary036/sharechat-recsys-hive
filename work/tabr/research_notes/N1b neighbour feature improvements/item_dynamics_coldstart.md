# Item temporal dynamics and content-similarity cold-start features for N1b

Researcher notes (Claude Code subagent, 2026-11-25). Scope: industrial and competition evidence on (a) item popularity dynamics features (velocity, momentum, counter growth, freshness, time since first seen) and (b) similarity-borrowed statistics for cold or new items, and how each can be built for our setup: row-independent, from TRAIN rows only, surviving a 0-78 h test horizon.

Local sources are cited by file path (copies under `research/sources/`, curated 2026-11-23). PDFs fetched in this session were text-extracted with pdftotext. Numbers marked "secondhand" come from a search summary or blog and were not checked against the original table.

## Q1. Industrial item-dynamics features and freshness mechanisms (Monolith, Kuaishou, TikTok, YouTube, Pinterest, Facebook, Twitter): what moved AUC/NE, and by how much?

### Takeaway
The industrial papers measure freshness mostly through how often the model is retrained or synced. They give few ablations of item-dynamics features themselves. The numbers that do exist are:
- Facebook: historical (counter-type) features dominate, and daily retraining instead of weekly is worth about 1% NE.
- Monolith: a 30-min sync instead of 5-hour sync is worth +0.14 AUC points on Criteo.
- YouTube: an "example age" feature fixes the model's bias towards older items.

None of them isolates a "velocity" feature with a number. For us, a static model facing a 0-78 h horizon, the lesson is to feed staleness explicitly and to extrapolate.

### Cited Findings
- **Facebook: historical features dominate.**
  - Features split into "contextual" (device, page) and "historical" (e.g. "the click through rate of the ad in last week", "cumulative number of clicks on an ad").
  - The top 10 features by importance are all historical. Only 2 contextual features are in the top 20, although historical features are about 75% of all features. — [He et al. 2014, Practical Lessons from Predicting Clicks on Ads at Facebook (local copy)](file:///~/Downloads/ML-Competitions/sharechat-recsys/research/sources/04-kaggle-ctr/_background/papers/he2014-facebook-gbdt-lr-practical-lessons.txt)
- **Facebook: data freshness.**
  - Train on one day, test on the next six: prediction accuracy degrades as the delay grows.
  - "NE can be reduced by approximately 1% by going from training weekly to training daily."
  - Freshness, learning rate and sampling improve the model "slightly, though much less than adding a high-value feature". — [He et al. 2014 (local copy)](file:///~/Downloads/ML-Competitions/sharechat-recsys/research/sources/04-kaggle-ctr/_background/papers/he2014-facebook-gbdt-lr-practical-lessons.txt)
- **ByteDance Monolith: sync interval** (DeepFM on Criteo, 5 days batch then streaming), Table 2, average AUC:

  | Sync interval | Online training | Batch training |
  |---|---|---|
  | 5 hr | 79.66 ± 0.020 | 79.42 ± 0.026 |
  | 1 hr | 79.78 ± 0.005 | 79.44 ± 0.030 |
  | 30 min | 79.80 ± 0.008 | 79.43 ± 0.025 |

  The paper concludes "higher parameter synchronization frequency is always conducive to improving online serving AUC". — [Monolith, arXiv 2209.07663](https://arxiv.org/pdf/2209.07663)
- **Monolith: live A/B on an Ads model.** Table 3 reports an "AUC Improvement %" of online over batch training of 14.4-18.1% per day. The metric definition is not clear from the extracted text: it is probably a relative improvement, not absolute AUC points. Treat as unverified. — [Monolith, arXiv 2209.07663](https://arxiv.org/pdf/2209.07663)
- **Monolith: ID admission and expiry.**
  - IDs are admitted to the embedding table only after an occurrence-count threshold, plus a probabilistic filter.
  - IDs "expire after being inactive for a predefined period", tunable per table.
  - Sparse embeddings sync at minute level; dense parameters sync daily "with no conspicuous loss". — [Monolith, arXiv 2209.07663](https://arxiv.org/pdf/2209.07663)
- **YouTube DNN (Covington et al., RecSys 2016): example age.**
  - The age of the training example is fed as a feature during training and set to zero (or slightly negative) at serving.
  - Purpose: capture how video popularity spikes after upload, and remove the model's bias towards the past. — [DEV Community overview](https://dev.to/yufenlin/an-overview-of-deep-neural-networks-for-youtube-recommendations-g77); [Morning Paper summary](https://blog.acolyer.org/2016/09/19/deep-neural-networks-for-youtube-recommendations/)
  - Secondhand figure: holdout MAP rose from about 6% (watches only) to about 10% (watches + searches + example age) to about 11% (all features). This was not checked against the paper. Sources also disagree on whether the feature sits in candidate generation or ranking. — [charleslow notebook](https://charleslow.github.io/notebook/book/papers/covington_2016.html)
- **Kuaishou Moment&Cross (live-streaming).** Moved from a 5-minute feedback window to "real-time 30s report" to track CTR trends. Known from a search snippet only; no AUC delta captured. — [Moment&Cross, arXiv 2408.05709](https://arxiv.org/html/2408.05709v1)
- **Twitter, NVIDIA's RecSys 2020 winning solution: time-series features.**
  - Number of engagements of the engaging user in the last 5, 60, 240, 480 and 1440 minutes.
  - "Time past since" the user last posted or interacted.
  - Their features were mostly target encoding, count encoding and "Lag (variable differences in time)" features. No per-feature gain is given in the text. — [NVIDIA RecSys 2020 1st place (local copy)](file:///~/Downloads/ML-Competitions/sharechat-recsys/research/sources/03-recsys-challenges/2020-twitter/papers/1st-nvidia-gpu-accelerated-fe-training.txt)

### Inferences
- **Counters are the high-value family, and the host already supplies them.** Facebook's ranking ("historical counters >> contextual") matches our finding that the host counters already cover item and author target encoding. A gain is more likely from the change in a counter over time than from yet another level-type aggregate.
- **The freshness lesson is "staleness costs AUC".** Monolith: 5 h to 30 min staleness = +0.14 AUC points on Criteo. Facebook: about 1% NE per week of staleness. Our test rows are 0-78 h after the end of train, so any item statistic frozen at train end is stale by a variable amount.
- **Feed the staleness explicitly**, as YouTube's example age does: give "hours between this row and the item's last train observation". Velocity features then let the trees extrapolate how far the item's state has moved.
- **No industrial paper found reports an isolated AUC gain for a "velocity/momentum of item counters" feature.** The evidence for velocity is indirect: competitions (Q3) and popularity-drift papers (Q2/Q3).

### Gaps
- Kuaishou TWIN and KuaiFormer were not examined. Both are user-sequence models, not item-dynamics papers. No Kuaishou or Douyin paper with an ablation of item-dynamics features was found.
- Pinterest and Twitter/X production "real-time engagement aggregates" were not reached in the tool budget. No numbers.
- The YouTube MAP figures are secondhand. The original paper's Figure/Table was not checked.
- Monolith Table 3: the meaning of "AUC Improvement %" is unclear in the extracted text.

## Q2. Cold-start via content similarity: DropoutNet, MetaEmb, MWUF, GME, GIFT, Heater/CLCRec. What gains, and how are similar-item statistics computed?

### Takeaway
The strongest directly relevant evidence is GIFT (Alibaba, cold-start short video). It transfers historical statistics (PV, IPV, CTR, stay time) from the top-20 warm neighbours, found by cosine similarity of multimodal embeddings or by shared author or product:
- AUC +0.0102 over DIN.
- Removing the transferred statistics alone costs 1.27% RelaImpr.
- Online CTR +6.82%.

GME shows that plain neighbour averaging gives about 1/5 of the gain of a learned, attention-weighted aggregation.

### Cited Findings
- **GIFT (Taobao cold-start video CTR): set-up and neighbours.**
  - "Cold" = video released ≤ 3 days. "Warm" = released more than 3 days ago, so it has enough behaviour logs.
  - Physical linkages: same author, or the same product. 1-, 2- and 3-hop.
  - Semantic linkages: top-k cosine similarity in a multimodal embedding space (title plus cover image).
  - 20 neighbours each: physical neighbours sampled by ascending time interval to the target, semantic neighbours by descending cosine similarity. The paper says increasing 20 further gave no improvement.
  - Transferred features: ID embeddings plus statistics such as `pv_cnt_15d`, `ipv_cnt_15d`, CTR and average stay time. Statistics are recomputed periodically.
  - The graph for each cold video is pre-sampled and stored for real-time inference. — [GIFT, arXiv 2202.11525](https://arxiv.org/pdf/2202.11525v2)
- **GIFT: offline AUC** (Taobao, Table 2):

  | Model | AUC |
  |---|---|
  | GBDT | 0.7377 |
  | DIN (base) | 0.7568 |
  | DropoutNet | 0.7573 |
  | ACCM | 0.7550 |
  | GIFT | 0.7670 (RelaImpr +3.97%) |
  | GIFT1 | 0.7693 |

  — [GIFT, arXiv 2202.11525](https://arxiv.org/pdf/2202.11525v2)
- **GIFT: ablation.**
  - Removing transferred representations, R(-): -2.63% RelaImpr.
  - Removing transferred statistics, S(-): -1.27% RelaImpr, i.e. "historical statistics of the warmed-up" neighbours help on their own.
  - Online A/B on the Taobao homepage, 20% of traffic, 7 days: CTR 4.180% to 4.465% (+6.82%). — [GIFT, arXiv 2202.11525](https://arxiv.org/pdf/2202.11525v2)
- **GME (Alibaba, SIGIR 2021): how neighbours are found.**
  - Build an index from attribute value to the old ad IDs.
  - For a new ad, retrieve the old ads that share any attribute (category, brand, title).
  - Score each by the number of shared attributes and keep the top-k (k = 10, ties broken randomly).
  - Aggregate with graph attention (GAT) rather than a plain average. — [GME, arXiv 2105.08909](https://arxiv.org/pdf/2105.08909)
- **GME: cold-start AUC** with a DNN prediction model (Table 4):

  | Embedding model | ML-1M | Taobao | News Feed |
  |---|---|---|---|
  | RndEmb | 0.7107 | 0.6289 | 0.7350 |
  | MetaEmb | 0.7144 | 0.6291 | 0.7362 |
  | NgbEmb (plain neighbour average) | 0.7131 | 0.6294 | 0.7356 |
  | GME-P | 0.7146 | 0.6295 | 0.7358 |
  | GME-G | 0.7217 | 0.6323 | 0.7371 |
  | GME-A (attention over neighbour attributes) | 0.7232 | 0.6336 | 0.7389 |

  — [GME, arXiv 2105.08909](https://arxiv.org/pdf/2105.08909)
- **MetaEmb (Pan et al., SIGIR 2019).** Generates the initial ID embedding of a new ad from its attributes, so it adapts fast after a few examples. Secondhand: AUC +0.73% in the cold-start phase on KDD Cup 2012 search ads, and LogLoss reduction of over 15% in the cold-start phase for some base models. — [Warm Up Cold-start Advertisements, arXiv 1904.11547](https://arxiv.org/pdf/1904.11547) (numbers via search summary, not verified against the table)
- **MWUF (Tencent, SIGIR 2021).**
  - Meta Shifting Network: represents a cold item by the mean of its interacted users' embeddings, to reduce noise from outlier clicks.
  - Meta Scaling Network: maps item features to a scaling of the cold ID embedding.
  - DropoutNet likewise "exploits the average representations of interacted items/users".
  - Per-dataset AUC tables (cold, warm-a/b/c) are in the local copy; not extracted here. — [MWUF (local copy)](file:///~/Downloads/ML-Competitions/sharechat-recsys/research/sources/02-short-video/wbdc2021/papers/MWUF_warm-up-cold-item-embeddings_2105.04790.txt)
- **WeChat Big Data Challenge 2021, rank 1.**
  - Cold-start videos (first seen that day) were 19.17% of offline validation rows and 17.20% online. Cold users were only about 1-4%.
  - The official 512-d multimodal feed embedding covered every video and "largely removes item cold start".
  - Models with a frozen FeedID embedding initialised from the content embedding were better on cold videos and were kept as ensemble members. — [chenghuige write-up (local)](file:///~/Downloads/ML-Competitions/sharechat-recsys/research/sources/02-short-video/wbdc2021/writeups/01-chenghuige-pikachu2.md)

### Inferences
- **Our situation maps to GIFT.** About 11% of validation rows have unseen items; authors recur at 95%; 14 precomputed 32-d video embeddings play the role of GIFT's multimodal space. The transferable "statistics" for us are:
  - the warm neighbours' counter levels and, more usefully, their counter growth rates;
  - label-free means of past-viewer embeddings (MWUF and DropoutNet style);
  - possibly the neighbours' label rate, though our item TE already measured ≤ 0 over XGB.
- **Physical linkage = same author.** For authors this is nearly free: 95% recur. GIFT orders physical neighbours by time proximity, so use the most recent warm items of the same author.
- **Plain averaging is weak.** In GME, NgbEmb gives about +0.002 to +0.0024 AUC on ML-1M versus about +0.0125 for GME-A. For a GBDT, the substitute for attention is to give the trees, besides the weighted mean, the max similarity, the similarity-weighted mean, the neighbour count above a threshold, and the neighbour-level dispersion. The trees can then gate on neighbour quality.
- **Restrict neighbours to warm items** (GIFT: older than 3 days; for us, items with at least N train rows), so the borrowed statistics are not themselves noisy.

### Gaps
- Heater and CLCRec were not examined. They are embedding-alignment methods for collaborative filtering, with less direct relevance to GBDT feature transfer. No numbers collected.
- The cold-start papers report AUC on cold items mostly. None reports the effect on a mixed population where about 89% of rows are warm, which is our case. The gain on overall AUC will be diluted to about 11% of rows.
- GIFT's exact ablation row-to-value mapping is partly garbled in the extracted table. Only the two RelaImpr drops quoted in the text (R(-) -2.63%, S(-) -1.27%) are reliable.

## Q3. RecSys Challenge / KDD Cup / Kaggle temporal-counter feature engineering: deltas, ratios to past windows, velocity, time-since, next/previous events (which are leakage), with numbers

### Takeaway
Winners consistently used:
- past-window counts at several horizons;
- time since the previous event;
- trend ratios between consecutive periods, e.g. +0.0007 private AUC on TalkingData from a day-over-day ratio;
- local (recent-stage) popularity extrapolated linearly, which beat last-stage popularity on fast-drifting short-video data (Kwai).

The biggest TalkingData features (next-click delta, clicks in the next 1 h / 6 h) are future-looking and would be leakage under our rules.

### Cited Findings
- **TalkingData 2018, 1st place (AUC metric).**
  - For each of 31 subsets of the categorical columns: clicks in the next 1 h and 6 h, time delta to the next and from the previous click, and a past-only expanding target rate.
  - These gave a single LGB 0.9808 public. All were computed over train plus test rows. — [flowlight & komaki write-up (local)](file:///~/Downloads/ML-Competitions/sharechat-recsys/research/sources/04-kaggle-ctr/talkingdata-2018/writeups/01-flowlight-komaki.md) (original: kaggle.com/c/talkingdata-adtracking-fraud-detection/discussion/56475)
- **TalkingData 2018, 2nd place.**
  - Features: count, cumcount (running count within a group), time delta to next/previous click, unique-count.
  - "Sliding-window features did not help." — [PPP write-up (local)](file:///~/Downloads/ML-Competitions/sharechat-recsys/research/sources/04-kaggle-ctr/talkingdata-2018/writeups/02-PPP.md)
- **TalkingData 2018, 28th place: trend feature.**
  - Ratio of downloads on day d-1 to day d-2, for ip-app-os-device, ip-os-device and app.
  - Private AUC 0.9821 to about 0.9828 (+0.0007), but public -0.0001, so it was not submitted.
  - Leave-one-period-out target encoding beat past-only expanding encoding.
  - Count ratios such as ip-app-os-device count / ip-os-device count added about +0.0001 each. — [28th place write-up (local)](file:///~/Downloads/ML-Competitions/sharechat-recsys/research/sources/04-kaggle-ctr/talkingdata-2018/writeups/28-target-encoding-and-trend.md)
- **RecSys 2020 (Twitter), NVIDIA 1st place.** Engagement counts over the last 5, 60, 240, 480 and 1440 minutes, plus time since last action. Lag (time-difference) features were one of their three main families. — [NVIDIA 2020 paper (local)](file:///~/Downloads/ML-Competitions/sharechat-recsys/research/sources/03-recsys-challenges/2020-twitter/papers/1st-nvidia-gpu-accelerated-fe-training.txt)
- **PDA (SIGIR 2021): popularity drift.**
  - Popularity is defined locally per time stage: m_i^t = D_i^t / Σ_j D_j^t.
  - Future popularity is predicted by linear extrapolation: m̃_i = m_i^T + α(m_i^T − m_i^{T−1}).
  - Extrapolation (b) beat last-stage popularity (a) on Kwai (short video) and Tencent. They were about equal on Douban, attributed to its longer time span.
  - Using global (cumulative) popularity (PD-G) was "far worse" than local popularity.
  - Kwai recall@20: PDA(b) 0.0288 vs BPRMF(t)-pop 0.0188.
  - Popularity drift, measured by JS divergence between stages, grows with the time gap in all three datasets. — [PDA, arXiv 2105.06067](https://ar5iv.labs.arxiv.org/html/2105.06067)
- **TIDE (Popularity Bias Is Not Always Evil).**
  - Time-aware popularity, called "conformity": c_i^t = β_i Σ exp(−|t − t_l|/τ) over past interactions only.
  - Recall@20 on Amazon-CDs: TIDE 0.0238 vs PDA 0.0193 vs MF 0.0130.
  - TIDE is worse than PDA on Ciao NDCG (-6.13%).
  - No ablation of decayed versus raw cumulative popularity. — [TIDE, arXiv 2109.07946](https://ar5iv.labs.arxiv.org/html/2109.07946)
- **H&M 2022, 1st place.**
  - Candidates were weighted to recently popular items because "fashion changing fast".
  - Last-week, last-month and last-season features were built for active users; cumulative features for inactive ones.
  - No per-feature gains given. — [H&M top-1 summary (secondary)](https://goldandrabbit.github.io/2022/05/15/H&M%20Recommendation%20Competition%20Top1%20%E6%96%B9%E6%A1%88)

### Inferences
- **Leakage classification under our rules.**
  - Leakage: "next click delta", "count in next 1 h/6 h", and any cumcount or count that includes later rows of the same entity. This also covers computing such features over train plus test as TalkingData did: banned here as "counts over test rows".
  - Allowed: previous-event deltas, past-window counts, trend ratios and decayed counts, when computed from train rows only and anchored at or before the row's time.
- **The 2nd-place "sliding windows did not help" and our "label trend ≤ 0" are consistent.** Once in-row host counters exist, extra window counts of the same quantity are redundant. The trend that survives is in the host counters themselves (growth), which we already see as informative (univariate AUC 0.54-0.56 flipped).
- **PDA's extrapolation result is the closest published analogue to "use counter growth to predict the item's present state".** It wins on Kwai short-video data, where drift is fastest.

### Gaps
- Otto, Outbrain, Avazu/Criteo, Riiid and RecSys 2023 ShareChat write-ups were not mined for time-delta numbers within the tool budget. The local RecSys 2023 papers (Layer6, Upstage, AINVEST, UMONS) contain no temporal-counter feature engineering found by grep.
- Riiid's "lag time / time since last interaction" importance is widely reported but was not verified here.

## Q4. Which can be built row-independently from TRAIN rows only and survive a 0-78 h horizon? (ranked list for N1b)

### Takeaway
The best-supported additions are:
- velocity-normalised counter growth, with explicit staleness (hours since the item's anchor observation);
- GIFT-style transfer of warm neighbours' growth and statistics for unseen items, found by cosine top-k in the video-embedding space plus same-author recency;
- PDA-style extrapolation.

Each must be built so that training rows see the same anchor-gap distribution as test rows (0-78 h). Otherwise the median 0.18 h repeat gap in train makes the features far "fresher" in training than at test.

### Cited Findings
- Staleness of item and parameter state costs AUC or NE in production: Facebook about 1% NE weekly versus daily; Monolith 79.66 to 79.80 AUC for 5 h versus 30 min sync. — [He et al. 2014 (local)](file:///~/Downloads/ML-Competitions/sharechat-recsys/research/sources/04-kaggle-ctr/_background/papers/he2014-facebook-gbdt-lr-practical-lessons.txt); [Monolith](https://arxiv.org/pdf/2209.07663)
- YouTube conditions the model on example age in training and sets it to a fixed value at serving, so the model learns the age-dependence explicitly. — [Morning Paper summary](https://blog.acolyer.org/2016/09/19/deep-neural-networks-for-youtube-recommendations/)
- Local-period popularity with linear extrapolation beats both cumulative and last-period popularity on fast-drifting short-video data. — [PDA](https://ar5iv.labs.arxiv.org/html/2105.06067)
- Transferring warm neighbours' statistics (pv/ipv/CTR, 15-day windows) to cold videos via top-20 cosine or same-author neighbours: +0.0102 AUC overall, and -1.27% RelaImpr when the statistics are removed. — [GIFT](https://arxiv.org/pdf/2202.11525v2)
- Attention-weighted neighbour aggregation beats a plain neighbour average by about 5x in AUC gain on ML-1M (GME-A +0.0125 vs NgbEmb +0.0024 over RndEmb). — [GME](https://arxiv.org/pdf/2105.08909)
- Day-over-day trend ratio: +0.0007 private AUC on TalkingData. — [28th place (local)](file:///~/Downloads/ML-Competitions/sharechat-recsys/research/sources/04-kaggle-ctr/talkingdata-2018/writeups/28-target-encoding-and-trend.md)

### Inferences
Ranked list of concrete N1b additions. Ranking is by evidence strength times fit to our data; the expected gain is my judgement, not a measured number.

1. **Counter velocity with explicit staleness.** Evidence: PDA, Facebook, Monolith, YouTube, TalkingData trend.
   - Velocity: for each time-varying host counter c, velocity = (c_row − c_anchor) / (t_row − t_anchor).
   - Relative growth: log1p(c_row) − log1p(c_anchor).
   - Staleness: Δt = t_row − t_anchor, fed as its own feature (the example-age analogue).
   - Anchor = the item's latest train row strictly before t_row. At test this is the item's last train row, so Δt is up to 78 h or more.
   - Row-independence: only the row's own in-row counter and train-only statistics are used.
   - Critical: draw the training anchors with a gap matched to the test Δt distribution. Use rows at least Δ earlier, with Δ sampled from 0-78 h, or compute the features at several fixed lags. Otherwise trees learn a "0.18 h growth" semantics that does not hold at test.
2. **Extrapolated present state.** Evidence: PDA (Eq. 8). ĉ = c_anchor + v_anchor·Δt, where v_anchor is the item's velocity measured inside train before the anchor. Also the residual c_row − ĉ: the counter's surprise relative to trend. The residual is the momentum or acceleration signal and is not redundant with the level.
3. **Time since first seen and time since last seen in train.** Evidence: YouTube example age; GIFT's ≤ 3 day "cold" definition; Monolith expiry.
   - t_row − t_first_train(item) and t_row − t_last_train(item).
   - Add a censoring flag "first seen in the first hours of train", because item age is left-censored at the train start.
   - Same for the author.
   - Fully train-only and row-independent; at test it simply grows with the horizon. The training-time distribution mismatch needs the same lag matching as item 1.
4. **GIFT-style borrowed dynamics for unseen items** (about 11% of validation rows).
   - kNN (cosine, k ≈ 10-20) over warm train items (≥ N train rows) in each of the 14 video-embedding spaces, or a concatenation.
   - Transfer the neighbours' counter velocities, relative growth, mean counters and mean past-viewer embedding.
   - Also emit max similarity, the similarity-weighted mean, and the dispersion, so trees can gate (GME's lesson that plain averaging is weak).
   - Physical linkage fallback: the same author's most recent warm items (GIFT orders physical neighbours by time proximity), using author-level velocity.
   - Leakage control: neighbours are taken only from train rows before the row's time. At test, from all of train.
5. **Mean past-viewer embedding of the item** (MWUF meta-shifting, DropoutNet).
   - Label-free; train rows only; the item's past rows only.
   - Plus cosine(current-user embedding, item's mean past-viewer embedding).
   - This extends our already-positive "label-free neighbour means" line.
6. **Trend ratio of item exposure** (TalkingData 28th, PDA local popularity).
   - Train-row counts of the item in the last w hours before the anchor divided by the previous w hours (w = 6 h or 12 h).
   - Label-free exposure counts only.
   - Expected weak: the 2nd-place team found sliding windows unhelpful, and our label-trend features were ≤ 0. Lower priority.
7. **Exclude**:
   - any next-event or future-window feature (TalkingData 1st place's next-click and next-1 h/6 h counts);
   - counts that include test rows;
   - label-based trend on item or author (already measured ≤ 0).

### Gaps
- No published source quantifies the train-versus-serve gap mismatch for growth features when the serving horizon (0-78 h) is much longer than the training repeat gap (0.18 h). The lag-matching recommendation is my inference and needs a V2 test.
- Whether the host's in-row counters keep updating in the test period, so that c_row at test reflects post-train growth, is a dataset fact to confirm in our EDA. It was not researched here. If the test counters are frozen or snapshot at serving, items 1-2 change meaning.
- No source reports these features' value on top of a GBDT that already has strong host counters. Expected gains are likely small, around +0.0003 to +0.001 on V2, by analogy with TalkingData's +0.0007 trend feature. This is a judgement, not a measurement.
