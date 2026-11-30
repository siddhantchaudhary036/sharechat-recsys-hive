# Similar competitions review

Date: 2026-11-23. Deadline: 2026-11-25 23:59 IST.
Scope: research only. Nothing was trained, submitted or posted for this note.
Inputs:
- 8 web and repo sweeps.
- 12 candidate checks, each with a skeptic pass.
- 2 follow-up checks: one on our own train data, one on the live leaderboard.

Everything below is an option with its evidence, not an assignment. Every `[key]` is a link; the targets are defined at the bottom of the file.

**Ask:** we are at 0.81647 public, while 39 teams score 0.868-0.919. What explains the gap, and which compliant ideas from similar competitions are worth the last two days?

**Answer:**
- About 0.05 of the gap is request context, which is banned.
- About 0.018 is the distance to a visible compliant plateau near 0.835. GBDT hygiene plus row-local features look able to close it.
- No compliant score above about 0.837 is observed anywhere.

---

## 1. TL;DR

1. **The gap splits into about 0.05 banned plus about 0.018 closable.** Confidence is high on the split and moderate on what makes up the 0.018 (§2).
2. **Our own check reproduces the pack.**
   - Adding true request size to a row-local XGB moves our last-24h holdout from 0.8297 to 0.8845 (+0.055). That is inside the pack. [s5]
   - The best row-local proxy for request size recovers only +0.0008, i.e. 1.5% of that gain. [s2][s5]
3. **Three teams disclose the same jump:** +0.051, +0.056 and "about +.05". [arsen][d759267]
   - The host bans request features. [d758071][d760657]
   - The visible compliant plateau is 0.834-0.836 (ranks 40-71). It is not a fork cluster (§2.3).
4. **The best compliant solution most likely looks like this:**
   - one regularised XGB on row-local features: no high-cardinality IDs, no absolute timestamps, plus embedding cross features;
   - plus a small TabM/CatBoost blend, worth about +0.0014.
   - Arsen's single XGB at depth 5 scores 0.83397 public. [arsen]
5. **Option 1, zero compute: get a public score for the existing `test_xgb_f1_a`.**
   - It scores CV 0.83085, against 0.82048 for LightGBM.
   - Pair it with one LightGBM run that feeds the IDs as plain numbers. That shows whether the +0.0104 comes from XGB itself or from how the IDs are handled.
   - The earliest free slot is on 2026-11-24.
6. **Option 2: the embedding cross block.**
   - The real user×video pairs are off-diagonal: 32·43 scores AUC 0.709 and 30·46 scores 0.704.
   - `latent_30_46` = dot + feature37 + feature53 scores univariate AUC 0.779. That is the strongest single feature measured on our data. No model has used it yet. [c4]
7. **Options 3-5 are cheap but small:**
   - hygiene: drop raw feature1, add the d58_59 difference, fit vocabularies per fold;
   - 24 counter-rate columns plus the offset-28 lag differences;
   - a TabM-PLE leg without ID tables, worth +0.0005 to +0.0012 in the blend.
8. **Two things need Siddhant:**
   - Choose the 2 Final Submissions explicitly. [rules]
   - Ask the host one question: what does the 0.88706 "Benchmark Submission" use?

---

## 2. The leaderboard gap

### 2.1 The split

| Piece | Size | Compliant? | Best evidence | Confidence |
|---|---|---|---|---|
| Request size (position adds little) | ~0.05 | Banned | own holdout +0.055; 3 disclosed same-team deltas | High |
| Our pipeline vs the compliant plateau | ~0.018 | Yes | 0.81647 vs 0.83397 (single XGB) to 0.836 | High on size, moderate on cause |
| #1 (0.919) and #2 (0.906) above the pack | +0.02-0.03 | Unknown | none | Unverified |

### 2.2 Why about 0.05 is request context

Disclosures:
- Arsen: compliant 0.83537. He calls his 0.88621 LB entry a "request-context submission" (+0.051). [arsen]
- Omkar Kadam: "full legal public lb is 0.82758"; his team's LB score is 0.88347 (+0.056). [d759267]
- AK (24th, 0.88420): request_id features give "about +.05". [d759267]

Leaderboard shape, read on 2026-11-23 [lb]:
- 39 teams score at least 0.86785. Then there is a cliff to 0.83603 at rank 40.
- Ranks 40-71: 32 teams between 0.83375 and 0.83603.
- Ranks 72-92: 0.81870 to 0.83248. We are 93rd of 98, at 0.81647.

Our own read-only measurements on train [s5]:

| Holdout: hours 0-48 to 48-72; XGB depth 6, 300 rounds; no embedding columns | AUC |
|---|---|
| A. Row-local columns | 0.82969 |
| B. A plus OOF-predicted request-size and position proxies | 0.83051 (+0.0008) |
| D. A plus true request size (banned, diagnostic only) | 0.88452 (+0.0548) |
| C. A plus true request size and position (banned, diagnostic only) | 0.88497 (+0.0553) |

What else the data shows:
- Univariate AUC: request size 0.757, within-request position 0.675. Our best row feature, feature418, scores 0.707.
- Watch rate falls with request size: 15.3% at n=1, 3.3% at n=5, 0.88% at n=10, 0.18% at n=20. 83.6% of requests contain no positive.
- No row column encodes position. The largest within-request |corr| with position is 0.0023, and position/size is predicted with R² 0.038. [s4][s2]
- Request size is partly predictable from user-level history columns (R² 0.307, Spearman 0.551). That adds only +0.0008 AUC. [s2]
- Every row of a request shares one timestamp and one user, so no session counter can exist at row level. [s4]

External analogues. These are context only, not bounds, because the data and labels differ:
- RecSys 2024, scored by AUC: removing future and test-impression features cost the top teams 0.02-0.12. The winner went from 0.8864 to 0.7699. [rs24][d-24]
- The biggest feature families in classic CTR wins were cross-row counts over train+test. [kkbox1][talking][avazu] In the KKBox 8th-place ablation they were worth about +0.036 AUC. [kkbox8]
- ShareChat's own production Video Play AUC is 0.79-0.81 from row-level features. [sc-prod]

### 2.3 The critic's challenges, re-checked

| Claim | Status after the follow-ups |
|---|---|
| "0.835 block = row-independent ceiling" | **Revised.** It is not a fork cluster. Arsen's v1 dates from 2026-11-20 05:33 IST and has 1 copy. At least 8 block teams last submitted 5-11 days before that (e.g. 11/12 23:55, 11/13 23:44 IST). Only 2 public notebooks exist. But no block team except Arsen declares compliance, and the compliant scores of the top 39 are hidden, because Kaggle shows only each team's best. It is a visible plateau, not a ceiling. [lb][code-tab][arsen] |
| "No row feature proxies request size" | That check was univariate. Multivariate result: R² 0.307 and +0.0008 AUC. Caveats: no embedding columns, 1 split, 1 seed. [s2][s5] |
| "+0.05 rests on self-reports" | Now corroborated by our own measurement: +0.0548 from request size alone. [s5] |
| "External calibrations are apples to oranges" | Agreed. They are kept as context only. |
| "Benchmark Submission" at 0.88706 | The page markup labels the row "Benchmark Submission". The listed name is not among the 5 hosts named in the Overview. The row has 8 entries and no published method. Still unresolved. [lb][overview] |

### 2.4 What makes up the closable 0.018

Arsen's compliant ladder. His holdout fits on the first ~48h (1.01M rows) and validates on the last 24h. [arsen]

| Step | Local | Public |
|---|---|---|
| XGB depth 5, lr 0.03, "rich" row-local block, no raw dims | 0.840505 | 0.83397 |
| + XGB depth 8 + CatBoost + 2 TabM-PLE | 0.841388 | 0.83507 |
| + raw-input TabM | 0.841593 | 0.83531 |
| 8-model blend (probability weights, no rank) | 0.841625 | 0.83537 |

So about 90% of the compliant level comes from one GBDT; the blend adds +0.0014.

Where our harness differs from his, checked in code [arsen-mod][cv]:
1. **IDs.**
   - We feed the IDs to LightGBM as native categoricals: feature5 (421k levels), feature18/24 (75k) and feature23 (30k).
   - LightGBM stops after 52-73 rounds. XGB on the same view runs 337-480 rounds. [pool][log]
   - Arsen feeds no ID column at all.
2. **Time.**
   - We feed raw feature1. Its train-vs-test adversarial AUC is 1.000, and every test row lies beyond the train maximum.
   - We also feed raw feature57/58/59.
   - Arsen uses ages computed within the row. [c3]
3. **Features we lack:**
   - 42 off-diagonal dot/cos pairs;
   - dot+bias "latent" terms;
   - counter ratios;
   - lag differences.
4. **NN.**
   - It was refit for 2 epochs although OOT fell 0.827 → 0.807 → 0.762.
   - It carried a user table with 421k rows.
   - The blend scored 0.80820 public. [log]

Calibration. This is soft, with n=2:
- Arsen, local to public: −0.0065 for XGB, −0.0063 for the blend.
- Our LightGBM, CV to public: about −0.004 (0.8205 to 0.81647).
- So xgb_f1_a, at CV 0.83085, would land around 0.822-0.826 public. Estimate only.
- Our quick no-embedding XGB scores 0.8297 on a similar 48h/24h split, against Arsen's 0.8405. The difference points to features and parameters, not to a ceiling.
- Realistic compliant target: 0.830-0.836 public. There is no compliant evidence above about 0.84.

**Caveat on our ablations:**
- Every "neutral" FE verdict (CV 0.8203-0.8208) was measured on a LightGBM that stopped at about 40-80 trees.
- Those verdicts may not hold on an uncapped model. [log]

---

## 3. Competition-by-competition digest

**Kaggle ShareChat 2026 (this competition)**
- Public code:
  - Arsen, 0.83537, compliant. [arsen][arsen-mod]
  - Avik, 0.81870. It uses rank blending (banned) and TE fitted before the holdout. [avik]
- Host rulings:
  - request_id features, and request_id as a categorical, are banned. [d758071]
  - A teacher model that uses request_id is banned. [d760657]
  - Per-row aggregates supplied in the data are allowed. [d759936]
  - Per-item statistics computed on train only are allowed. [d760704]
  - The host will skip ineligible solutions and go down the private LB. [d759267]
- Transfers: C1-C9 in §4 mostly come from here.

**RecSys Challenge 2023 (ShareChat/Moj app installs, scored by NCE)**
Same sponsor, masked features, row-level data.
- 1st, Layer 6: a Transformer over quantile-binned feature tokens, with contrastive feature corruption. [l6-23]
  - Validation logloss: LightGBM 0.3615, XGB 0.3582, supervised Transformer 0.3471, joint training 0.3297.
  - Leaderboard NCE 5.744, vs 5.893 for 2nd.
- 2nd, Intel: 3 GBDTs, count encoders fitted on train, GNN entity embeddings. Inference only applies the fitted encoders. [intel23]
- 9th, Upstage (LB NCE): vanilla 6.467 → frequency encoding 6.265 → denoising 6.219 → time-aware CatBoost TE plus FE 6.072 → tuned 6.059. They dropped features with train-vs-test AV AUC ≥ 0.75. [upstage23][upstage-code]
- Others:
  - THU-SIGS: 6 MMoEs, 6.159. [thu23]
  - WMLFF: 10-fold averaging was worse (6.649 vs 6.413). [wmlff23]
  - Polimi: their "rescaling" is monotone, so it cannot change AUC. [polimi23]
  - UMONS: 6.62. [umons23]
- Transfers:
  - XGB beat LightGBM there too.
  - Contrastive NN: low priority, measured in logloss only.
  - Denoising does not apply directly; our values are float rates.
  - Train-fitted count encoding of item/author is compliant but untested here. It may overlap our neutral TE.

**ShareChat production study, FIRE 2023 (arXiv 2312.01760)**
- Video Play ROC-AUC: CatBoost 0.7907, MMoE 0.8096. About 500 row features, about 5% positives, tested on the next day. [sc-prod]
- Transfers: candidate·history dot features. Use as context only for ceilings, since the label and data differ.

**RecSys Challenge 2024 (Ekstra Bladet, scored by AUC)**
- Organizer ablation, with and without future information [rs24]:
  - :D 88.64 → 76.99
  - BlackPearl 88.15 → 82.20
  - Tom3TK 85.25 → 77.75
  - axi2017 86.92 → 80.15
  - hrec 82.94 → 80.91
- :D's leaky features were test-impression counts within ±5 minutes and normalisation within the in-view set. Their ensemble added +0.006 by stacking. [d-24]
- Transfers: this explains the mechanism of our gap. All of these features are banned for us.

**RecSys Challenge 2020 and 2021 (Twitter, NVIDIA won both)**
- 2020:
  - XGB, 5-fold TE (smoothing 20), count encoding, DifferenceLag ±1. The −1 shift reads the next row, which is banned for us.
  - BERT embeddings gave XGB no gain. [nv20][nv20-nvt]
- 2021:
  - 3 XGB plus 3 NN. AP 0.319 for the best single model, 0.337 for the ensemble. One checker found these numbers in the repo's paper PDF; another could not find them on the README.
  - Every test user was in train; here only 6% are. [nv21]
- Transfers: the diversity of GBDT plus NN. User TE does not transfer.

**RecSys Challenge 2019 (trivago; Layer 6 placed 2nd)**
- The top features were ranks within the impression list; the top 10 carried 78.7% of the gain. MRR: GBM 0.6771, blend 0.6798. [l6-19]
- Transfers: none compliant. Another example of slate context.

**RecSys Challenge 2022 (Dressipi; NVIDIA placed 3rd)**
- Session-based, 3-stage pipeline. The page returned 403, so only a snippet was read. [nv22]
- Transfers: none.

**WeChat Big Data Challenge 2021**
- Winners used seed-averaged MMoE and KMeans clusters of the 512-d embeddings at 6 K values (no gain reported).
- Word2Vec including test data was worth about +1.5pp uAUC. That is banned for us. [wechat-wu][wechat-1st]
- Same-day statistics read from test ("time travel") are reported in snippets only. [wechat-zh]

**ICME 2019 Short Video (ByteDance)**
- 14th: xDeepFM with projected embeddings plus counts. [icme14]
- 3rd: truncated SVD, then CIN plus GBDT, 0.8029/0.8037. [icme3]
- Transfers: weak. It is unknown whether their counts used test data.

**Kuaishou D2Q (KDD 2022)**
- Deconfounding duration bias in watch time. No numbers were verified. [d2q]
- Relevant only if one of the masked columns is duration.

**KKBox WSDM Cup 2018 (AUC, partial cold start)**
- 1st: every top feature is cross-row over train+test: row index, user count so far, context shares, and an SVD of the train+test matrix. LightGBM 0.744, blend about 0.749. [kkbox1]
- 8th-place ablation: basic 0.67284, +clusters 0.68939, +play statistics 0.70885, +latent factors 0.71018, final 0.71685, 10-model bag 0.72095. [kkbox8]
- Transfers: weak. The cluster gain was measured against basic features only, and latent factors beat it. We already feed raw embeddings.

Classic Kaggle tabular and CTR competitions:

| Competition | What won (numbers) | Transfers | Compliance |
|---|---|---|---|
| Criteo 2014 | FFM + GBDT leaves; logloss 0.44613 → 0.44497; values seen <10 times → one code [criteo] | bucketing rare and unseen IDs | ok |
| Avazu 2015 | FFM ensembles; counts incl. hourly impression count; authors credit FE, not FFM [avazu] | separate models per subset (top author vs rest) | test counts banned |
| KDD Cup 2012 T2 | AUC 0.8069/0.8089; smoothed CTR (α 0.05, β 75); raw numeric IDs [kdd12] | IDs as numbers, if sequential (unverified) | ok |
| TalkingData 2018 | count/cumcount and next-click over train+test [talking][talking55] | none | banned |
| Outbrain 2017 | 4th: FFM beat GBDT on sparse data; GBDT leaves into FFM failed [outbrain4] | none (our data is dense) | ok |
| Porto Seguro 2017 | swap-noise DAE + RankGauss; DAE on train only 0.29235 vs with test 0.29298 gini [porto] | DAE trained on train only | ok if train-only |
| Home Credit 2018 | kNN target-mean feature (unverified); DAE+NN +0.005 but still below LightGBM [homecredit] | see C12 | ok if train-only |
| IEEE-CIS 2019 | UID aggregates 0.9363 → 0.9472 local; time-consistency screen dropped 19 of 242 features [ieee-nv][ieee] | within-train screen (C10) | UID aggregates banned |
| Santander Customer 2019 | value counts over train + real test: 0.901 → 0.92x [santander] | none | banned |
| Santander Value 2018 | row-chaining leak: RMSLE 1.37 → 0.53 [santval] | lag structure within a row (C6) | cross-row banned |
| Optiver 2021 | neighbour features across time_ids: RMSPE 0.21 → 0.19 [optiver] | scale recovery only | banned |
| AmEx 2022 | denoise with floor(x·100); per-customer diffs [amex] | diffs within a row (C6) | ok within a row |
| TPS Jan 2021 | DAE-MLP beat LightGBM; CV RMSE 0.69377 [tps] | weak | ok |

Benchmarks:

| Benchmark | Finding | Use for us |
|---|---|---|
| BARS Criteo_x1 | FinalNet 0.8154 … DeepFM 0.8137 [bars] | architectures differ by about 0.002; the 0.07 is not there |
| GDCN | +0.0017 over DCN-V2 [gdcn] | marginal |
| TabReD | time-split data: MLP-PLR ensemble ranks 2.4 vs XGB 2.9 (within 1 std); DCNv2 ≈ MLP [tabred] | supports PLE inputs |
| TabArena | TabM, RealMLP and LightGBM lead when tuned and ensembled; Elo numbers not verified [tabarena] | supports a TabM leg |
| TabM / rtdl-num-embeddings | PLE with 16-48 quantile bins [tabm][rtdl] | C7 |
| DeepGBM | GBDT distilled into an NN: +0.002 to +0.006 on time-split Criteo [deepgbm] | low priority |
| Wukong | built for billions of rows [wukong] | not useful at 1.5M rows |

---

## 4. Ranked candidate techniques

| # | ID | Technique | Evidence | Verdict | Compliance | Tried? | Expected gain | Cost |
|---|---|---|---|---|---|---|---|---|
| 1 | C1 | Public score for xgb_f1_a; XGB as the main GBDT with an exact-round refit | own CV +0.0104; Arsen XGB d5 0.83397 | keep | ok | CV yes, never submitted | +0.005 to +0.009 public (estimate) | 0.5h + 1 slot |
| 2 | C2 | No high-cardinality IDs in trees; vocabularies fit per fold, unseen → NaN | Arsen's code; our LightGBM best_iter 52-73 | keep | ok | no | LightGBM +0.003 to +0.010 CV; XGB −0.001 to +0.002 | 0.5-1h |
| 3 | C4 | Embedding cross block: true pairs + latent | univariate AUC 0.709 / 0.704 / 0.779 | keep (upgraded) | ok | diagonal pairs only | +0.003 to +0.015 CV (unverified) | <1h |
| 4 | C3 | Drop raw feature1; ages; d58_59 | adversarial AUC 1.000; d58_59 AUC 0.585 | downgrade | ok | no | +0.000 to +0.002 CV | 0.5-1h |
| 5 | C5 | 24 counter rates (blocks 60 and 73) | f83/f73 AUC 0.646 | downgrade | ok | no | +0.000 to +0.003 | 0.5-1h |
| 6 | C6 | Offset-28 lag diffs inside 388-437 | diff AUC 0.609 vs about 0.50 for each single | downgrade | ok | no | +0.000 to +0.002 | 1-2h |
| 7 | C7 | TabM-PLE, no ID tables, exact-step refit | Arsen +0.0011 (local, isolated) | keep | ok | MLP yes (failed) | +0.0005 to +0.0012 in blend | 3-5 GPU h |
| 8 | C8 | Fixed-weight probability/logit blend, per-fold rule, row-order assert | our Caruana +0.0005 OOF | downgrade | ok (no rank) | partly | +0.0002 to +0.0008 | 0.25-1h |
| 9 | C9 | CatBoost on low-cardinality categoricals only | bundled inside Arsen's +0.0011 | downgrade | ok | runs failed | +0.000 to +0.0007 | 1 GPU h |
| 10 | C10 | Within-train time-consistency screen | IEEE habit; no isolated gain | downgrade | within train ok; train-vs-test risky | no | 0 to +0.002 | 0.5-1h |
| 11 | C11 | Contrastive auxiliary loss with feature corruption | Layer 6 logloss 0.3471 → 0.3297 | downgrade | ok if no test rows | no | NN +0 to +0.004; blend 0 to +0.002 | 3-5h |
| 12 | C12 | Embedding clusters / kNN target means | KKBox +0.0166, but vs basic features only | downgrade | ok if train-only | no | 0 to +0.002 | 2-4h |

### Kept items

**C1. XGB as the single GBDT. Get a public number first.**

Evidence:
- On the same F1 view, xgb_f1_a scores CV 0.83085 ± 0.00241 (tail 0.83362). lgb_f1_a scores 0.82048 (tail 0.82316). [log][pool]
- Arsen's XGB at depth 5, lr 0.03, scores 0.83397. [arsen]
- Layer 6 also found XGB beat LightGBM (0.3582 vs 0.3615 logloss). [l6-23]

Skeptic:
- The +0.0104 is probably ID handling, not model family (see C2).
- Arsen's other hyperparameters (mcw, lambda, rounds) are unverified.

The existing file `work/oof_pool/test_xgb_f1_a.npy`:
- 1,037,090 rows, 0 NaN, mean 0.0506.
- Spearman 0.966 against the LightGBM test vector.
- sha256 starts 7531094b.

First experiment:
- Build a CSV from that file plus `test_ids.csv`.
- Check the row count, that the ids match the v1 submission, and the sha256.
- Use one 2026-11-24 slot. Slots are Siddhant's, and today's 5 are used per STATUS.md.

Refit rule:
- Refit on all 72h at the mean fold best_iter ×1.0-1.2, or average the fold models.
- At lr 0.03, our best_iter scales to roughly 600-800 rounds, not 1800.

**C2. Keep high-cardinality IDs out of the trees.**

Evidence:
- Arsen's `row_features.py` uses only these categoricals: feature2, 6-14, 16, 17, 19-22, 25. The ID columns never enter, and unseen values map to NaN. [arsen-mod]
- The LightGBM docs say high-cardinality categoricals often work best treated as numeric. [lgb-docs]

Data:
- 99.3% of late-window users are unseen earlier, and only about 6% of test users appear in train.
- Authors are different. One author has 45% of rows, and feature418's AUC differs by regime (0.762 vs 0.658). An author arm is needed.

CV/test mismatch:
- The harness factorises codes on the full train file. Fold-unseen users get valid codes in CV, while unseen test users get code 0.

First experiment: 4 arms on the F1 view.
- (a) LightGBM with the IDs as plain numbers.
- (b) LightGBM with no IDs, vocabularies fit per fold, unseen → NaN.
- (c) (b) plus the author, rare authors (<50 rows) bucketed together.
- (d) XGB on (b).

Pass bar:
- A fold-mean gain over 1 std (about 0.0024) against 0.82048.
- best_iter well above 70.

**C4. Embedding cross block.**

Evidence:
- Arsen computes 14 norms, dot and cos for all 49 pairs, and latent = dot + feature(a+7) + feature(b+7). His XGB uses no raw dims. [arsen-mod]

Our univariate check on 200-300k rows [c4]:
- The diagonal dots are weak: AUC 0.507-0.549.
- The strong pairs are off-diagonal:
  - 32·43: 0.709, stable from early to late window (0.708 → 0.711);
  - 30·46: 0.704;
  - 31·44: 0.635.
- The latent versions are stronger:
  - latent_30_46 = dot + f37 + f53: 0.779;
  - latent_32_43 = dot + f39 + f50: 0.741.
- These carry new signal:
  - correlation with feature418 is r 0.18-0.20;
  - inside feature418 quintiles, the 32·43 dot still scores 0.645-0.689 AUC.

Skeptic:
- These pairs are inside Arsen's 49, so they partly explain his 0.834 rather than add beyond it.
- The bias reading of feature33-39/47-53 is a hypothesis.
- missing_numeric is already neutral (0.82065), so drop it.

First experiment: XGB on F1R_nv.
- A: baseline.
- B: plus 9 columns: dot, cos and latent for 30·46, 32·43 and 31·44.
- C: the full block, 147 columns plus 14 norms.
- Gate on the tail fold: B − A must exceed 0.002, then run 5 folds.
- Log top author vs the rest.

**C7. TabM-PLE leg.**

Config, verified in Arsen's code [arsen-mod][tabm][rtdl]:
- k=16, 3 blocks, width 256, dropout 0.15.
- AdamW lr 1e-3, weight decay 0.01, batch 1024.
- lr ×0.8 per epoch after epoch 3; patience 3.
- PLE with 16 bins, embedding dim 8.
- Signed log1p, std floor 0.05, clip ±8.
- Categoricals with at most 64 levels.
- Raw-dim legs: non-activated PLE, width 384, dropout 0.3.

Evidence:
- The isolated gain is local only: 0.836038 → 0.837162.
- On public, +0.0011 appears only together with CatBoost and XGB depth 8.
- Arsen's refit reuses his epoch count on 1.5x more rows, so it is not step-matched.

Our NN:
- OOT by epoch: 0.82738, 0.80664, 0.76167, 0.73362. It was refit for 2 epochs.
- Its mean prediction was 0.1426 against a base rate of about 0.05. [log]

First experiment, about 30-60 min on a T4:
- Train on the last fold only.
- Gates: best epoch ≥ 2 and AUC ≥ 0.80.
- On that fold, a fixed 0.6×XGB + 0.4×TabM blend must gain ≥ +0.0008.
- For test predictions, then average the fold checkpoints.

### Demoted, one line each

- **C3:** feature57 is not mixed-unit (only 0.043% of values exceed 1e11), and feature1 has no label signal (AUC 0.507). The value is mostly d58_59 (AUC 0.585, adversarial AUC 0.501). Cheap A/B; watch fold 5. [c3]
- **C5:** only blocks 60 and 73 are real denominators. Trend ratios score at most 0.518, and blocks 167/180 are wrong. The Upstage "ratio" gain was actually their denoising. [c5]
- **C6:** only the offset-28 family is a real lag (left ≥ right in 100% of rows). The 586/606 diff scores 0.504. Inside feature418 deciles the diffs score only 0.525-0.544, and there is no winner precedent. [c6]
- **C8:** Arsen hand-set his weights, with no Caruana. The gain belongs to the new legs. Its value is protection against regressions, plus a row-order assert for code review.
- **C9:** no isolated CatBoost number exists anywhere. CatBoost sits 0.019 below MMoE at ShareChat. [sc-prod] Upstage found it strong locally and weaker on LB (6.107 vs 6.059). [upstage23] Our runs never succeeded.
- **C10:** no source isolates a gain. Its likely win, dropping feature1, is already in C3. Train-vs-test AV must stay a printout only.
- **C11:** the numbers are confirmed but are logloss on installs, and they rescued a Transformer. Any gain is probably mostly ID dropout. Only after C7.
- **C12:** the KKBox gain was measured against basic features only; with latent factors the score was 0.71018, above clusters. The Home Credit claim is unverified. Video clusters duplicate the neutral item TE. [kkbox8]

---

## 5. Tempting but banned, or already failed for us

Banned. These explain the gap; do not use them:
- **Request context:** request size, position, within-request rank or z-score of feature418, request means, request-level target statistics.
  - Measured: request size AUC 0.757, position 0.675, within-request percentile of feature418 0.686, +0.055 on our holdout. [s5][d758071][d760704]
- **A request_id teacher** distilled into a row model. [d760657]
- **An OOF-predicted request-size proxy,** trained on request_id-derived labels from train. Worth +0.0008 and risky under the teacher rule. Not worth a ruling request. [s5]
- **Test-window counts** per user, item or author; cumulative row index; context shares. KKBox's statistics family was worth +0.036. [kkbox1][kkbox8]
- **Previous/next-impression deltas over test**, e.g. DifferenceLag −1. [nv20-nvt] Future and test-impression features cost RecSys 2024 teams 0.02-0.12 when removed. [rs24]
- **Unsupervised models fit on train+test,** e.g. Word2Vec (about +1.5pp uAUC at WeChat) or a DAE (+0.0006 gini at Porto). Train-only versions are fine. [wechat-wu][porto]
- **Pseudo-labelling on test.** [d759267] Rank-average blending (Avik, 0.81870). [avik]
- **A train-vs-test adversarial score** used as a feature or a sample weight.

Already failed for us [log]:
- Global or pre-holdout TE: OOT 0.873, public 0.796. Honest past-only TE: 0.82068, neutral.
- MLP with a 421k-user table, refit for 2 epochs, blended: public 0.80820.
- Geometry on matched pairs only: 0.6913 vs 0.7771 for raw dims. FE_F1_prod: +0.0002.
- missing_numeric: 0.82065, neutral. Logistic stacking: 0.81495, rejected.
- CatBoost with IDs: errors, never verified. Trend ratios: AUC ≤ 0.518.

---

## 6. Open questions and what we could not verify

1. What #1 (0.919) and #2 (0.906) use. Both sit above the 0.885 our request-size diagnostic reaches. They may add within-request relative features or test counts. Unverified.
2. Whether the 0.88706 "Benchmark Submission" is a compliant host baseline. One host answer would settle whether 0.887 is legally reachable.
3. Whether any top-39 team has a compliant score above 0.837. This is hidden by design.
4. The proxy diagnostic left out the 14 embedding columns and used 1 split and 1 seed. Embeddings are constant within a request, so the conclusion is unlikely to change, but this is unmeasured.
5. How much each of Arsen's blocks is worth on its own (ages, latent, ratios, 49 pairs). He never ablated them.
6. Whether the +0.0104 comes from model family or from ID handling. C2 arm (a) answers this.
7. Whether the feature5/18/23 codes are sequential. That would make the KDD 2012 idea of IDs as numbers (an age proxy) usable.
8. Whether request size has the same distribution in test as in train. Not checked.
9. Whether a compliant submission must be one of the 2 Final Submissions. No statement was found. [rules]
10. Whether the public 40% split is random or time-based.
11. Unverified secondary claims:
    - the Home Credit kNN top feature;
    - NVIDIA 2020's train-vs-test AV AUC of about 1.0;
    - TabArena Elo values;
    - Arsen's XGB and CatBoost parameters beyond depth and lr;
    - the WeChat "time-travel" features (snippets only);
    - the Intel and Polimi papers, which returned 403.
12. The diagnostic scripts live in a session scratchpad that may be cleared. Copy them to scratch/ if they should persist.

<!-- link definitions -->
[arsen]: https://www.kaggle.com/code/arsen123/sharechat-row-independent-verified-ensemble
[arsen-mod]: https://www.kaggle.com/code/arsen123/sharechat-row-local-reproduction-modules
[avik]: https://www.kaggle.com/code/avikdas567/latent-tensor-geometry-temporal-recsys-stacking
[lb]: https://www.kaggle.com/competitions/sharechat/leaderboard
[code-tab]: https://www.kaggle.com/competitions/sharechat/code?sortBy=scoreDescending
[rules]: https://www.kaggle.com/competitions/sharechat/rules
[overview]: https://www.kaggle.com/competitions/sharechat/overview
[d758071]: https://www.kaggle.com/competitions/sharechat/discussion/758071
[d759267]: https://www.kaggle.com/competitions/sharechat/discussion/759267
[d759936]: https://www.kaggle.com/competitions/sharechat/discussion/759936
[d760657]: https://www.kaggle.com/competitions/sharechat/discussion/760657
[d760704]: https://www.kaggle.com/competitions/sharechat/discussion/760704
[log]: ../LOG.md
[pool]: ../work/oof_pool/manifest.csv
[cv]: ../work/cv/cv_harness.py
[s2]: file:///~/AppData/Local/Temp/claude/2c0bab2c5c7942e7/932ab396-3f18-4168-83db-e73de4d400cc/scratchpad/ctx/s2.py
[s4]: file:///~/AppData/Local/Temp/claude/2c0bab2c5c7942e7/932ab396-3f18-4168-83db-e73de4d400cc/scratchpad/ctx/s4.py
[s5]: file:///~/AppData/Local/Temp/claude/2c0bab2c5c7942e7/932ab396-3f18-4168-83db-e73de4d400cc/scratchpad/ctx/s5.py
[c3]: ../work/cv/cv_harness.py
[c4]: file:///~/AppData/Local/Temp/claude/2c0bab2c5c7942e7/932ab396-3f18-4168-83db-e73de4d400cc/scratchpad/c4_check2.py
[c5]: file:///~/AppData/Local/Temp/claude/2c0bab2c5c7942e7/932ab396-3f18-4168-83db-e73de4d400cc/scratchpad/c5.py
[c6]: file:///~/AppData/Local/Temp/claude/2c0bab2c5c7942e7/932ab396-3f18-4168-83db-e73de4d400cc/scratchpad/c6_check.py
[l6-23]: https://www.cs.toronto.edu/~mvolkovs/Recsys_2023.pdf
[intel23]: https://github.com/intel/recsys2023-intel-submission
[upstage23]: https://ar5iv.labs.arxiv.org/html/2310.03778
[upstage-code]: https://github.com/choco9966/recsys-challenge-2023
[polimi23]: https://github.com/recsyspolimi/recsys-challenge-2023-sharechat
[thu23]: https://github.com/THU-SIGS-Rec/recsys2023
[wmlff23]: https://ar5iv.labs.arxiv.org/html/2308.02568
[umons23]: https://arxiv.org/abs/2401.06830
[sc-prod]: https://arxiv.org/html/2312.01760
[rs24]: https://arxiv.org/html/2409.20483v1
[d-24]: https://speakerdeck.com/kfujikawa/enhancing-news-recommendation-with-transformers-and-ensemble-learning
[nv20]: https://github.com/NVIDIA-Merlin/competitions/tree/main/RecSys2020_Challenge
[nv20-nvt]: https://nvidia-merlin.github.io/NVTabular/main/examples/winning-solution-recsys2020-twitter/01-02-04-Download-Convert-ETL-with-NVTabular-Training-with-XGBoost.html
[nv21]: https://github.com/NVIDIA-Merlin/competitions/tree/main/RecSys2021_Challenge
[l6-19]: https://www.cs.toronto.edu/~mvolkovs/recsys2019_challenge.pdf
[nv22]: https://medium.com/nvidia-merlin/building-a-diverse-models-ensemble-for-fashion-session-based-recommendation-for-recsys2022-2419d2182c4c
[wechat-1st]: https://github.com/chenghuige/pikachu2/tree/master/projects/ai/wechat/wechat
[wechat-wu]: https://jishu.proginn.com/doc/50246476596926a78
[wechat-zh]: https://zhuanlan.zhihu.com/p/412102194
[icme14]: https://github.com/Rearcher/ICME2019_Short_Video_Understanding_Challenge_Rank14
[icme3]: https://ieeexplore.ieee.org/document/8794898
[d2q]: https://arxiv.org/abs/2206.06003
[kkbox1]: https://github.com/lystdo/Codes-for-WSDM-CUP-Music-Rec-1st-place-solution
[kkbox8]: https://web-ainf.aau.at/pub/jannach/files/Workshop_WSDMCUP_2018.pdf
[criteo]: https://web.archive.org/web/2016/https://www.csie.ntu.edu.tw/~r01922136/kaggle-2014-criteo.pdf
[avazu]: https://web.archive.org/web/2016/https://www.csie.ntu.edu.tw/~r01922136/slides/kaggle-avazu.pdf
[kdd12]: https://jyunyu.csie.org/docs/awds/kddcup2012paper.pdf
[talking]: https://github.com/KevinLiao159/TalkingData
[talking55]: https://github.com/stys/kaggle-talkingdata-adtracking-fraud-detection
[outbrain4]: https://habr.com/ru/post/323938
[porto]: https://www.kaggle.com/c/porto-seguro-safe-driver-prediction/discussion/44629
[homecredit]: https://www.kaggle.com/c/home-credit-default-risk/discussion/64821
[ieee-nv]: https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution
[ieee]: https://www.kaggle.com/c/ieee-fraud-detection/discussion/111308
[santander]: https://www.kaggle.com/c/santander-customer-transaction-prediction/discussion/89003
[santval]: https://github.com/kweonwooj/kaggle_santander_value_prediction_challenge
[optiver]: https://www.kaggle.com/c/optiver-realized-volatility-prediction/discussion/274970
[amex]: https://github.com/jxzly/Kaggle-American-Express-Default-Prediction-1st-solution
[tps]: https://www.kaggle.com/c/tabular-playground-series-jan-2021/discussion/216037
[bars]: https://raw.githubusercontent.com/reczoo/BARS/main/docs/CTR/leaderboard/criteo_x1.csv
[gdcn]: https://arxiv.org/abs/2311.04635
[tabred]: https://arxiv.org/html/2406.19380
[tabarena]: https://arxiv.org/html/2506.16791v4
[tabm]: https://github.com/yandex-research/tabm
[rtdl]: https://github.com/yandex-research/rtdl-num-embeddings/blob/main/package/README.md
[deepgbm]: https://www.microsoft.com/en-us/research/uploads/prod/2019/08/deepgbm_kdd2019__CR_.pdf
[wukong]: https://arxiv.org/abs/2403.02545
[lgb-docs]: https://lightgbm.readthedocs.io/en/latest/Advanced-Topics.html