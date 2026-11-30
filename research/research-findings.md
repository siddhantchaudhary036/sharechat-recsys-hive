# Research findings: similar competitions, the leaderboard gap, and what to try next

> **Update 2026-11-23 evening:** the downloaded source library (papers, winners' code and write-ups, catalogued in `research/sources/INDEX.md`; the library itself is local-only and gitignored) is analysed in [solutions-playbook.md](solutions-playbook.md). That analysis supersedes parts of this doc:
> - the NN is now the primary leg;
> - bagging within each leg beats NN+XGB blending against sid's champion XGB;
> - the time-consistency screen is promoted;
> - **the inbox pastes of discussions 760657 and 759267 don't match the live threads.** The live threads contain no host ruling on teacher distillation or test pseudo-labelling. Both stay off-limits under the Overview's row-independence note; only the citation changes.

_Claude Code, 2026-11-23 (evening IST). Research only: nothing was trained or submitted._

_Method: a multi-agent workflow.
- 8 parallel researchers swept this competition, RecSys Challenge 2023 (ShareChat), short-video challenges, Twitter/news RecSys, Kaggle CTR comps, anonymized-tabular comps, deep CTR benchmarks, and validation/ensembling.
- 1 merge step ranked 12 candidate techniques.
- A skeptic reviewed each candidate: it re-opened the sources, checked compliance, grepped LOG/LESSONS for prior attempts, and ran a read-only data check on our parquet files.
- A completeness critic and 2 follow-ups ran last.
- Raw results are in the workflow journal.
- Every number below is labelled either VERIFIED (re-checked by a skeptic or read from code/LOG) or ESTIMATE._

_Read-only data checks used 160k-540k-row train samples and give univariate AUC only, never a CV gain. Scripts are in `scratch/research-findings/`._

---

## 0. TL;DR (read this if nothing else)

1. **The 0.884-0.890 pack is request_id context, which is banned. It is not a better model.**
   - Three teams disclosed both their LB score and their compliant score: +0.051, +0.056, and "about +0.05".
   - The public LB has a cliff: 38 teams score 0.868 or higher, then rank 40 drops to 0.836.
   - The compliant frontier visible today is about 0.834-0.836.
   - The prize is decided among compliant solutions after code review, so **our real target is ~0.835-0.84, not 0.886.**
2. **We are 0.018 below that frontier, and the gap looks closable.**
   - Arsen Zakaryan's single compliant XGBoost scores 0.83397 public. His 8-model blend adds only +0.0014.
   - So nearly all of the gap is one well-built GBDT on the right row-local features.
   - His full source is now in `others/arsen123/row-local-modules/`.
3. **New finding: we paired the embeddings wrong.** We assumed user vector i matches video vector i (26↔40 ... 32↔46). Those diagonal pairs are weak (AUC 0.51-0.55). The real pairs are off-diagonal:
   - `feature32·feature43`: AUC 0.709
   - `feature30·feature46`: AUC 0.704
   - With the adjacent bias columns added, `feature30·feature46 + feature37 + feature53` reaches **AUC 0.779**, the strongest single feature anyone has measured in this data.
   - Our "geometry is useless" lesson was measured on the wrong pairs.
4. **Our "CV is saturated at 0.8208" verdict is probably an artefact.**
   - LightGBM was fed user/item/author IDs as native categoricals, and it early-stops at 38-69 trees.
   - XGBoost on the same features gets CV 0.83085, +0.0104. It treats the IDs as plain numbers and trains 337-480 trees.
   - Every FE "neutral" verdict was measured on a model capped at ~60 trees, so they all need a re-run on XGB.
5. **Ranked next steps** (details in section 4):
   1. Get the already-built `xgb_f1_a` predictions onto the LB. A human submission is needed. Expected about 0.822-0.826.
   2. Diagnose LightGBM's native categoricals: one CV run with the IDs as plain numeric codes.
   3. Port Arsen's row features into our XGB: correct-pair dot/cos/latent, all 49 pairs, timestamp ages, counter ratios.
   4. Add lag-pair diffs inside feature388-437.
   5. Replace the MLP with TabM-PLE (no ID embeddings, exact-epoch refit).
   6. Blend with fixed probability weights.

---

## 1. What exactly is banned (and why it explains the leaderboard)

### 1.1 What `request_id` is

- Every row is one impression: one video shown to one user.
- Rows with the same `request_id` were served together in one feed request (a "slate"): the app asked for a batch of videos and showed them in one go.
- In train, only **16.4% of requests contain any watched row**. Whether a user watches anything is largely a property of the request (session intent), not of the video.
- Knowing the request therefore tells a model a lot.

### 1.2 The banned feature families, with the measured signal (read-only check on our train)

| Banned feature | How others compute it | Univariate AUC on our train |
|---|---|---|
| Request size | rows per `request_id` | **0.757**, above our best legal feature (feature418, 0.707) |
| Position within the request | order of the row inside its request by time | 0.675 |
| Within-request rank/percentile of a feature | e.g. rank of feature418 among the request's rows | 0.686 |
| Request means / z-scores | mean of feature418, cosines etc. over the request | not measured; same family |
| Request-level target stats | TE keyed on request | leakage; same family |
| `request_id` as a categorical | — | banned outright |
| Request-feature teacher → row student | train a model with request features, distil it into a row model | banned (discussion 760657) |

**Why they are banned.** At serving time the ranker scores each candidate video on its own, before the slate exists. Organizer rulings in 758071, 760704 and 760657 (`inbox/discussions/`) make each of these ineligible. Top code is re-run and reviewed (759267).

### 1.3 Other banned families: the classic winner tricks we must NOT copy

These are the same "cross-row" idea in other forms. Most famous rec-comp wins came from them, and every one is banned here:

- **Counts over the test set**: rows per user, per item, or per author inside the test window; a user's cumulative row index; "same-day" counts.
  - These were KKBox 1st place's top-3 features, plus TalkingData and Avazu.
  - In KKBox 8th place's ablation, this family was worth +0.036 AUC.
  - For us, a user's test-window activity is close to a session proxy, because users are 99.3% new.
- **Previous/next-impression features** over test rows: "next click", lag/lead deltas (NVIDIA 2020 DifferenceLag), neighbour attributes.
  - In RecSys 2024, removing "future/test-impression" features cost the winner 0.886 → 0.770 AUC.
- **Unsupervised models fit on train+test**: Word2Vec/SVD/GNN co-occurrence including test (WeChat 2021: about +1.5pp uAUC from adding test); a DAE trained on train+test.
  - Train-only versions are fine.
- **Pseudo-labelling test rows** (759267).
- **Rank-average blending** (our compliance checklist).
- **Train-vs-test adversarial weighting.** As a printed diagnostic it is OK. Using it as a sample weight or a feature puts test statistics into training: do not do that.

**The one rule to remember:** a row's prediction may depend only on that row's own columns plus statistics fit on TRAIN. If deleting every other test row would change a row's score, the feature is banned.

### 1.4 Not banned, but toxic: global target encoding

TE on train is allowed (759267). But global or pre-split TE inflates local numbers: our v2 scored OOT 0.873 vs public 0.796, and Avik lost 0.009 from OOT to public. Honest past-only TE was neutral to harmful for us (−0.013 CV on LightGBM, LOG ~13:45). Do not spend more time on ID TE.

---

## 2. The leaderboard gap, decomposed

Public LB, read live 2026-11-23:

| Band | Ranks | Score | What it most likely is |
|---|---|---|---|
| Outliers | 1-2 | 0.919, 0.906 | unknown; probably request context plus more |
| Request-context pack | 3-39 | 0.868-0.890 | request_id / slate features (+~0.05) |
| **Cliff** | 39 → 40 | 0.86785 → 0.83603 | the empty band is the signature of a banned feature |
| Compliant block | 40-71 (~32 teams) | 0.8337-0.8360 | independent row-level GBDT pipelines |
| Tail | 72-92 | 0.818-0.832 | weaker row models |
| **Us** | 93 | 0.81647 | LightGBM with ID categoricals |

Evidence the pack is request context (VERIFIED from source text):

- Arsen's notebook says his 0.88621 entry is a "request-context submission". His compliant pipeline scores 0.83537: **+0.051**.
- Omkar Kadam (discussion 759267) says his team LB is 0.88347 but its "full legal public lb is 0.82758": **+0.056**.
- AK (0.88420) says request_id gives "about +.05".

Evidence the ~0.835 block is real and not fork-clustering (VERIFIED, follow-up research):

- Arsen's notebook has 1 copy and its module has 0. Its v1 is dated 2026-11-20.
- At least 8 block teams made their last submission 5-11 days ago, before any public notebook above 0.8187 existed.
- So ~0.835 is where independent compliant GBDT work plateaus. It is the frontier we can see, **not a proven ceiling**. The top-39 teams' compliant scores are hidden, because Kaggle shows only each team's best entry.

Outside calibration:

- ShareChat's own paper (arXiv 2312.01760, FIRE'23) reports Video Play ROC-AUC of 0.79 (CatBoost) to 0.81 (MMoE) on a very similar row-level setup with up to 9B rows.
- So row features alone at 0.886 would be implausible. Our 0.82 is already at the sponsor's in-house level.

Caveats:

- The **"Benchmark Submission" at 0.88706** is labelled as a benchmark but listed under a participant's name (Aghasalim Mustafazada), not one of the five hosts. Nothing describes what it uses. It is not evidence that 0.887 is legal. Worth one question to the host, but only if Siddhant wants it.
- A critic flagged that some legal row columns might partly encode session context, such as counters of recent activity. A multivariate "can row features predict request size/position?" check was still running when this was written. If it finds a strong proxy, that proxy is fully legal to use, and section 2 would need an update.

**Bottom line:**
- 0.816 → ~0.835 (+0.019) is closable with hygiene and features.
- 0.835 → 0.886 (+0.05) is banned context. Do not chase it.
- Prize mechanics: teams pick up to 2 final submissions. Non-compliant solutions are skipped and the host goes down the private LB (759267). **Make both final picks compliant.**

---

## 3. The best known compliant solution, and how ours differs

Arsen Zakaryan, "ShareChat Row Independent Verified Ensemble" (public 0.83537). Code: `others/arsen123/row-local-modules/` (MIT). Everything below is read from that code (VERIFIED).

**Validation.**
- Fit on train before `2026-10-27 18:00` (~48h, 1.01M rows); validate on the last 24h (527k rows).
- Early stopping with patience 150.
- **Refit on all 72h for exactly the validated round count.**
- His public score sits about 0.006 below this holdout (0.8405 → 0.8340).

**Single XGB that scores 0.83397 public** (`train.py`, block `rich`, `--nodate`, depth 5):
```
objective=binary:logistic, tree_method=hist, lr=0.03, max_depth=5,
subsample=0.85, colsample_bytree=0.7, min_child_weight=20, reg_lambda=10,
max_bin=256, scale_pos_weight=1, rounds<=2000, early_stopping=150
```

**Features** (`row_features.py`, all computed from the row alone):

| Block | Contents |
|---|---|
| numeric | every int/float parquet column. String IDs (feature5 user, feature15, feature18/24 item, feature23 author) are **excluded** because they are strings |
| categoricals | `feature2, 6-14, 16, 17, 19-22, 25`, mapped to integer codes with vocab fit on the fit period; unseen values become NaN; fed as plain numerics (not native categoricals) |
| time | hour, minute, hour sin/cos; `age_{57,58,59}_days = (t − epoch)/86400` with `epoch = raw/1000 if raw > 1e11`; raw 57/58/59 dropped (`--nodate`). feature1 is read as **ms → ns** (a naive int cast shrinks time 1000×) |
| embeddings | norms of all 14 vectors; **dot and cos for all 49** user(26-32) × video(40-46) pairs |
| latent | `latent_a_b = dot_a_b + feature(a+7) + feature(b+7)`: feature33-39 / 47-53 treated as user/video intercepts |
| counter ratios | `feature_i/(abs(denom)+1)` for blocks (61-72)/60, (74-85)/73, (87-98)/86, (100-105)/99, (155-167)/154, (168-180)/167, (181-188)/180 |
| trends | `feature_i/(abs(feature_{i+13})+1)` for i = 60..72 |
| `raw` block | everything above plus all 448 raw embedding dims (used by some TabM legs; the 0.834 XGB does NOT use raw dims) |

**Public ladder:**

| Model | Public |
|---|---|
| XGB d5 | 0.83397 |
| + XGB d8 + CatBoost + 2 TabM-PLE (weights .3/.15/.15/.2/.2) | 0.83507 |
| + raw-input TabM legs | 0.83531 |
| 8-model blend | 0.83537 |

Seed averaging added +0.00006.

**Our pipeline vs his:**

| Aspect | Ours (cv_harness / zoo) | Arsen | Why it matters |
|---|---|---|---|
| Model | LightGBM, best_iter 38-69 | XGBoost d5, hundreds of rounds | our XGB is already +0.0104 CV |
| User/item/author IDs | native LightGBM categoricals (421k/75k/30k levels) | not used at all | 94% of test users are new, so ID splits are pure memorisation |
| Absolute time | raw feature1 + raw 57/58/59 | ages only | 100% of test rows are past train's max feature1 |
| Embedding crosses | 7 diagonal pairs only (the wrong ones) | all 49 pairs + latent bias sums | the true pairs are off-diagonal (section 4.3) |
| Counter ratios | none | ~90 ratio/trend cols | partly useful (section 4.5) |
| NN | MLP + 421k-row user table, refit 2 epochs while OOT collapsed after epoch 1 | TabM-PLE, no ID tables, exact-epoch refit | our blend regressed; his added +0.001 |

---

## 4. Ranked candidates: what to try, how, why, and how to judge it

Expected gains are ESTIMATES unless marked. All are row-local and compliant. Each has a cheap gate first.

### 4.1 Put `xgb_f1_a` on the leaderboard (zero compute)

- **What:** `work/oof_pool/test_xgb_f1_a.npy` exists. It was verified at 1,037,090 rows, 0 NaN, mean 0.0506, and has never been submitted.
- **Why:** it is our only CV-verified jump (CV 0.83085 vs 0.82048, tail 0.83362). It is also a different prediction vector from the LGB champion (Spearman 0.966).
- **How:** pair it with `work/oof_pool/_raw/oof-pool/test_ids.csv`. Assert the row count, that the ids equal the v1 submission's, and that the values are in [0,1]. Record the sha256. Leave it for Siddhant in `human/tasks/` (submission ban).
- **Expected:** 0.822-0.826 public (skeptic's revised estimate, from the observed CV→public drop of ~0.004-0.006).

### 4.2 Diagnose ID handling: is the +0.0104 "XGB" or "IDs"?

- **Why:**
  - The skeptic found that LightGBM gets every string column, IDs included, as a native categorical, while XGB gets plain codes.
  - Every LGB run stops at 38-69 trees (lr 0.05); XGB runs 337-480.
  - That is the classic high-cardinality-categorical overfit.
  - If the IDs are the cause, **every saturated FE verdict (0.8203-0.8208) needs a re-run on an uncapped model.**
- **How:** 4 arms on the F1 view, harness folds, with the same seeds:
  - (a) LGB with `categorical_feature=[]` (IDs as plain codes)
  - (b) LGB with feature5/18/24/23 dropped and the low-cardinality strings as train-fit ordinal codes (unseen → NaN)
  - (c) as (b) but keep author feature23, rare-bucketed (<50 rows → one code)
  - (d) XGB on (b)
- **Report:** fold mean ± std, best_iter per fold, top-author vs rest AUC.
- **Gate:** a fold-mean gain of more than 1 std (0.0024) over lgb_f1_a, and best_iter rising well above 70.
- Also fix a CV/test mismatch: the harness factorises codes on full train (fold-unseen users get trained codes), but test maps unseen values to missing. Fitting the vocab per fold, with unseen mapped to NaN, makes the two paths match.
- **Expected:** LGB +0.003-0.010 CV; XGB −0.001 to +0.002. The main value is re-opening the FE search.

### 4.3 Embedding crosses on the CORRECT pairs, plus latent bias sums (biggest new signal)

**What we found (VERIFIED read-only, 300k-row sample, `scratch/research-findings/emb_pair_auc_check.py`):**

| Feature | AUC | Notes |
|---|---|---|
| diagonal dots (26·40 ... 32·46) | 0.507-0.549 | what we used |
| `dot(feature32, feature43)` | 0.709 | early half 0.708 / late 0.711 (stable); r with f418 = 0.18-0.20 |
| `dot(feature30, feature46)` | 0.704 | |
| `dot(feature31, feature44)` | 0.635 | |
| all other cross cells | ≤ 0.555 | |
| `dot(30,46) + feature37 + feature53` | **0.779** | strongest single feature measured in this data |
| `dot(32,43) + feature39 + feature50` | 0.741 | |
| `dot(31,44) + feature38 + feature51` | 0.648 | |

- Within feature418 quintiles, `dot(32,43)` keeps an AUC of 0.645-0.689, while f418 itself drops to 0.53-0.59. This is new signal, not an echo.
- It is not an author proxy either: top author 0.680, rest 0.716.

**Why it works.**
- feature26-32 and feature40-46 look like user and item factors from several factorisation models.
- feature33-39 and feature47-53 look like each model's user and item intercepts.
- `u·v + b_u + b_v` is the model's own predicted logit: a pre-trained recommender score handed to us in the row.
- Trees cannot build a 32-d inner product from raw coordinates, so the explicit dot adds value even with the raw 448 dims present.
- This also explains the old lesson "geometry is useless, raw dims win": we were measuring the wrong pairs.

**How:**
- Add a harness group: the 3 true-pair dots, cos and latents (9 columns).
- Second arm: Arsen's full block (49 dot + 49 cos + 49 latent + 14 norms).
- Keep the raw dims.
- Run the XGB config. Gate on fold 5 first: continue only if B beats A by more than 0.002, then run all 5 folds. Log the top-author vs rest split.
- Skip `missing_numeric`: it is already measured neutral (LOG 12:52, F1R_miss).

**Expected:** +0.003 to +0.015 CV (ESTIMATE from univariate evidence). This is the most promising untested lever.

### 4.4 Timestamp hygiene: ages instead of epochs

**What (VERIFIED on full train/test):**

| Column | Label AUC | Train-vs-test AUC | Test rows above train max |
|---|---|---|---|
| feature1 | 0.507 | 1.000 | 100% |
| feature58 | 0.546 | 0.536 | 12.6% |
| feature59 | 0.544 | 0.534 | 12.5% |
| age58 (days) | 0.546 | 0.512 | 0% |
| `d58_59 = feature58 − feature59/1000` (s) | **0.585** | 0.501 | 0% |

- feature58 is in seconds and feature59 in ms (97.7% of values above 1e11). feature57 is effectively in seconds (0.04% above 1e11). age57 has a median of about 405 days, so it looks like account age.

**How:** drop feature1/57/58/59 from base_numeric. Add age57/58/59 and d58_59 (formula in section 3). Keep feature3. Arm C (old features + d58_59 only) separates "new signal" from "drift removal". Judge on the fold mean and on fold 5, the forward-extrapolation fold.

**Why:**
- It removes a perfectly drift-identifying column (feature1).
- It stops 12.6% of test rows falling outside the range of 58/59.
- d58_59 is new, drift-free signal.

**Expected:** +0.000-0.002 CV, possibly more on public. Under 1h of work.

### 4.5 Counter ratios: the trimmed version only

Checked read-only on a 160k sample (`counter_ratio_check.py`). Only blocks 60 and 73 are real denominators (numerator ≤ denominator in 99% of rows).

| Ratio | AUC | Raw columns' AUC |
|---|---|---|
| f83/f73 | 0.646 | 0.513 / 0.555 |
| f80/f73 | 0.633 | |
| f84/f73 | 0.625 | |
| f70/f60 | 0.612 | |

Ratios correlate only 0.08-0.16 with the top features. What does not work:
- Blocks 86/99/167/180 are not denominators (f180 has a max of 5).
- The trend ratios i/(i+13) are all ≤ 0.518.

**How:** add `counter_rates24` = f61..72/(f60+1) and f74..85/(f73+1). Optional add-on: f155..166/(f154+1). Gate: fold 1 must move by at least +0.0005; then require at least +0.0005 on the fold mean with the sign holding on 4 of 5 folds.

**Expected:** +0.000-0.003. Do not copy all ~90 of Arsen's ratios blind.

### 4.6 Lag-pair diffs inside feature388-437

Checked read-only on 537k rows (`lagdiff_check.py`):
- Blocks 388-412 and 413-437 are copies offset by 28 columns.
- `feature399 ≥ feature427` in 100.00% of rows, so the left column is a longer-window cumulative and the right a shorter one.
- The diff is "activity in the gap window":
  - `diff(399,427)` AUC 0.609; `diff(398,426)` 0.610; `diff(397,425)` 0.600; `diff(396,424)` 0.593.
  - The single columns score only 0.50-0.53.
  - The diffs correlate 0.21-0.29 with f418 and keep 0.525-0.544 AUC within f418 deciles.
- Not general: `diff(586,606)` = 0.504, so restrict to the offset-28 family.
- Denominator recovery works for exact-rational columns only (feature330: 92.8% exact at `limit_denominator(200)` vs 2.8% for random values; median denominator 43). It does not work for 399/418.

**How:** a `lagdiff` group: d_k = f[k] − f[k+28] for k = 388..412, keeping those whose train univariate AUC beats both singles; plus a denominator column for rational columns only. Gate: at least +0.002 CV and positive on 4 of 5 folds.

**Expected:** +0.000-0.002. A warning applies: FE_F1_prod showed probe signal can vanish once the full numerics are present.

### 4.7 TabM-PLE as the NN leg (replaces the residual MLP)

**Recipe** (VERIFIED from Arsen's `tabm_train.py`):
- `TabM.make(k=16, n_blocks=3, d_block=256, dropout=0.15)`
- `PiecewiseLinearEmbeddings(compute_bins(100k fit rows, 16), d_emb=8, version='B')`
- AdamW, lr 1e-3, wd 0.01, batch 1024, `lr *= 0.8**max(0, epoch-3)`, patience 3
- per-member BCE; average the member sigmoids at inference
- Inputs: signed log1p, std floor 0.05, clip ±8, missing indicators for columns >1% null
- **Drop every categorical with more than 64 levels** (no user/item/author tables); drop raw epochs
- Second config: k32 / w384 / do .25 / wd .03 / lr 7e-4
- Raw-448-dim legs: non-activated PLE, w384, do .3, 16 or 48 bins
- Tried and rejected by Arsen: periodic embeddings, wider nets, target-aware bins, class weights

**Why our NN blend regressed:**
- NN v1's OOT by epoch was 0.827 / 0.807 / 0.762 / 0.734, yet the test model was refit for 2 epochs.
- It also carried a 421k-row user table that cannot transfer.
- TabM fixes both: no ID tables, and an exact-epoch refit. Better still, average the fold checkpoints and skip the refit.

**Gates:**
- one fold, best_epoch ≥ 2, standalone AUC ≥ 0.80;
- a fixed 0.6·XGB + 0.4·TabM blend at least +0.0008 over XGB on that fold;
- then the remaining folds.

**Expected:** about +0.0005-0.0012 in the blend (Arsen's only isolated number: +0.0011 on a 24h window). This turns the NN from a −0.008 drag into a small positive.

Compute note: our Modal T4 handles the rich-block config. The raw-448 leg is heavier, at tens of minutes per run.

### 4.8 Blend: fixed weights, multi-fold OOF, row-order assert

- Arsen did not use Caruana. His weights are hand-set on one 24h holdout, and the +0.0014 came from new model families, not from the selection method.
- Our phase-1 Caruana gave +0.0005 over near-clone LGBs.
- **How:**
  - greedy with replacement, ≤25 adds, probability averaging and also logit averaging (allowed: per-row monotone, not rank);
  - keep a leg only if removing it hurts on 4 of 5 folds;
  - assert that shuffling the test rows does not change the predictions.
- **Expected:** +0.0002-0.0008 by itself. Its main value is preventing a repeat of the 0.808 regression.

### 4.9 Downgraded: run only if time remains

| Idea | Verdict | Why |
|---|---|---|
| CatBoost leg, no IDs (depth 7, lr .04, l2 20, border 128, Plain, Bernoulli .8, one_hot_max_size 20, ctr_complexity 1, `has_time=True`) | low | no isolated gain anywhere. ShareChat's paper puts CatBoost 0.019 below its NN. CatBoost has 0 successful runs in our repo (dtype bug) |
| Intra-train time-consistency screen + early-vs-late adversarial check | low | mostly private-LB insurance. The likely catch (feature1, IDs) is already covered by 4.2/4.4 |
| SCARF-style contrastive aux loss on the NN (Layer 6, RecSys 2023 winner on ShareChat data: logloss XGB 0.3582 → 0.3297) | speculative | logloss on a different task, a big-Transformer budget, no AUC evidence. Only after TabM works |
| KMeans/kNN TE on embeddings | low | the KKBox +0.017 was measured without raw latents in the model; ours has them. The video-space kNN equals item TE with leakage risk |

---

## 5. Competition digest: what each similar competition teaches us

| Competition | Why similar | What won | What transfers to us |
|---|---|---|---|
| **This one** (Kaggle sharechat) | — | compliant: XGB d5 on row features (0.834) + TabM blend (0.835). Pack: request context | the whole of section 3 |
| **RecSys Challenge 2023** (ShareChat/Moj ads, 80 masked features) | same sponsor, same masking style | 1st Layer 6: Transformer on quantile-binned tokens + contrastive self-supervision (logloss 0.3297 vs tuned XGB 0.3582; XGB > LGB there too). 2nd Intel: GBDT + count encoding, train-fitted encoders only. 9th Upstage: frequency encoding, "denoising" of arithmetic-grid counters (6.265 → 6.219 NCE), adversarial-validation drop at AUC ≥ 0.75 | XGB ≥ LGB; NNs overfit after ~3 epochs unless regularised; validate on the last day and refit on all. The denoise trick does not apply directly (our values are float rates), except for exact-rational columns |
| **ShareChat FIRE'23 paper** (arXiv 2312.01760, not a challenge) | sponsor's own short-video ranker | MMoE 0.8096 vs CatBoost 0.7907 Video Play AUC; candidate·mean(history) dot features | sets expectations: row-level AUC ~0.81 is industry-level; dot features carry signal |
| **WeChat Big Data 2021/22** (Channels, feed embeddings) | short video + precomputed embeddings | DNNs with frozen embeddings, multi-K KMeans clusters, PCA for GBDT. Biggest LB levers were test-period counts and Word2Vec on test (banned for us) | embedding handling patterns; reminder that rec LBs get inflated by test context |
| **ICME 2019** (Douyin finish/like) | short-video engagement | DNN + GBDT with content embeddings | same lessons as WeChat |
| **RecSys 2020/2021** (Twitter, NVIDIA won both) | engagement prediction, BERT tokens | XGB + heavy OOF TE (smoothing w=20, time-split TE in 2021); NNs on BERT drove the ensemble (AP 0.319 → 0.337, not re-verified) | their biggest TE was user-level, and every 2021 test user was in train; only 6% of ours are, so it does not transfer. 32-d text means gave XGB no gain; embeddings went into NNs |
| **RecSys 2024** (Ekstra Bladet news, AUC) | AUC metric, impression context | Transformer + GBDT stack (+0.006 ensemble) | the organizer ablation is the best evidence that impression context is worth 0.02-0.12 AUC: our gap |
| **KKBox WSDM 2018** (AUC, user/song ids) | AUC, partly unseen users | 1st: all top features cross-row over train+test (banned). 8th ablation: counts +0.036, latent co-occurrence +0.037, clusters +0.017, bagging +0.004 | confirms the size of banned-context gains; the bagging gain is small |
| **Criteo / Avazu / Outbrain / TalkingData** (CTR) | high-cardinality ID CTR | FFM / GBDT→FFM on sparse IDs; count features over train+test; "feature engineering, not FFM, is key" | rare/unseen bucketing (<10 occurrences → one code); FFM is weak on dense data like ours |
| **Santander / IEEE-CIS / AmEx / Home Credit / Porto** (anonymized tabular) | masked columns, magic features | magic = cross-row (test counts, UID aggregates), mostly banned. Legal parts: diffs of lagged columns (AmEx), time-consistency screen (IEEE 1st dropped 19 of 242 features), a train-only DAE (small gain) | lag-pair diffs (4.6); time-consistency screen (4.9) |
| **Deep CTR benchmarks** (BARS, TabReD, TabArena, TabM) | model choice | architecture differences are ≤0.001-0.003 AUC (FinalNet 0.8154 vs DeepFM 0.8137 on Criteo); TabM / MLP-PLR at or near the top on time-split industrial data | don't spend hours on DCN/FinalMLP variants; TabM-PLE is the safe NN |

---

## 6. Tempting but banned or already dead (do not re-propose)

- Anything with request_id, slate, request size or within-request position/rank (section 1).
- Counts or aggregates over the test set; lag/lead over test rows; embeddings or SVD/Word2Vec/DAE fit on test; pseudo-labels; rank blending.
- User-ID TE or user memorisation: 99.3% of users are new, and user-embedding hashes match only 0.65% of test rows to train.
- Global or pre-split TE (leaks). Honest ID TE was −0.013 CV on LGB.
- Seed averaging as a gain source (+0.00006 public for Arsen).
- Full trend ratios i/(i+13) (≤0.518 AUC); ratios on blocks 86/99/167/180; `missing_numeric` (neutral); diff(586,606).
- Post-hoc logit adjustment or pos_weight "for AUC": a monotone shift, so AUC cannot change.

---

## 7. Open questions / not verified

1. **Do legal row columns proxy request context?** ANSWERED (follow-up check, 2026-11-23, details in `research/similar-competitions-review.md` §2): **no, essentially.**
   - Row-local XGB on hours 0-48 → 48-72: 0.82969.
   - Adding out-of-fold-predicted request-size and position proxies: 0.83051 (+0.0008).
   - Adding TRUE request size (banned, diagnostic only): 0.88452 (+0.0548). That reproduces the pack.
   - Within a request, feature1 (time) and feature5 (user) are constant on 100% of requests. So no position or session counter can exist at row level.
   - Request size is partly predictable from user-history columns (R² 0.307), but that is worth only +0.0008 AUC.
   - About 275 columns are user/request-level, i.e. constant within a request (incl. feature2-17, 60-153).
   - Conclusion: the ~0.05 is out of reach for compliant models; do not chase it.
2. **Are the true teams' compliant scores above 0.837?** Unknown: Kaggle shows only each team's best entry.
3. **What is the 0.88706 "Benchmark Submission"?** Unknown.
4. **Is the gain from 4.3 additive with raw dims at full scale?** Only univariate evidence so far. The first CV run decides.
5. **Exact public value of the XGB switch alone:** needs one human submission (4.1).
6. NVIDIA 2021 AP numbers, the KKBox +0.004 bagging figure, and the Home Credit kNN-target feature were not re-verified at source.

---

## 8. Sources (primary)

- Arsen notebook: https://www.kaggle.com/code/arsen123/sharechat-row-independent-verified-ensemble
- Arsen modules: https://www.kaggle.com/code/arsen123/sharechat-row-local-reproduction-modules (local copy: `others/arsen123/row-local-modules/`)
- Discussions 758071, 759267, 759936, 760657, 760704 (local: `inbox/discussions/`)
- Layer 6, RecSys 2023 1st: https://www.cs.toronto.edu/~mvolkovs/Recsys_2023.pdf
- Upstage, RecSys 2023 9th: https://ar5iv.labs.arxiv.org/html/2310.03778
- ShareChat FIRE'23: https://arxiv.org/html/2312.01760v1
- RecSys 2024 future-info ablation: https://arxiv.org/html/2409.20483v1 and https://speakerdeck.com/kfujikawa/enhancing-news-recommendation-with-transformers-and-ensemble-learning
- KKBox 1st code: https://github.com/lystdo/Codes-for-WSDM-CUP-Music-Rec-1st-place-solution
- KKBox 8th paper: https://web-ainf.aau.at/pub/jannach/files/Workshop_WSDMCUP_2018.pdf
- NVIDIA RecSys 2020/2021: https://github.com/NVIDIA-Merlin/competitions
- IEEE-CIS time-consistency: https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution
- AmEx 1st: https://github.com/jxzly/Kaggle-American-Express-Default-Prediction-1st-solution
- TabM: https://github.com/yandex-research/tabm · PLE: https://github.com/yandex-research/rtdl-num-embeddings
- TabReD: https://arxiv.org/html/2406.19380 · TabArena: https://arxiv.org/html/2506.16791v4
- LightGBM categorical guidance: https://lightgbm.readthedocs.io/en/latest/Advanced-Topics.html
