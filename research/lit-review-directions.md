# Literature Review — Directions for the ShareChat RecSys Endgame

_Agent: Muse (literature research line) · 2026-11-23 · Deadline: Wed 25 Nov 2026 23:59 IST_
_Method: Scholar-style search over arXiv / NeurIPS / ICLR / KDD / WWW proceedings and industrial write-ups (Meta, Google, Pinterest). Every direction below is row-local at inference and buildable in the remaining ~48h._

**Our situation in one paragraph.** P(watch) per impression, ROC-AUC, 1.5M rows, 5% positives. Raw pretrained embedding dims (7 user/video pairs × 32) carry most of the signal; IDs are high-cardinality but users are ephemeral (99.3% unseen after 36h); author+item target statistics transfer across time, user statistics do not. Naive target encoding failed publicly (leakage + drift). Current: GBDT public 0.816, NN (residual MLP + raw dims + entity embeddings + BPR aux) tail-OOT 0.827. The literature converges on the same story our EDA found — and prescribes the fixes below.

Ranking = expected value ÷ implementation cost inside 48h.

---

## #1 — Ordered / past-only target statistics for author & item (+ CatBoost as a native ordered-TS model)

**Paper.** Prokhorenkova, Gusev, Vorobev, Dorogush, Gulin — "CatBoost: Unbiased Boosting with Categorical Features", NeurIPS 2018. https://www.arxiv.org/pdf/1706.09516

**Core idea.** A target statistic computed from the whole training set is itself a model trained on the row it encodes — that is target leakage, and it produces a measurable *prediction shift* between train and test distributions. CatBoost's fix is the ordering principle: impose an ordering on rows; each row's statistic is computed only from rows *before* it; gradients are likewise computed with models that never saw the row (ordered boosting).

**Evidence.** The paper's analysis shows standard target statistics and standard boosting both suffer this shift, and ordered TS + ordered boosting beat XGBoost/LightGBM across their benchmark suite, with the largest margins exactly on high-cardinality categorical data.

**Why this is our #1.** It is the literature's direct diagnosis of our v2 failure: our TE was computed globally (and validated on a tail whose encodings had seen the tail), so OOT said 0.873 while public said 0.796. EDA-2 already showed author TE (early↔late corr 0.955) and item TE (0.984) are temporally stable — the signal is real, the estimator was wrong.

**Implementation here (row-local compliant).**
- Expanding-window TE: sort train by time; author/item encoding for a row = smoothed mean of *strictly earlier* rows only, `(sum + m·global_mean)/(count + m)`, m ≈ 100–300 (author has ~50 rows/author median mass; tune m on time-blocked CV). Test rows get the full-train map — a train-only statistic keyed by the row's own ID. Legal per organizer rulings.
- Add a second CatBoost zoo leg with native categorical handling (ordered TS is built in) on author/item/user-as-categorical — diversity leg even if LightGBM+manual TE wins.
- No user TE (see #3).

**Cost:** ~3–4h (feature builder + one LightGBM run + one CatBoost run, judged by the CV harness). **Expected gain mechanism:** recovers the author/item memorization signal that GBDT splits approximate poorly, without the leakage that killed v2. This is the single largest identified, fixable gap.

---

## #2 — Turn the NN into an ensemble of itself: TabM (parameter-efficient ensembling) + snapshot checkpoints

**Papers.** Gorishniy, Kotelnikov, Babenko — "TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling", ICLR 2025, arXiv:2410.24210. https://arxiv.org/abs/2410.24210 · Huang et al. — "Snapshot Ensembles: Train 1, Get M for Free", ICLR 2017, arXiv:1704.00109. https://arxiv.org/abs/1704.00109

**Core idea.** TabM: one MLP that internally behaves like an ensemble of MLPs (BatchEnsemble-style rank-1 adapters per member, most weights shared) and averages its members' predictions. On 46 tabular benchmarks TabM is the strongest tabular DL model tested, beating FT-Transformer and other attention/retrieval architectures — plain MLPs with ensembling beat architectural sophistication on tables. Snapshot ensembles: with a cyclic (cosine-restart) LR schedule, save the model at each cycle's minimum; the snapshots are diverse local minima and averaging them is a free ensemble.

**Evidence.** TabM's large-scale evaluation (46 datasets) puts it first among DL methods; its members are weak individually, strong collectively. Snapshot ensembles consistently beat the single model at literally zero extra training cost on CIFAR-10/100 and match independently-trained ensembles.

**Why here.** Our NN line is already the best single model (OOT 0.827) and its epoch curve showed exactly the pathology these two papers monetize: epoch 1 peaks, later epochs memorize (0.827 → 0.734). Checkpoint averaging was already on the NN v2 fix list — the literature says go further: (a) cosine-restart schedule with a snapshot per cycle (the "bad" later minima are ensemble members, not waste), (b) TabM head — BatchEnsemble adapters on the existing residual MLP, k=8–16 members, average member probabilities.

**Implementation.** Modal T4 run is 231s for the current NN; a TabM variant is a small code delta on `work/nn/` (adapter layers + member-averaged output) and snapshot saving is a scheduler callback. Judge members and the average separately in the CV harness; snapshots also feed the Caruana pool (#4) as near-free extra legs.

**Cost:** ~4–6h. **Expected gain mechanism:** variance reduction on the strongest leg + harvesting checkpoints we currently throw away. Tabular-DL ensembles of this type are worth roughly +0.002–0.006 AUC over the single net in the TabM benchmarks — at our margin, that is places on the board.

---

## #3 — Treat ephemeral IDs correctly in the NN: shrink/drop user, frequency-scale the rest

**Papers.** Ginart, Naumov, Mudigere, Yang, Zou — "Mixed Dimension Embeddings with Application to Memory-Efficient Recommendation Systems", ISIT 2021 (Meta/Stanford), arXiv:1909.11810. https://www.arxiv.org/pdf/1909.11810v1 · Qiu et al. — "The Evolution of Embedding Table Optimization and Multi-Epoch Training in Pinterest Ads Conversion", KDD 2025, arXiv:2505.05605. https://arxiv.org/pdf/2505.05605 · Rule of thumb (Google): embedding dim ≈ 6 × cardinality^0.25.

**Core ideas.** (a) Mixed dimensions: an ID's embedding dimension should scale with its *frequency* — popular IDs are under-parameterized and rare IDs waste parameters and memorize noise; MD embeddings improved Criteo CTR accuracy by 0.1% at half the parameters (and matched it at 16× fewer). (b) Pinterest's production lessons: multi-epoch training on ID tables overfits after epoch 1 (exactly our NN epoch curve); their working fixes are frequency-adaptive learning rates on embedding tables, filtering low-frequency IDs, stronger hashing, and embedding re-initialization between epochs.

**Why here.** Our user table is 421k rows for users who appear ~3.7 times and are 99.3% absent 36h later — a giant memorization surface that cannot pay off at test time and is the NN's main overfitting channel. Item (75k) and author (30k, one author = 44% of rows) are the opposite: frequent and temporally stable, so they deserve *more* capacity, not less.

**Implementation (all row-local).**
- User ID: drop the learned table; replace with a small hash bucket table (e.g. 2^14 buckets × dim 8) or drop entirely and let the pretrained user embedding pairs (which generalize to unseen users) carry the user side. A/B in CV.
- Item/author: mixed dimensions by train frequency — e.g. author dim 32 for the head, 16 mid, 8 tail; item dim 24/16/8 by frequency band; unseen → zero vector + a learned "unseen" embedding.
- Frequency-adaptive LR (scale per-row LR by 1/sqrt(freq)) or embedding dropout on item/author (drop p≈0.1) per Pinterest's regularization menu; keep 1–2 epochs max with snapshot averaging (#2).

**Cost:** ~3–5h inside the existing NN script. **Expected gain mechanism:** removes the largest variance source, redirects capacity to IDs that persist; Pinterest reports these changes as the difference between multi-epoch training hurting vs helping in production conversion models.

---

## #4 — Caruana greedy ensemble selection over the OOF pool (the zoo's endgame)

**Paper.** Caruana, Niculescu-Mizil, Crew, Ksikes — "Ensemble Selection from Libraries of Models", ICML 2004. https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf

**Core idea.** Build a *library* of many diverse models, then greedily build the ensemble: start empty, repeatedly add the model (with replacement — a model added twice counts double) whose addition most improves the ensemble's metric on a validation/OOF set. Selection with replacement yields integer weights; optimizing ROC area directly is supported and was one of their headline metrics.

**Evidence.** Across 7 problems × 10 metrics, ensemble selection beat the best single library model and beat bagging-style averaging; it is the algorithm AutoGluon still ships as its weighted-ensemble layer two decades later.

**Why here.** The human's strategy is already "ensemble spam + diversity analysis" — Caruana is the principled version of hand-picking blend weights, and it consumes exactly what our CV harness produces (per-fold OOF predictions). It also automatically does the right thing with correlated legs (v1↔local1 corr 0.98 get one effective vote) and with snapshots (#2) and the CatBoost leg (#1) as library members. Guardrail from the paper's lineage: run selection on OOF predictions from time-blocked folds, and cap iterations (~25–50 adds) to avoid hill-climbing noise on the selection set; sanity-check the chosen set on the untouched tail-OOT.

**Implementation.** Once every zoo/NN leg emits OOF + test predictions in the standard format: greedy loop in numpy (minutes), weights = counts/iterations, final submission = weighted probability average (rank transforms are banned — probability averaging only, which is what Caruana prescribes anyway). Report per-leg Q-statistic/correlation matrix alongside, per the human's diversity requirement.

**Cost:** ~2h once OOF files exist. **Expected gain mechanism:** converts a pile of 0.82-ish legs into one combination that is provably (on OOF) better than any member; historically +0.003–0.010 AUC over the best single model when the library is genuinely diverse.

---

## #5 — Explicit crosses between the matched embedding pairs: a DCN-v2 branch on the NN

**Paper.** Wang et al. (Google) — "DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems", WWW 2021, arXiv:2008.13535. https://arxiv.org/abs/2008.13535 (see also Naumov et al., "Deep Learning Recommendation Model for Personalization and Recommendation Systems", 2019 — DLRM's explicit pairwise dot-product interaction layer, the same family.)

**Core idea.** An MLP *can* learn feature crosses but does so inefficiently; DCN-v2 adds cross layers `x_{l+1} = x_0 ⊙ (W_l x_l + b_l) + x_l` that explicitly construct bounded-degree (order l+1) multiplicative interactions in parallel with the deep tower. Deployed across Google's web-scale ranking systems with significant offline and online gains; beats DeepFM/DLRM-style baselines on Criteo in their study.

**Why here.** Our strongest features are 7 *matched* pairs: user embedding i and video embedding i live in the same space, so the scientifically interesting quantities are per-pair products/gates (does this user's taste dimension k fire on this video's dimension k?) — EDA found pair dot/cos summaries weak individually and the raw dims strong in aggregate, i.e. the interaction structure is there but a plain MLP is spending capacity to rediscover it. A cross network over the 14 pair-vectors (plus the dense projection) hands it the multiplicative structure directly. Note EDA-2's warning that some geometry features are author-confounded — the cross branch should sit alongside, not replace, the author features.

**Implementation.** NN v3: stack the 14×32 pretrained vectors + bottom-MLP dense vector into x_0 (dim ~512), 2–3 low-rank cross layers (DCN-Mix style, rank 32, to keep the Modal run in minutes), parallel residual MLP tower, concat → head. Everything is a function of the single row. Judge against NN v1/TabM in CV; if it wins, it also enters the Caruana library as a structurally distinct leg.

**Cost:** ~5–7h (new branch + tuning one or two knobs). **Expected gain mechanism:** explicit second/third-order crosses on the features that carry the signal; DCN-v2's production evidence is the strongest industrial endorsement available for exactly this dense+sparse shape.

---

## #6 — Optimize the metric we are scored on: upgrade the pairwise aux loss (DAM-style)

**Papers.** Ying, Wen, Lyu — "Stochastic Online AUC Maximization", NeurIPS 2016 (pairwise squared loss reformulated as a stochastic saddle-point problem, O(1) per example). https://proceedings.neurips.cc/paper/2016/file/c52f1bd66cc19d05628bd8bf27af3ad6-Paper.pdf · Liu, Yuan, Ying, Yang — "Stochastic AUC Maximization with Deep Neural Networks", 2019 (the Deep AUC Maximization line implemented in LibAUC).

**Core idea.** BCE optimizes calibration-flavored likelihood; AUC only cares about pairwise ordering. The DAM formulation turns pairwise AUC risk into a min-max problem trainable by SGD on single examples, and in-batch pairwise losses (our current BPR aux is the simplest member of this family) are its cheap approximation. At 5% positives, batches contain few positives, so pair mining matters: construct each batch with a guaranteed positive quota and weight hard pairs.

**Implementation.** Keep BCE as the anchor (keeps probabilities blendable), grid the aux weight {0.1, 0.3, 1.0} × {BPR, pairwise squared-hinge} in CV; add positive-stratified batching (≈25% positives per batch, sample weights corrected so the BCE anchor stays honest). **Related imbalance note:** post-hoc logit adjustment (Menon et al., ICLR 2021) is a *monotone* shift — it cannot change AUC at all, so skip it for this metric; focal loss/pos_weight only help insofar as they change the optimization path, which the pairwise loss already targets directly.

**Cost:** ~2–3h of loss-function variants on the Modal loop. **Expected gain:** small but real (+0.001–0.003 typical when BCE-only is replaced by a ranking-aware objective on imbalanced ranking tasks), and it stacks with #2/#5 since it is orthogonal to architecture.

---

## #7 — Recency weighting + forward-chaining validation discipline (process direction)

**Sources.** RecSys 2025 — "Time to Split: Exploring Data Splitting Strategies for Offline Evaluation of Sequential Recommenders" (global temporal splits vs leave-one-out; split choice changes model rankings). https://arxiv.org/html/2507.16289v1 · Standard concept-drift practice: exponential recency weights w = exp(−λ(T−t)).

**Core idea.** With ephemeral users and drifting item/author rates, (a) any validation that mixes time (random K-fold) systematically overstates ID-feature value — our v2 OOT-vs-public gap is the textbook symptom; (b) the final fit should weight recent rows more, because test is the *next* 72h, not a random 72h.

**Implementation.** CV harness stays 5 time-block folds + tail-OOT (already the design — enforce it for *every* leg, no exceptions for "quick checks"); final models get an exponential recency sample-weight with half-life ∈ {24h, 48h, ∞} chosen on the folds. GBDT: `sample_weight` in LightGBM/CatBoost; NN: weighted sampler. Cost ~1–2h total. **Expected gain:** mostly insurance — it stops us selecting drift-fragile configs — plus a small genuine gain when author/item rates drift within the window.

---

## Explicitly rejected (and why)

- **Random K-fold anywhere near ID features** — leaks future identity statistics into validation; the RecSys'25 split study and our own v2 collapse both condemn it.
- **User target encoding / user memorization features** — 99.3% of test-window users are unseen; EDA-2 measured the transfer failure directly. (Literature agrees: Pinterest filters low-frequency IDs rather than memorizing them.)
- **Post-hoc logit adjustment / prior correction for AUC** — monotone transform, AUC-invariant by definition (Menon et al. is about balanced error, not ranking).
- **Full FT-Transformer over all ~585 numerics** — quadratic attention cost, and TabM's 46-dataset study found attention architectures do *not* beat ensembled MLPs on tables; poor value inside 48h.
- **Anything slate/session/request-context** — banned by the organizers and unavailable at serving; several top-of-board scores look like they use it and face the compliance re-run.
- **Bigger single GBDT tuning (Optuna) before #1–#4** — the human's plan already puts HPO last; the zoo's variance across configs is smaller than the gaps these directions attack.

## Suggested 48h sequencing

1. Now: #1 (ordered TE features + CatBoost leg) and #3 (NN ID surgery) in parallel — both feed everything else.
2. Next: #2 (TabM/snapshots on the fixed NN) and #6 (loss grid) on the Modal loop.
3. Then: #5 (DCN-v2 branch) as the last new architecture.
4. Final 12h: #4 Caruana selection over all OOF legs, #7 recency-weighted final refits, HPO only if a single config dominates.
