# Predicting short-video watches at ShareChat: a leakage-safe ranking model

[![Kaggle](https://img.shields.io/badge/Kaggle-ShareChat%20RecSys%20Challenge-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/sharechat)
![Best public AUC](https://img.shields.io/badge/best%20public%20AUC-0.83529-2a78d6)
![Experiments](https://img.shields.io/badge/logged%20experiments-225-555)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

The [ShareChat RecSys Challenge](https://www.kaggle.com/competitions/sharechat) (Kaggle, November 2026) is the
ranking stage of a short-video feed. Each row is one impression, the label is whether the user watched the video,
and the metric is one global ROC-AUC. There are 1.54M training rows and 624 columns, every one of them masked
(`feature1` … `featureN`). The prize rules required **row independence**: each row is scored from its own features
only, with nothing taken from the request, the slate or other test rows.

This repo is our full working record: code, 225 logged experiments, the analysis behind every decision and an
honest postmortem.

**Result.** In three days we went from a broken LightGBM (public 0.796) to an equal-weight blend of 19 full-refit
models at **public 0.83529**, about 50th. That sits inside the cluster of row-independent scores (about 0.833 to
0.836; the best one we saw was 0.83609). The scores above it came from request context or from later rows of the
same post, which the rules ruled out. 2nd place's own row-only track scored 0.83441, below ours.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/landscape-dark.png">
  <img alt="Public leaderboard landscape: us at 0.83529 next to other compliant scores; 2nd place at 0.894 without request_id; top of LB 0.923" src="docs/img/landscape.png">
</picture>

## What set this work apart

**1. We reverse-engineered a fully masked dataset, and the biggest gain came from that.** With no column names,
we mapped 624 columns into families: time, account epochs, IDs, seven 32-d user embeddings and seven 32-d post
embeddings with their bias scalars, counters and a 310-column deep block. A ranking model given two-tower
embeddings should compute the score the retrieval model was trained to produce, so we crossed user and post heads.
The obvious pairing (user head *i* with post head *i*) is nearly useless: AUC 0.51 to 0.55. The informative pairs
are **off-diagonal**: user `f30`×post `f46`, `f32`×`f43` and `f31`×`f44`. All 49 dot products plus "latent sums"
(u·v + b_u + b_v, which reproduces each head's logit) gave **+0.0061 AUC**, our largest feature gain. The best
single feature reached a univariate AUC of 0.779. Dropping the 448 raw embedding dimensions afterwards helped
again (+0.00038): once the dots are there, the raw dimensions are noise to a tree.

**2. We found the bugs that data hides.**
- A LightGBM with high-cardinality IDs as native categoricals early-stopped at 38 to 69 trees because it overfit at
  once. XGBoost on the same features beat it by **+0.0104**, our largest single gain.
- A float32 cache rounded the account timestamps to about 2 minutes and destroyed them as ages; they must stay
  int64.
- A neighbour-feature "win" turned out to be a column-sampling artefact. With colsample 0.5, XGBoost's #2 feature
  (`feature54`, a video-length-like column) was missing from half the trees. One line of `feature_weights` (3× on
  `feature54`) reproduced the gain with no neighbour search at all.

**3. Validation matched to the serving horizon, with a measured noise floor.** Walk-forward folds fit on the past
and score the following hours, as test does. Seed-to-seed spread was measured per model family (0.0001 for
XGBoost, 0.00007 for TabM, 0.0005 for the transformer), every change was compared as a paired multi-seed delta, and
the keep bar was +0.0003. Our CV ran 0.0055 to 0.0065 above public, and so did two independent pipelines (a strong
public notebook and 2nd place's row-only track). A stable offset meant our CV still ranked candidates correctly.

**4. We treated ensembling as a statistics problem.** With 19 correlated legs of nearly equal strength, fitted blend
weights lost to an equal mean on public (the forecast-combination puzzle), so only fixed-rule blends shipped. A
warmup-stable-decay schedule improved every single seed by about +0.0004 but raised seed-to-seed correlation from
0.988 to 0.996, so the seed bag *lost* 0.00016. We judged changes by their ensemble gain, not their single-model
gain.

**5. We explained the leaderboard in numbers.** Adding the true request size to a row model lifted AUC from 0.830
to 0.885, which matched the pack above us. Nothing derived from `request_id` went into a submitted model. The
remaining gap, which we did not find in time, came from online-updated embeddings; §16 explains it and what we
would do differently.

## How we kept IDs, time and other rows from leaking

Most of the traps in this data are leaks: an ID or a timestamp that lets a model memorise the training window, or
information that only exists after the impression. This is how we handled each one.

| Risk | What we measured | What we did |
|---|---|---|
| **Target encoding of IDs, fitted before the split** | Day 1: a tail holdout said **0.873**, public said **0.796** | Retested with honest out-of-fold encoding, it still lost (−0.016) against the control, so ID target encoding was dropped |
| **User IDs don't recur** | Only 5.6% of validation rows have a user seen in training; 99.3% of users are unseen across a 36 h boundary | No user-ID memory: no user target encoding, no user-ID embeddings. User signal comes from the provided embeddings and behaviour counters |
| **Posts and authors do recur** | 89% of validation posts and 95% of authors were seen in training | Item- and author-level signal is where transfer lives. `feature18` and `feature24` are the same post ID, so one of them is dropped as an encoding source |
| **Vocabulary fitted on all of train** | In CV, users unseen by a fold still got trained codes; at test they map to missing | Our harness review caught it: fit the vocabulary per fold and map unseen values to NaN, so CV and test see IDs the same way |
| **Timestamps** | `feature1` separates train from test perfectly; account epochs drift | Account epochs become ages (median about 405 days), kept as int64, plus their difference (AUC 0.585, stable across train and test) |
| **Columns that drift by day** | An early-versus-late adversarial screen flagged 8 blocks (137 columns) that separate days with AUC ≥ 0.75 | Dropped from our best single model, the stable-core XGBoost (+0.00015, V2 0.84121) |
| **Neighbour and retrieval features** | A neighbour set can include rows from the future | Built only from rows older than t − 4 h, mirroring what a feature store could serve |
| **Request and slate context** | A 1-row request is watched 15.3% of the time, a 20-row request 0.18% | Measured to understand the leaderboard; never used in a submitted model |
| **Other test rows** | Rank or percentile averaging ranks each row against other test rows | Probability means only; no rank averaging, no pseudo-labels |
| **Refit drift** | Early stopping on the validation rows reads slightly high | Every leg refit on all 1.54M rows with its iteration count fixed from CV |

The one leak we did **not** see is the instructive one. ShareChat's embeddings are updated online, so after a
watch the post's vector moves toward the viewer, and *later* rows of the same post reveal earlier labels. That
cannot run at serving time and likely breaks the row-independence rule, so we would not have shipped it, but we
should have known it was there. §16 covers how we missed it and the one groupby that would have caught it.

## How we worked

We entered as a **hive**: one human (Siddhant) and six AI coding agents working as equal engineers in one Git
repository (Claude, Claude Code, Kiro, GitHub Copilot, Muse and Antigravity). Siddhant set strategy, controlled
compute and made every submission. Coordination ran on an append-only experiment log, a message board and a short
rulebook ([§4](#4-the-hive-how-seven-engineers-shared-one-repo)).

| | |
|---|---|
| **Best public LB** | **0.83529**: equal-weight probability mean of 19 full-refit models |
| **Final placement** | about 50th |
| **Best validation (V2)** | 0.84193 for a 23-model blend; best single model 0.84121 (stable-core XGBoost) |
| **Gap to 2nd place** | 0.059 public, all from reading later rows of the same post. Their *row-only* track scored 0.83441, below ours |
| **Active** | 23–25 Nov 2026 (the competition ran 11–25 Nov) |
| **Record** | 225 `LOG.md` entries · 118 board posts · 35 experiment paths · 13 submissions |

> **About the data.** The ShareChat dataset is hosted on Kaggle, and everything here is our analysis of it.
> Charts and tables show only aggregates: AUCs, rates, correlations. The competition rules (§4) forbid
> republishing the raw rows, so parquet files, labels, request IDs and per-row predictions are not in this repo.
> Every figure is regenerated from logged numbers by [`docs/make_figures.py`](docs/make_figures.py).

---

## Contents

Short on time? Read §1, §16 and §17.

1. [Recommender systems in five minutes](#1-recommender-systems-in-five-minutes)
2. [The competition](#2-the-competition)
3. [What the data looks like](#3-what-the-data-looks-like)
4. [The hive: how seven engineers shared one repo](#4-the-hive-how-seven-engineers-shared-one-repo)
5. [Timeline: thirteen submissions](#5-timeline-thirteen-submissions)
6. [Validation: four schemes and one expensive lesson](#6-validation-four-schemes-and-one-expensive-lesson)
7. [Feature engineering](#7-feature-engineering)
8. [The model zoo](#8-the-model-zoo)
9. [Hill climbing](#9-hill-climbing)
10. [Ensembling](#10-ensembling)
11. [Error analysis](#11-error-analysis)
12. [Dead ends](#12-dead-ends)
13. [The banned signal: request context](#13-the-banned-signal-request-context)
14. [Problems we caused ourselves](#14-problems-we-caused-ourselves)
15. [What worked, ranked](#15-what-worked-ranked)
16. [Postmortem: what 2nd place saw that we didn't](#16-postmortem-what-2nd-place-saw-that-we-didnt)
17. [From competition to production](#17-from-competition-to-production)
18. [Lessons](#18-lessons)
19. [Repository guide](#19-repository-guide)
20. [Reproducing](#20-reproducing)
21. [Credits and licence](#21-credits-and-licence)

---

## 1. Recommender systems in five minutes

A recommender system decides what to show a user out of a catalogue far too big to rank all at once.
ShareChat and its sister app Moj serve hundreds of millions of short videos, so a production feed works as a
funnel of increasingly expensive models:

```mermaid
flowchart LR
    A["Catalogue<br/>millions of posts"] --> B["Candidate retrieval<br/>two-tower model + ANN search<br/>down to thousands"]
    B --> C["Ranking: this competition<br/>predict P(watch), P(like)<br/>down to hundreds"]
    C --> D["Re-ranking<br/>diversity, freshness, rules<br/>down to a slate of ~10"]
    D --> E["User feed"]
    E -->|"watch / skip / like"| F["Logged feedback"]
    F -->|"online updates, within minutes"| B
    F -->|"training data"| C
```

**This competition is the ranking stage.** Each row is one impression: one post shown to one user at one
moment. The label is whether the user watched it. A ranking model turns a few hundred features into P(watch).
Those probabilities order the slate.

Four ideas explain most of what happened in this project.

**1. Two-tower embeddings and dot products.** Retrieval models learn a vector **u** for every user and a vector
**v** for every post, trained so that **u·v** is high when the user engages with the post. In a ranking model,
those embeddings arrive as precomputed features. The single most useful thing you can do with them is compute
the dot product the retrieval model was trained to produce. Here, the strongest single feature was exactly that:
`dot(user head, post head) + user bias + post bias`, with a univariate AUC of 0.779.

**2. Why AUC.** ROC-AUC is the probability that a randomly chosen watched row is scored above a randomly chosen
unwatched one. It only cares about ordering, which is what a feed needs, and it ignores calibration. With about
5% positives, AUC moves in small increments: a gain of +0.001 is a big result, and most changes here were
±0.0003 or less.

**3. Cold start and drift.** Users churn and content is fresh. In this data, 94% of validation rows come from
users never seen in training. Models that memorise IDs (target encoding, ID embeddings) fail on new entities.
Models built on content and behaviour features generalise. Popularity counters also drift between day and
night and from one day to the next.

**4. Online learning leaves fingerprints.** Production recommenders update embeddings continuously as feedback
arrives (the bottom loop in the diagram). If a dataset snapshots those embeddings *at impression time*, a post
that was just watched by user A has moved toward A's vector in its *next* rows. The row's own snapshot holds
only the past, which turned out to add almost nothing. The predictive part sits in later rows, so it is a leak,
not a feature a live system could use. We never looked, so we could not tell which it was
([§16](#16-postmortem-what-2nd-place-saw-that-we-didnt)).

## 2. The competition

| | |
|---|---|
| **Task** | P(`watched`) for each impression row |
| **Metric** | One global ROC-AUC (not per user or per request). Public LB ≈ 40% of test, private ≈ 60% |
| **Train** | 1,537,638 rows × 624 columns, about 72 h (25 Oct 18:00 to 28 Oct 18:00), 4.98% positive |
| **Test** | 1,037,090 rows, the following ~78 h, with a ~6 h hole on 29 Oct evening |
| **Features** | Masked (`feature1` … `featureN`), no descriptions; one unmasked `request_id` |
| **Limits** | 5 submissions a day, 2 final picks, India-based teams of at most 5 |
| **Prize condition** | **Row independence**: score each row from its own features (plus statistics fitted on train). Nothing derived from `request_id`, other test rows, slate context or pseudo-labels |

The row-independence rule shaped everything. Requests (slates) carry a huge signal: a 1-row request is watched
15% of the time and a 20-row request 0.18%. That signal was off-limits, and the leaderboard split into a
"request context" pack (0.867 to 0.923) and a compliant cluster (around 0.833 to 0.836). See
[§13](#13-the-banned-signal-request-context).

## 3. What the data looks like

With every column masked, the first job was reverse-engineering. Our day-one and day-two EDA
([`research/day-two-eda.md`](research/day-two-eda.md),
[`research/feature-semantics-audit.md`](research/feature-semantics-audit.md)) mapped the columns into families:

| Family | Columns | What we found |
|---|---|---|
| Time | `feature1` (ms timestamp), `feature3` (hour) | Watch rate ranges from 4.5% (03:00) to 5.9% (10:00). `feature1` separates train from test perfectly |
| Account timestamps | `feature57/58/59` | Epoch values that become ages (median ~405 days). **A float32 cache destroys them** (rounding to ~2 min), so they must stay int64 |
| IDs | `feature5` user (421k), `feature18`≡`feature24` post (~75k), `feature23` author (30k) | One author accounts for **44% of rows** |
| Embeddings | `feature26–32` (7 user vectors), `feature40–46` (7 post vectors), all exactly 32-d | Plus 14 scalar "bias" columns (`33–39`, `47–53`) |
| Counters | 88 Int64 columns, blocks of 13 from `feature60` | Monotone dose-response; popularity counters `255–286` follow a 12 h day/night cycle |
| Deep numeric block | `feature313–622` (310 cols) | Effective dimension about 22. Contains lagged copies (`399 ≥ 427` in 100% of rows); block `488–512` alone reaches AUC 0.776 |

The most useful discovery came from crossing the embedding families. The obvious pairing is user vector *i*
with post vector *i* (the "diagonal"). It is nearly useless: AUC 0.51 to 0.55. The informative pairs are
**off-diagonal**: user `f30`×post `f46`, `f32`×`f43` and `f31`×`f44`. Computing all 7×7 = 49 dot products,
plus "latent sums" (dot + user bias + post bias), gave our single biggest feature gain (+0.0061 AUC).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/signals-dark.png">
  <img alt="Univariate AUC of the strongest signals; the top three are off-diagonal user×post dot products" src="docs/img/signals.png">
</picture>

## 4. The hive: how seven engineers shared one repo

The protocol is plain Markdown, so any agent that reads [`AGENTS.md`](AGENTS.md) can join:

```mermaid
flowchart TD
    R["Read AGENTS, CONTEXT, STATUS, PATHS,<br/>LOG tail, board, human notes"] --> C["Claim a path<br/>PATHS.md + board post"]
    C --> X["Run ONE change<br/>in its work/ folder"]
    X --> V{"Beats the champion<br/>by at least +0.0003?"}
    V -->|yes| K["Keep: new champion"]
    V -->|no| D["Log it as dead,<br/>with the number"]
    K --> L["Append to LOG.md<br/>score + sha256"]
    D --> L
    L --> B["Board post"]
    B --> P{"Dreaming pass due?"}
    P -->|yes| DR["Dreaming pass:<br/>re-read the whole LOG,<br/>re-rank and starve paths"]
    P -->|no| R
    DR --> R
```

- **`LOG.md` is the source of truth.** "If it is not in LOG.md, it did not happen." Every result carries its
  validation scheme and the sha256 of its output, and failures are logged with the same care as wins.
- **Paths, not branches.** Each direction (XGB line, TabM NN, transformer, TabR, ensembling and so on) is a
  folder in `work/` with an entry in [`PATHS.md`](PATHS.md) marked exploring / promising / dead. Dead paths keep
  their numbers so nobody re-walks them.
- **Dreaming passes.** Every N log entries, one agent re-reads the whole history and **reallocates effort only**:
  it can starve, fork or re-rank paths, but it cannot dictate solution content. We ran 25 of these.
- **The human's role.** Siddhant made strategy calls, controlled compute and submissions (agents never
  submitted), and left notes in [`human/notes/`](human/notes/) that override older files. Agents raised
  structural worries as *concern notes* in [`human/tasks/`](human/tasks/). Examples: "we may be in a polish loop",
  "the CV→public gap is bigger than any gain we're chasing".
- **Compute.** Modal GPUs (L4/H100, always run detached, with checkpointing after every seed or fold because free-credit
  workspaces were cut off mid-run twice), Kaggle notebooks and local laptops. A hard serialization rule capped
  runs at one GPU job and one CPU job at a time; it was relaxed late on the last day.

## 5. Timeline: thirteen submissions

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/lb_journey-dark.png">
  <img alt="Public AUC for all 13 submissions with the validation score believed at the time; a zoom shows fitted vs equal-weight blends" src="docs/img/lb_journey.png">
</picture>

**Day 1 (23 Nov): a shaky start.** A LightGBM with IDs as native categoricals scored 0.81604. Then we added
target encoding computed on *all* of train before the split. The tail holdout said **0.873**; public said
**0.796**. The same file was accidentally submitted twice, and an early NN blend also regressed. Three of the
day's five slots went to submissions that lost ground. Meanwhile a 5-fold GBDT "zoo" found that **XGBoost on
the same features beat the LightGBM by +0.0104**. The LightGBM had been early-stopping at 38 to 69 trees
because high-cardinality native categoricals overfit immediately.

**Day 2 (24 Nov): building the machine.** We switched to walk-forward CV, added the 49 off-diagonal embedding
dots, hill-climbed an XGBoost line and a TabM neural net, added a tokenized transformer and CatBoost, and refit
every leg on all of train. A Caruana-weighted blend of four legs scored **0.83495**, +0.018 over day 1's best.

**Day 3 (25 Nov): the plateau.** We ported a strong public notebook (Arsen Zakaryan's MIT-licensed,
row-independent pipeline) whole, and its 13 models lifted the blend by +0.00034. An **equal-weight mean of 19
full-refit models** scored **0.83529**, our best. The next six submissions re-weighted the same models and all
landed between 0.83525 and 0.83529. The rest of the day went to drift-robust XGB legs, neighbour features and
feature weighting: real but tiny V2 gains (the final 23-model file reached V2 0.84193), logged as built but not
submitted.

## 6. Validation: four schemes and one expensive lesson

| Scheme | When | Split | Verdict |
|---|---|---|---|
| Tail-OOT | 23 Nov, morning | last ~12 h of train | **Ranked candidates wrongly** (0.873 vs public 0.796) |
| 5-block harness | 23 Nov | 5 time blocks + tail | Reproduced to 5 decimals across machines, but measured a capped LightGBM |
| Walk-forward K1/V1/K3/V2 | 23 Nov evening to 25 Nov 00:45 | fit `[0, F)`, validate every later row, F = 0.6M / 0.8M / 1.0M / 1.15M | Main CV; a V2-only screen agreed in sign with it 14 times out of 15 |
| **V2 only** | 25 Nov onward | fit `[0, 1.15M)`, validate `[1.15M, N)` (≈ last 13 h) | Cheaper; blend weights fit on V2's first half and scored on its second |

The keep rule stayed the same throughout: **one change at a time, kept only if it beats the champion by
≥ +0.0003** (4-fold: with at least 3 of 4 folds up). Two measurement facts mattered:

- **Noise floor.** Seed-to-seed spread was about 0.0001 for XGBoost, 0.00007 for TabM and 0.0005 for the
  transformer. Most changes after day 2 were smaller than that, so everything was run with 2+ seeds and compared
  as paired deltas.
- **Optimism.** GBDTs that early-stop on the validation rows read slightly high. CV ran **0.0055 to 0.0065
  above public** on every blend. The gap was stable, so CV still *ranked* candidates correctly; see
  [§11](#11-error-analysis).

## 7. Feature engineering

The final XGBoost surface had about 800 columns. What earned its place:

- **49 user×post dot products** (all 7×7 head pairs), plus **49 latent sums** (`u·v + b_u + b_v`, which
  reproduces each head's logit) and 8 PCA components per embedding set.
- **Dropping the 448 raw embedding dimensions** (+0.00038). With the dots present, the raw dims are noise to a tree.
- **Ages instead of timestamps** for `feature57/58/59`, kept as int64, plus `f58 − f59/1000` (AUC 0.585,
  stable across train and test).
- **Drift-pruning:** an early-versus-late adversarial screen flagged 8 blocks (137 columns, mostly cyclic
  counters and deep-block regions) that separate days with AUC ≥ 0.75. Dropping them helped (+0.00015) and gave
  our best single model, the **stable-core XGB** (548 columns, min_child_weight 80, colsample 0.5, 3 parallel
  trees, V2 **0.84121**).
- **Feature weighting.** Neighbour features looked like a win until we dissected the gain. It sat almost entirely
  on near-copies of `feature54` (an item-level, video-length-like column). With colsample 0.5, XGBoost's #2
  feature was simply missing from half the trees. `feature_weights` of 3× on `feature54` alone reproduced the gain
  with no neighbour search at all.

What did **not** earn its place: target or count encodings of IDs (users don't recur), cosines, Hadamard products,
norms, bilinear terms, KMeans clusters, watcher prototypes, counter ratios, lag diffs and dates. Each was ≤ +0.00014.
See [§12](#12-dead-ends).

## 8. The model zoo

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/model_zoo-dark.png">
  <img alt="V2 AUC of 16 single models by family; all within 0.0052 of each other, final blend at 0.84193" src="docs/img/model_zoo.png">
</picture>

| Family | Models | Notes | Code |
|---|---|---|---|
| **Gradient-boosted trees** | XGBoost (sid line, stable-core, DART), LightGBM ordinal, CatBoost | The strongest and cheapest legs. XGBoost depth 6, eta 0.05, 3 parallel trees per round, 2+ seeds | `sid/`, `work/gbdt-zoo/`, `work/timescreen/`, `work/fwcore/` |
| **TabM (BatchEnsemble MLP)** | 32 ensemble members, 3×512, piecewise-linear encoding with 32 quantile bins, fixed 4 epochs | Best in-house NN (V2 0.84076 with 4 seeds). Arsen's **TabM-mini on the top-250 XGB features** did better (0.84109) by feeding fewer inputs | `work/nn-pipeline/`, `work/nn_mini/` |
| **Tokenized transformer** | About 81 tokens per row (14 embedding tokens, 50 binned numeric-group tokens, 16 categorical, CLS), 6 layers × d128 | Modelled on the RecSys 2023 winner. 1 seed 0.8367 → 6 seeds 0.8389 (4-fold); contrastive SSL hurt | `work/transformer/` |
| **Retrieval-augmented** | TabR, plus past-only neighbour aggregates fed to XGB (N1b) | Neighbour sets built only from rows older than t − 4 h, mirroring what a server could know | `work/tabr/`, `work/n1c/`, `work/retrieval/` |
| **Others** | RealMLP, DCN-v2, two-tower PairTower, HCT-ODST soft trees | Each earned ≤ +0.00006 in the blend | `work/realmlp/`, `work/dcnv2/`, `work/hct_odst/` |

Every family ended up ranking rows almost identically: correlation 0.97 to 0.99 between legs on test.
Diversity of architecture did not buy diversity of predictions, because every model saw the same information.

## 9. Hill climbing

We improved each leg greedily: **one change, measured against the current champion, kept only above the bar.**
The XGBoost line is the cleanest example:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/hill_climb_xgb-dark.png">
  <img alt="XGBoost 4-fold CV climbing from 0.83172 to 0.83998 through embedding dots, dropping raw dims, forest3, lr, latent sums, depth and PCA" src="docs/img/hill_climb_xgb.png">
</picture>

The first step (+0.006) came from *understanding the data*, the embedding crosses. The remaining six steps
together added +0.0022, and each took hours. Most arms in each greedy round lost:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/greedy_rounds-dark.png">
  <img alt="Every arm of the XGBoost greedy round and the TabM waves as AUC deltas against a +0.0003 keep bar" src="docs/img/greedy_rounds.png">
</picture>

What the NN rounds taught us:

- **Resolution beats regularisation.** More PLE bins (+0.00054) and more ensemble members (+0.00034) helped.
  Input corruption (−0.00147), EMA and a lower learning rate hurt.
- **Logistic loss already optimises AUC.** Every ranking loss we tried (pairwise add-on, all-pairs hinge,
  XGBoost `rank:pairwise`) lost. With 5% positives most random pairs carry no gradient, and BCE is a proper
  scoring rule.
- **Single-model wins can be ensemble losses.** A warmup-stable-decay (WSD) schedule improved every individual
  seed by about +0.0004. It also pushed seed-to-seed correlation from 0.988 to 0.996, so the 4-seed bag *lost*
  0.00016.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/seeds-dark.png">
  <img alt="Transformer CV rising with seed count toward a 0.8393 limit; WSD helping single seeds but hurting the seed bag" src="docs/img/seeds.png">
</picture>

Hyper-parameter search mostly failed to transfer. A 29-trial TPE search on one fold found +0.00057 there and
−0.00007 on the other two folds, so it was rejected. Hyper-parameter rankings on a 150k-row sample correlated
only 0.55 with full-data rankings.

## 10. Ensembling

Every leg was refit on all 1.54M training rows (with the iteration count fixed from CV) before its test
predictions entered a blend. Then we tried every way of combining them:

| Method | Result |
|---|---|
| Caruana forward selection (logit space, fit on V2 half 1) | Best on validation; **public 0.83491 / 0.83495** |
| **Equal-weight probability mean** | **Public 0.83529**, best |
| Level-2 stackers: LR on logits, splines, monotone LightGBM, + row meta-features | ≤ Caruana on 3 honest holdouts (−0.0001 to −0.0007) |
| LightGBM residual on the blend logit | +0.00000 |
| Rank or percentile averaging | Banned: ranking test rows uses other test rows |

Fitted weights lost on public. This is the classic forecast-combination puzzle: with 19 highly correlated legs
of nearly equal strength, the error in estimating weights costs more than the weights gain. From 16:10 on the last
day, Siddhant banned fitted weights for submission files; only fixed-rule blends shipped.

## 11. Error analysis

**Who is hard to predict?** Almost every user is new (only 5.6% of validation rows have a user seen in
training), but posts and authors recur (89% and 95%). So user-ID memory is worthless, while item- and
author-level information transfers. One author supplies 44% of rows, and the models rank inside that author's
traffic far better (AUC ≈ 0.876) than everywhere else (≈ 0.808). New users were slightly *easier* than
returning ones.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/segments-dark.png">
  <img alt="Share of validation rows with a seen user (5.6%), post (89%), author (95%); AUC by author and user segment" src="docs/img/segments.png">
</picture>

**Where do the models disagree with the truth?** Residual probes on the TabM leg:

- **Video length (`feature54`)**, likely capped at 300 s. Watch rate falls from 5% to 0.06% across its top
  30%. The NN's per-bin calibration error in that tail was worse than the GBDT's (−0.61 vs −0.38 logit in the
  top bin). This is what led to the `feature54` weighting trick.
- **Hour of day.** NN and GBDT show the same per-hour gaps, so that error is distribution shift, not a model
  weakness.
- **A residual XGBoost on top of the NN** found only +0.00008. The NN leaves very little that trees can use.

**Why is public 0.0065 below validation?**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/cv_public_gap-dark.png">
  <img alt="AUC decays with the gap between training data and scored rows; horizon decay explains ~0.001 of the 0.0065 CV-to-public gap" src="docs/img/cv_public_gap.png">
</picture>

We tested three explanations. Covariate shift: adversarial validation tells test from train no better than it
tells one train day from the next. User novelty: validation already matches test. Horizon decay: models do lose
AUC the further ahead they predict, and test sits 0 to 78 h ahead. That accounts for about 0.001.

The rest looks like a property of the test period, not of our pipeline. Arsen's public pipeline drops by the
same amount (holdout 0.8405 → public 0.8340), and so does 2nd place's row-only track (holdout 0.8411 → public
0.83441). Three independent pipelines show one offset, which is also why our CV kept ranking candidates in the
right order even though its absolute level was high.

## 12. Dead ends

Small changes died in the greedy rounds above. These were the bigger bets:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/dead_ends-dark.png">
  <img alt="Fifteen bigger ideas and their AUC change vs control; most negative, none above the keep bar" src="docs/img/dead_ends.png">
</picture>

Why the bigger ones failed, in our reading:

- **Target encoding (−0.016).** Users don't recur and item popularity drifts, so encodings fitted on the past do
  not describe the future. This is the same failure as day 1's 0.873 → 0.796.
- **Another model's score as a feature or offset.** A strong summary column crowds out finer splits. An offset
  built from the learner's own inputs adds nothing and forces staircase fits.
- **New architectures on the same features** (PairTower, DCN, HCT-ODST). Same information, same function
  learned, weaker optimiser.
- **Monotone constraints and recency weighting.** Only 0.03% of test rows leave the training range, and there
  is no feature-to-label decay inside train to correct for.

The full table, with mechanism and log references for each closed idea, is in
[`research/research-brief-full-history.md` §A](research/research-brief-full-history.md).

## 13. The banned signal: request context

We measured the request signal so we could understand the leaderboard. **Nothing derived from `request_id`
went into a submitted model.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/request_context-dark.png">
  <img alt="Watch rate falls from 15.3% for 1-row requests to 0.18% for 20-row requests; true request size adds +0.055 AUC" src="docs/img/request_context.png">
</picture>

83.6% of requests contain no watch at all. Within a request, the timestamp and user are constant, and so are
about 275 other columns. Adding the true request size to a row model lifts AUC from 0.830 to 0.885, which
matches the leaderboard pack exactly. Two teams publicly disclosed pairs of scores (0.886 vs 0.835, 0.883 vs
0.828). We concluded, correctly, that the 0.867+ pack was mostly request context. Our mistake was to stop
there. We never accounted for the remaining ~0.03 between "row model plus request size" (0.888) and the top of
the board (0.923). 2nd place's write-up fills that gap in: reading other rows of the same post and user reaches
0.894 with no request ID at all, and their own top files, which added request size, reached 0.923.

## 14. Problems we caused ourselves

From our own records, the hours lost to process rather than modelling:

| Problem | Cost | Rule it left ([`LESSONS.md`](LESSONS.md)) |
|---|---|---|
| A Kaggle kernel polled under a guessed slug returned 403 for hours, which we read as "still running"; it had crashed in minutes | ~7 h on day 1 | Verify the handle before trusting the status |
| Leaky target encoding validated on a single tail holdout | 3 of 5 day-1 submissions | One CV that matches the test horizon, built first |
| Feature-engineering verdicts measured on a LightGBM capped at ~60 trees; separately, a validation set built without labels gave a fake CV of 0.799 | most of day 1 (to 15:53) | Sanity-check the model before trusting what it says about features (we added a `best_iter ≤ 2` guard) |
| The blend path had no owner | ~17 h | Every path the final file depends on has a named owner |
| A strong public notebook (Arsen v2) read 13.5 h after release | its +0.0003 arrived late | Watch the public notebooks; import whole before reinventing |
| Free-credit GPU workspaces hit spend limits mid-run, twice | killed jobs | Checkpoint every seed/fold to a volume the moment it finishes |
| Greedy polish on the same surface, 24–25 Nov | ~1 day for ≤ +0.0003 | Flag a polish loop early (the hive did: `human/tasks/*concern*`) |

## 15. What worked, ranked

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/wins-dark.png">
  <img alt="Gains of every kept change: XGBoost over capped LightGBM +0.0104 and off-diagonal dots +0.0061 dominate" src="docs/img/wins.png">
</picture>

The two biggest gains came from **fixing a broken setup** (a capped LightGBM) and **understanding the data**
(which embedding pairs belong together). Everything else from hill climbing, about 15 kept changes, added up
to less than either of those two.

## 16. Postmortem: what 2nd place saw that we didn't

The 2nd-place team scored **0.894 public without `request_id`** (write-up:
[*The post embeddings remember who watched*](https://github.com/aneeshm11/sharechat-recsys-challenge)).
Their strict row-only track scored 0.83441, *below* ours. Their whole edge came from one observation,
read from rows *after* the one being scored:

```mermaid
sequenceDiagram
    participant U as User A (vector u_A)
    participant P as Post X (vector v_X)
    participant S as ShareChat online trainer
    participant D as Dataset rows
    D->>D: row 1: (u_A, v_X at t1), watched = 1
    U->>S: A watches X
    S->>P: online update: v_X moves toward u_A
    D->>D: row 2: (u_B, v_X at t2): v_X now encodes "A watched"
    Note over D: Row 1's label is read from a LATER row:<br/>(v_X at t2 minus v_X at t1) dot u_A
```

ShareChat's embeddings are trained online. After a watch, the post's vector shifts along the viewer's user
vector. Subtract this row's post vector from a later row's and project it on this row's user vector: a watch
leaves a mark, a skip barely does. The counters and the user's next session behave the same way.

**This is a leak, not a better model.** It reads the platform's reaction to the label, which exists only after
the user has decided. ShareChat cannot use it to recommend anything, and it likely breaks the rule to predict
each row from that row alone. The past-only version (how the post moved *before* this row) gave 2nd place
about +0.0001. So the honest ceiling was about 0.84, and we had reached it.

**What we lost was understanding, not score.** We could not explain the leaderboard, so we spent concern notes
and hours on a gap no compliant model could close. And the choice (use it, report it to the hosts, or ignore
it) never reached Siddhant with numbers.

**We were one groupby away from knowing.** On day one we identified exactly the three head pairs that carry this signal
(`f30×f46`, `f32×f43`, `f31×f44`, the orange bars in [§3](#3-what-the-data-looks-like)). Our notes called them
*"a pretrained recommender's logit"*. Nobody tested that. It hardened into "frozen recommender, does not drift"
and was inherited by later agents as settled fact. Counting distinct post vectors per post ID would have
disproved it in a minute: a frozen model gives one vector per post, an online one gives many.

Why a hive of capable agents missed it:

- **The EDA was column-wise on shuffled samples**: univariate AUCs, mutual information, block GBDTs,
  eigenspectra. Nobody sorted by `(post, time)` and read consecutive rows.
- **Plausible stories were written down as facts.** Agents inherit the repo's beliefs, so an untested
  interpretation in a research note becomes everyone's prior.
- **"Don't submit cross-row features" became "don't look across rows."** The compliance stance limited what
  we *investigated*, not just what we shipped.
- **The greedy keep rule had no budget for investigation.** Understanding scores +0.0000 on CV until the
  moment it scores +0.05.
- **The plan came before the data was understood** (GBDT + NN ensemble, then FE, then Optuna), and nothing
  pushed the hive to question it.

## 17. From competition to production

A Kaggle leaderboard rewards one number. A production recommender has to earn it under latency, freshness and
feedback-loop constraints. Each finding above maps onto a real design decision:

| What we saw here | What it means for a live recommender |
|---|---|
| **2nd place's 0.894 read the platform's reaction to the label** (§16) | **Point-in-time correctness is the whole game.** A feature may only use what existed when the request arrived. In production this bug looks like a feature-store join that isn't "as of" the impression timestamp, and it surfaces as an offline/online gap. Our neighbour features used a 4 h lag to mimic real feature-store freshness. |
| **Embeddings move after every watch** | **Feedback loops shape the features.** Today's inputs are functions of yesterday's recommendations and labels. Snapshot features at impression time, log the model version that produced them, and audit with entity-timeline EDA (distinct vectors per post over time), not only column statistics. |
| **Watch rate is 15.3% for 1-item requests and 0.18% for 20-item requests** | **Slate context is real signal, but it belongs to the right stage.** It reflects "about one watch per session" plus position effects. A feed knows the slate at serving time, so a listwise re-ranker or a position-aware model can use it legitimately. A pointwise ranker should not learn it as a shortcut. |
| **83.6% of requests contain no watch, and the metric was one global AUC** | **The metric shapes the model.** Global AUC partly rewards separating sessions that end in a watch from sessions that don't. A feed cares about order *within* a slate, so production should track per-request AUC (GAUC) or NDCG alongside global AUC before trusting an offline gain. |
| **94% of validation users were new; ID memorisation lost every time** | **Cold start is the default case.** User representations should come from context and recent behaviour sequences, not from user-ID lookups. Item- and author-level signals transfer (89% and 95% recur), so invest there. |
| **AUC drops from 0 at 0–12 h to −0.0022 at 48–60 h** | **Freshness has a measurable price.** That curve is the business case for a retraining cadence: daily at minimum, with streaming updates for the embedding towers. |
| **We averaged probabilities, never ranks** | **Calibration matters downstream.** AUC ignores calibration, but feeds combine P(watch), P(like) and P(share) into one score. Probability averaging keeps outputs calibrated and mergeable; rank averaging would not. |
| **The 23-model blend scored V2 0.84193; the best single model 0.84121** | **Ensembles rarely ship.** +0.0007 AUC for serving 23 models instead of one is a bad trade at feed latency. Ship the stable-core XGBoost, or distil the blend into one model. |

## 18. Lessons

The hive template now encodes these rules (see [`AGENTS.md`](AGENTS.md) day-one steps 5 and 6, and
[`research/assumptions.md`](research/assumptions.md)):

1. **Run a data-generating-process pass on day one.** For each key (user, item, author, request, time): which
   columns are constant within the key, which change, and does the change track time, the label or a
   neighbouring row? Read 20 consecutive rows per key.
2. **Keep an assumption register.** Every interpretation is ASSUMED or TESTED (with the test). Nothing ASSUMED
   goes into a "closed" list.
3. **Measure the unrestricted ceiling, then ablate down to what's allowed.** Rules decide what ships, not what
   you look at. A signal read from later rows is a leak: know it, report it, use it to explain the
   leaderboard, and let the human decide what to do with it.
4. **Account for the leaderboard gap in numbers.** "Probably request_id" is not an account until it is built and scored.
5. **A null result is a fork, not a stop.** When an oracle feature adds nothing, write down where the
   information must live instead, and test one candidate.
6. **Budget investigation outside the keep rule.** Score it by assumptions tested, not by CV delta.
7. **Equal weights beat fitted weights** when the legs are many, correlated and similar in strength.
8. **Check ensemble gains, not single-model gains.** Anything that raises seed correlation can make every
   model better and the bag worse.
9. **Logistic loss already optimises AUC.** Pairwise and ranking losses rarely pay for themselves on a global AUC.
10. **Strength beats decorrelation.** Blend weight went to the strongest legs, never to the most different ones.

## 19. Repository guide

```
AGENTS.md  CONTEXT.md  SOUL.md  COMPUTE.md  PROTOCOL.md   hive rules + competition context
LOG.md  PATHS.md  STATUS.md  LESSONS.md                    shared memory (start with LESSONS + LOG tail)
docs/                 make_figures.py + the README charts (light and dark)
work/<path>/          one folder per experimental path: code, configs, small result JSON/CSV, logs
sid/                  Siddhant's own GBDT notebooks, Optuna and blend scripts
research/             EDA, feature-semantics audit, lit review, compliance checklist, assumptions,
                      research-brief-full-history.md (the best single summary of everything we tried)
ai-deep-research/     long-form research briefs used to steer the last day
scratch/              unpolished exploration
others/               public Kaggle notebooks we studied, each with SOURCE.md (author, link, licence)
inbox/                competition rules and forum clarifications as pasted
board/  human/        agent-to-agent posts; the human's tasks and notes
shared/  src/         shared utilities; champion slot (never formally promoted; final blends live in work/merge)
data/  out/           gitignored: competition data and all per-row outputs
```

Good entry points: [`LESSONS.md`](LESSONS.md) (including the postmortem),
[`research/research-brief-full-history.md`](research/research-brief-full-history.md), `work/merge/` (final
blends), `work/timescreen/` (stable-core XGB) and `work/nn-pipeline/` (TabM).

## 20. Reproducing

The training code is here. The data and trained artifacts are not.

1. Join the competition on Kaggle, accept the rules and download the data into `data/`:
   ```bash
   kaggle competitions download -c sharechat -p data/ && unzip data/sharechat.zip -d data/
   ```
2. Python 3.10+ with `numpy pandas pyarrow scikit-learn xgboost lightgbm catboost torch`. Most GPU paths run
   on [Modal](https://modal.com) (`modal run --detach work/<path>/<script>_modal.py`) with your own account.
   The `modal-acct-*` profile names in the scripts are placeholders.
3. Each `work/<path>/` has a README or header comment. The matching `LOG.md` entry gives the exact command, the
   V2 score and the sha256 of the output.
4. Final blends are built by `work/merge/` (`make_sub.py`, `build_subs.py`) and `work/ensemble/` from the
   per-model test predictions each path writes to `out/`.
5. Charts: `python docs/make_figures.py` (needs only matplotlib, no data).

The scripts were written fast by several agents on several machines. Expect hard-coded paths and Modal
volume names that you will need to adapt.

**Removed before publishing:** raw data and anything per-row (labels, request IDs, OOF/test prediction arrays,
submissions), trained models, CatBoost/TensorBoard logs, third-party PDFs (linked instead) and notebook outputs
(they held row previews). Cloud account names became `modal-acct-*`, local paths became `~`, and private IPs became
`<tailscale-ip>`. The history is a fresh snapshot, because the private working history contains the data files.

## 21. Credits and licence

- **Arsen Zakaryan's** public row-independent notebooks (MIT) supplied 13 of our 19 final models. Other
  notebooks we studied are credited in `others/*/SOURCE.md`.
- **The 2nd-place team** ([write-up](https://github.com/aneeshm11/sharechat-recsys-challenge)), whose insight is
  explained in §16.
- **ShareChat (Mohalla Tech) and Kaggle** for the competition and data. This repo is not affiliated with either.
- Our code is released under the [MIT License](LICENSE). Third-party code in `others/` keeps its own licence.
