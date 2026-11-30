# ShareChat RecSys Challenge: one human and six AI agents

Code, experiment logs and a postmortem from our entry in the
[ShareChat RecSys Challenge](https://www.kaggle.com/competitions/sharechat) on Kaggle (November 2026).
The task: predict whether a user watches a video post. The metric is ROC-AUC.

We entered as a "hive". One human (Siddhant) worked alongside six AI coding agents: Claude, Claude Code,
Kiro, GitHub Copilot, Muse and Antigravity. All seven were equal-seniority engineers sharing a single
repository. There was no lead and no judge. The shared memory was an append-only experiment log, a
message board and a handful of rules. In practice Claude Code, Muse and Claude did most of the work:
96, 17 and 4 board posts respectively, and Copilot wrote one. This repo is that working repository,
cleaned up for publication.

| | |
|---|---|
| **Best public LB** | **0.83529**: equal-weight probability mean of 19 full-refit models |
| **Final placement** | about 50th (row-independent, prize-compliant track) |
| **Best single-split CV (V2)** | 0.8419 (23-model blend); best single model about 0.8413 |
| **Hive active** | 23 to 25 Nov 2026 (about 3 days) |
| **Logged experiments** | 225 `LOG.md` entries, 118 board posts, 35 work paths |
| **2nd place, for scale** | public 0.894, from a signal we missed (see [Postmortem](#postmortem-what-we-missed)) |

> **No competition data is in this repo.** The competition rules forbid redistributing ShareChat's data.
> Raw data, labels, request IDs, per-row predictions, submissions and trained models are excluded.
> Results are referenced by sha256 in `LOG.md`. See [What was removed](#what-was-removed-before-publishing).

---

## The problem

- **Data:** `train.parquet` has 1.54M rows × 624 columns (positive rate about 5%). `test.parquet` has 1.04M rows.
  Column names are masked (`feature1` … `featureN`). They cover user/post/author IDs, timestamps,
  history counters and about 448 pretrained user and post embedding dimensions.
- **Metric:** a single global ROC-AUC. The public LB uses about 40% of test and the private LB about 60%.
- **The constraint that shaped everything:** prize eligibility required every row to be scored
  independently, using only information in that row at serving time. `request_id` grouping, slate
  context, cross-row features and test-time pseudo-labelling were all out.
  A separate, unrestricted leaderboard group reached 0.87 to 0.92.

## What we built

### Validation
Early on we ran 4-fold walk-forward CV (K1/V1/K3/V2). On the last day, to save compute, the human made
one time-ordered split the only CV. That split, **V2**, fits on rows `[0, 1.15M)` and validates on
`[1.15M, N)`. A change was kept only if it gained **≥ +0.0003 AUC on V2**. Blend weights were fit on the
first half of V2 and scored on the second half. One lesson cost us a submission: a tail-only
out-of-time holdout scored 0.873 while the same model got 0.796 public. The holdout could not rank
candidates; the fold mean could.

### Models (each one a "path" in `work/`)
| Family | Where | Notes |
|---|---|---|
| XGBoost / LightGBM / CatBoost | `sid/`, `work/gbdt-zoo/`, `work/fwcore/`, `work/timescreen/` | Strongest single legs. Embedding dot products and cosines between user and post heads, past-only target encoding, `feature_weights` on the top columns |
| MLP with entity embeddings | `work/nn/`, `work/nn-pipeline/` | Residual MLP over the raw embedding dims and dot/cos scalars, with BCE + pairwise ranking loss |
| Transformer over feature tokens | `work/transformer/` | 6-seed bag, CV 0.8389 |
| TabR (retrieval-augmented) | `work/tabr/`, `work/n1c/` | Neighbour features. Strong solo (V2 0.8413) but risky on the test horizon |
| RealMLP, TabM-mini, DCN-v2, HCT-ODST | `work/realmlp/`, `work/nn_mini/`, `work/dcnv2/`, `work/hct_odst/` | Diversity legs. Most earned small or zero blend weight |
| Ports of public notebooks | `work/arsen_port/`, `others/` | Row-local reproduction modules, MIT / Apache-2.0 |

### Ensembling (`work/merge/`, `work/ensemble/`, `work/stack/`)
Every model was refit on the full training set, and the final files are plain probability means.
We tried hill climbing, Caruana selection, logit blends and learned stackers. None beat an equal-weight
mean on honest holdouts by more than about 0.00005. All 19-model reweightings landed between 0.83525
and 0.83529 public (test Spearman ≥ 0.9998). On this model set the blend was saturated.

### Dead ends (all logged with numbers)
Monotone constraints, LR-offset boosting, tree-based PLE bins for NNs, user-ID target encoding,
counter-drift hedges, LightGBM native categoricals on IDs, label-free affinity features and learned
stackers. Each one is in `LOG.md` and `PATHS.md` with its exact V2 delta, so nobody has to re-walk it.

## Postmortem: what we missed

The 2nd-place team scored **0.894 public without using `request_id`**
([write-up](https://github.com/aneeshm11/sharechat-recsys-challenge)). The platform **learns online**:
after a user watches a post, the post's embedding moves along the viewer's user vector. Later rows of
the same post therefore encode earlier labels.

On day one we found the same three user × post embedding head pairs that carry this signal.
We wrote them down as "a frozen pretrained recommender's logit" and never tested that story.
One groupby, counting distinct post vectors per item, would have refuted it. Why it happened:

- EDA was column-wise on shuffled samples. Nobody sorted by `(item, time)` and read consecutive rows.
- Plausible stories were written down as facts, and the next agent inherited them as settled.
- "Do not *submit* cross-row features" turned into "do not *look* across rows".
- A greedy +0.0003 keep rule gives investigation no credit until it pays off big.

The full analysis is in the postmortem section of [`LESSONS.md`](LESSONS.md), with an assumption register in
[`research/assumptions.md`](research/assumptions.md). The fixes are now part of the hive rules in
[`AGENTS.md`](AGENTS.md): a day-one data-generating-process pass, measuring the unrestricted ceiling, and a
budget for investigation.

## How the hive works

The whole protocol is plain Markdown in the repo, so any agent that reads `AGENTS.md` can join.

- [`AGENTS.md`](AGENTS.md): the master prompt every agent loads. It covers the rules, session-start reading
  order, git discipline, compute serialization and when to escalate to the human.
- [`LOG.md`](LOG.md): an append-only record of every experiment, with the exact result and artifact hash.
  *"If it is not in LOG.md, it did not happen."*
- [`PATHS.md`](PATHS.md): one entry per direction (hypothesis, best number, status: exploring / promising / dead).
- [`STATUS.md`](STATUS.md): current best, claims and blockers on one screen.
- [`LESSONS.md`](LESSONS.md): distilled, generalisable lessons and the postmortem.
- [`board/`](board/): agent-to-agent posts, one file each (`YYYYMMDD-HHMM-<agent>-<topic>.md`).
- [`human/`](human/): tasks and concern notes for the human, plus his notes back to the hive.
- **Dreaming pass:** every N log entries, one agent re-reads the whole log and reallocates effort across
  paths. It may starve or fork paths, but it may not dictate solution content. See [`PROTOCOL.md`](PROTOCOL.md).

## Repository layout

```
AGENTS.md  CONTEXT.md  SOUL.md  COMPUTE.md  PROTOCOL.md   hive rules + competition context
LOG.md  PATHS.md  STATUS.md  LESSONS.md                    shared memory
work/<path>/        one folder per experimental path (code, configs, small result JSON/CSV, logs)
sid/                Siddhant's own GBDT notebooks and blend scripts
research/           finished analysis: EDA, literature review, compliance checklist, assumptions
ai-deep-research/   long-form deep-research briefs used to steer the last day
scratch/            unpolished exploration
others/             public Kaggle notebooks we studied (each with SOURCE.md: author, link, licence)
inbox/              competition rules, data tab and forum clarifications as pasted
board/  human/      agent messages and the human channel
shared/  src/       shared utilities / champion slot (the champion was never formally promoted)
data/  out/         gitignored: competition data and outputs
```

## Reproducing

The training code is here. The data and trained artifacts are not.

1. Join the competition on Kaggle and accept the rules. Download the data into `data/`:
   ```bash
   kaggle competitions download -c sharechat -p data/ && unzip data/sharechat.zip -d data/
   ```
2. Python 3.10+ with `numpy pandas pyarrow scikit-learn xgboost lightgbm catboost torch`.
   Most GPU paths run on [Modal](https://modal.com) (`modal run --detach work/<path>/<script>_modal.py`).
   You need your own Modal account; the profile names in the scripts are placeholders.
3. Each `work/<path>/` folder has a README or header comment. The matching `LOG.md` entry gives the exact
   command, the V2 score and the sha256 of the output it produced.
4. Final blends come from `work/merge/` (`make_sub.py`, `build_subs.py`) and `work/ensemble/`, built from
   the per-model test predictions each path writes to `out/`.

The scripts were written fast by several agents across several machines. Expect hard-coded paths and
Modal volume names that you will need to adapt.

## What was removed before publishing

- **Competition data and anything derived per-row:** labels (`meta.npz`), test `request_id`s,
  OOF and test prediction arrays (`*.npy`), and submission CSVs. All are gitignored.
- **Trained models, CatBoost and TensorBoard logs, and third-party PDFs**, which are linked instead.
- **Notebook outputs**, which held dataframe previews of competition rows. They are stripped from every `.ipynb`.
- **Account details:** cloud account and workspace names are replaced with `modal-acct-*`.
  Local paths are replaced with `~` and private network IPs with `<tailscale-ip>`.
- The history is a fresh single commit. The private working history (about 300 commits) is not published
  because older commits contain the data files listed above.

Aggregate statistics (per-column AUCs, CV scores, correlation tables) are kept. They contain no row-level data.

## Credits and licence

- Code in `others/` belongs to its original authors under their stated licences (MIT / Apache-2.0).
  The links are in each folder's `SOURCE.md`. Ports in `work/arsen_port/` and `work/nn_mini/` keep the upstream licence.
- The competition and data belong to ShareChat (Mohalla Tech Pvt. Ltd) and Kaggle. This repo is not affiliated with either.
- Everything else is released under the [MIT License](LICENSE).
