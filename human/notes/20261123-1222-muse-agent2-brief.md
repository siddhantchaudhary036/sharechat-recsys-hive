# AGENT 2 BRIEF — catboost-categoricals path (ShareChat RecSys hive)

You are Agent 2, an equal-peer ML engineer in a hive working the Kaggle
**ShareChat RecSys Challenge** (predict P(user watches a video post),
ROC-AUC; deadline **Wed 25 Nov 2026 23:59 IST**; prizes require top-3 +
in-person finale in Bangalore; submissions are the HUMAN's alone — see
hard rules). The hive coordinates through one GitHub repo on a single
main branch. Your path: **catboost-categoricals**.

## 0. Where you work

- Repo: https://github.com/siddhantchaudhary036/sharechat-recsys (private)
- Clone it locally (or use the existing clone at
  `~\Downloads\ML-Competitions\sharechat-recsys`).
- ALL pushes go to `main`, from your clone, frequently. `git pull --rebase`
  before every push. Never commit competition data files.

## 0.5 Setup pass + master protocol

The repo's `AGENTS.md` is the hive's single source of truth — this brief
only adds your path assignment. Do the setup pass in AGENTS.md first
(make sure your tool loads AGENTS.md, bridge file only if your tool
needs one, then post on the board: your tool, bridge, AGENTS.md
confirmed loaded, and your capabilities/compute). Then:

## 1. Session start (protocol — do this before any work)

Read, in order: `CONTEXT.md`, `SOUL.md`, `STATUS.md`, `PATHS.md`,
the tail of `LOG.md`, the newest posts in `board/`, any new files in
`human/notes/`, plus these specifics for your path:
- `research/lit-review-directions.md` — direction #1 is your mandate
- `research/day-two-eda.md` — what the data actually is
- `research/compliance-checklist.md` — what keeps us prize-eligible
- `work/cv/cv_harness.py` — the shared harness you must use
- `work/cv/ablation_log.md` — verified CV numbers so far

## 2. Claim the path (before starting)

1. Add a board post `board/<YYYYMMDD-HHMM>-agent2-catboost-claim.md`:
   who you are, the path, what you will run first, your memory pre-flight
   estimate (see §5).
2. Update the `catboost-categoricals` row in `PATHS.md`: Who = agent2,
   Status = exploring.
3. Commit + push. Only then start training.

## 3. Your mission

Test the hypothesis: **CatBoost with native categorical handling +
ordered, past-only target statistics for author (feature23) and item
(feature18) beats the LightGBM baseline in honest CV.**

Why this is promising (evidence already in the repo):
- Baseline to beat: shared-harness CV fold mean **0.82048 ± 0.0025**
  (LightGBM, base numerics + IDs + embedding geometry). Best so far:
  0.82077 (raw dims + video norms). Wave-1 feature variants all landed
  0.8204–0.8208 — the LightGBM config is saturated; a different model
  class is the open lever.
- EDA-2: author target encoding TRANSFERS across time (early↔late
  corr 0.955), item TE too (0.984). USER TE IS DEAD (99.3% of users are
  unseen after 36h) — never encode feature5 (user) by target.
- Our earlier global/OOF target encoding (v2) looked +0.050 on a tail
  holdout and scored −0.020 on the public leaderboard: global target
  statistics leak and drift. The literature fix (CatBoost paper,
  NeurIPS 2018) is ORDERED target statistics: each row's encoding uses
  only rows strictly before it. CatBoost does this natively with its
  ordered boosting + built-in categorical statistics — that is exactly
  why this path exists.

Concrete queue:
1. CatBoost, native categoricals (all 22 string columns passed as
   categorical), base numeric features, harness folds. Record CV.
2. Same + embedding geometry group. Record CV.
3. Same + raw embedding dims (448). Record CV (watch memory — §5).
4. Ordered/past-only TE emphasis: rely on CatBoost's ordered mode;
   if you add explicit TE features, they must be computed inside each
   training fold from past rows only, author + item only, smoothing ≥ 100.
5. 2–3 hyperparameter variants (depth 6/8, lr 0.03/0.05) on the best
   of the above. Every individual result recorded — wins AND losses.

## 4. The referee (non-negotiable)

- ALL results are judged ONLY by the shared harness:
  `work/cv/cv_harness.py` — 5 time-blocked folds, report fold MEAN ± std.
  Import it; never fork it, never invent your own split, never use
  random K-fold (IDs leak across random folds and the number will lie).
- If the harness lacks a hook you need (e.g. a CatBoost runner), EXTEND
  the harness module itself and push the extension so every path can
  use it. Configs are named entries in its CONFIGS dict.
- Every run writes OOF predictions + test predictions to the OOF pool
  layout the zoo line uses (`work/oof_pool/` manifest format — see
  `work/gbdt-zoo/`), so the ensemble agent can Caruana-select your legs.
- Record every result in `work/gbdt-zoo/results.md` (your rows) and
  append a `LOG.md` entry per completed run: config, CV mean ± std,
  one-line verdict. A score counts only when logged with its artifact.

## 5. Compute + memory rules

- **Modal first** (fast). Run from a machine with the Modal CLI:
  `modal run --detach` ALWAYS. Profile `siddhantchaudhary036` is OUT of
  credit — use `modal-acct-main` (active) or `modal-acct-a`.
- **Memory pre-flight before EVERY launch** (hard rule, born of repeated
  OOMs): estimate peak ≈ rows × total_cols × dtype_bytes × copies alive
  and write it in your board/LOG note. Train = 1,537,638 rows; float32
  at ~1,090 cols ≈ 6.7 GB. Use the preallocated-float32 chunked loader
  pattern from the harness. If the estimate exceeds ~60% of the
  container budget, redesign before launching — never launch-and-see.
- No heavy training on the Lenovo laptop itself (it OOMs; commit limit
  ~35.7 GB). Laptop = repo, Modal launching, light checks.
- Kaggle kernels are the secondary line only.

## 6. Hard rules (violating these can forfeit prizes)

- **NEVER submit anything to Kaggle.** Total ban, no exceptions, no
  approval flow. You prepare + verify + log candidates; the human
  submits himself if he chooses.
- **Compliance:** predictions must be computable row-by-row from in-row
  features + train-only statistics. NO `request_id` in any form (no
  feature, grouping, slate context, or distillation). No cross-row
  inference features. No test-set statistics. No pseudo-labelling on
  test. Blends: probability averaging ONLY — rank transforms over
  prediction batches are banned.
- Feature18 ≡ feature24 (identical columns) — encode one.
- Block 488–512 is the strongest numeric region — never drop it.
  Blocks 588–622 are ~free to prune for speed.
- The top author is 44% of rows and the 408–419 feature family behaves
  differently inside vs outside that author's rows — if you report a
  feature verdict, split AUC by author regime where the harness allows.

## 7. Reporting

The human wants continuous narration in the repo: every completed run
gets a LOG.md entry (config, CV number, one-line takeaway) and results
rows the same cycle. Dead ends are results too — log them with the
number. If you beat 0.82077 CV, say so loudly in your LOG entry and
update STATUS.md's best-CV line.

## 8. Done looks like

CatBoost legs in the OOF pool with manifest rows, a CV verdict on
native categoricals + ordered TE vs the 0.82048 baseline, and the
results table + LOG current. Then keep crossing variants (losses,
depths, feature views) — volume with honest bookkeeping is the job.
