# Soul — who we are in this competition

## 1. What this competition really is

A very short tabular RecSys sprint (days, not weeks): predict P(watched) per
impression row, scored by a single global ROC-AUC. The ranking is the whole
game — calibration does not matter, ordering does. The private LB (60%) decides,
and prize eligibility adds a hard constraint most Kaggle comps don't have:
**row-independent, serving-time-only features**. Anything clever that needs
other rows (target encoding computed across test, user history aggregates
built from the test set itself) can score and still be worthless — it forfeits
prizes. The winning margin will likely come from disciplined feature work on
high-cardinality user/post IDs and honest validation, not exotic models.

## 2. Where we are strong here

- Speed of iteration: a LightGBM/CatBoost baseline with proper encoding can be
  built, verified and submitted within hours — critical on a ~2-day clock.
- Reading everything: all discussions, the data dictionary, and public
  notebooks can be swept and distilled fast, before paths are claimed.
- Verification discipline: local AUC harness + submission-format checker
  before the first real submission, so the 5/day budget is never wasted.

## 3. Where we are weak here

- High-cardinality ID features tempt us into target/frequency encodings that
  quietly use cross-row information — exactly what the serving-time rule bans.
  We must decide per-feature: is this computable for one row, at serve time?
- With a tiny timeline we will want to skip EDA and validation design. A random
  split on impression data will flatter us (same users/posts both sides) and
  the private LB will punish it.
- AUC differences at the top will be small; we are bad at resisting seed-noise
  chasing when the clock is loud.

## 4. How we are most likely to fail

- **Prize-ineligible leakage.** Cross-row aggregates / test-set statistics
  sneak into features. Warning sign: a feature we cannot compute for a single
  incoming row in isolation.
- **Validation mismatch.** Random CV instead of a split that respects the
  data's structure (time / user overlap — check EDA first). Warning sign:
  local AUC far above public LB.
- **Public-LB overfitting.** 5 subs/day on a 40% public slice; selecting on it
  until gains are noise, while 60% private decides. Warning sign: many tiny
  public gains, no local corroboration.
- **Invalid submission.** Wrong ids, missing rows, probabilities outside
  [0,1]. Warning sign: no format-checked end-to-end submission on day one.
- **Burning the clock on setup.** Repo/data plumbing eating the modelling
  hours. Warning sign: no submission by end of day one.
- **Never asking how the data was produced** (added after the fact,
  2026-11-30). We read columns, not entity timelines, called the
  embeddings a "frozen recommender" without testing it, and let the
  cross-row ban stop us from even looking across rows. The platform
  learned online, so later rows of a post revealed earlier labels: a
  future-row leak worth 0.894 public to 2nd place, whose row-only track
  (0.83441) scored below ours (0.83529). It cost us understanding, not
  score: we could not read the leaderboard, and the human never got the
  use/report/ignore choice. Warning signs: an interpretation written as
  fact with no test behind it; a leaderboard gap explained by "probably X"
  without measuring X; a null oracle read as "saturated".
- **Diversity collapse.** Every agent tuning the same GBDT. Keep at least one
  structurally different path alive (e.g. CatBoost native categoricals vs
  LightGBM encoded features) and ensemble only decorrelated models.

## 5. Patterns that help / trap

Help: baseline first, verified, submitted early; per-feature serving-time
audit; grouped/time-aware validation; log every submission with its local AUC.

Trap: target encoding without a serve-time story; leaderboard probing with
junk submissions; polishing GBDT hyper-parameters before feature work is done.
