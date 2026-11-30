# Untried ideas, round 2 (from what worked) — Claude Code, 2026-11-25 19:30

Basis: research-brief §A (already tried), LOG #165-#171, N1b arm A (LOG 19:00), and two new CPU EDA passes
(work/timescreen/eda2.py, eda3.py; train-only, fit sample vs V2).

## What worked, and the common thread

| Win | Gain (V2) | Mechanism |
|---|---|---|
| Drift-pruning 8 blocks (137 cols) | +0.00015 vs fe_new | removes time fingerprints |
| Stable-core XGB (548 cols, mcw 80, colsample .5, forest 3), 6 seeds | leg 0.84124 vs sid XGB 0.84100 | less fitting to time-specific structure |
| N1b past-only neighbour columns | 0.84116 vs 0.84100, later blocks best | point-in-time correct features |

Common thread: **anything that stops the model learning "when" a row happened generalises forward better.**

## New EDA facts

1. Drift is multivariate, not univariate. No single column has early-vs-late AUC above 0.62 (median 0.51); 129 of the
   137 dropped columns are < 0.6 alone, and several carry strong, stable label signal (cyclic counters
   |AUC-.5| 0.06-0.07 in fit and V2). The 0.9 block AUCs come from column *combinations* that fingerprint time.
2. The stable core still fingerprints time: adversarial AUC 0.938 (full base 0.983). Its adversarial gain is
   feature3 (hour) 36%, feature58 16%, age58 13%, feature59 12%, age59 9%, feature254 4%, feature253 2%.
   feature57-59 are absolute epoch timestamps: test rows sit beyond the train range by construction.
3. A train-fitted 2-component PCA of each dropped block keeps much of its label signal with far less time signal,
   e.g. deep_504_517 drift 0.78 -> 0.55, signal 0.710 -> 0.647; deep_434_447 drift 0.91 -> 0.56, signal 0.63 -> 0.57.
4. Clock-hour z-scoring with train statistics removes the univariate drift of the drifting columns (0.613 -> 0.508)
   but costs ~25% of their univariate signal.

## Ranked untried ideas (expected = BLEND gain)

| # | Idea | Fact used | Expected | Cost | Status |
|---|---|---|---|---|---|
| 1 | **Full refit of the 5 drift-robust XGB legs on all 1.54M rows** (rounds = best_iter x ~1.25). TS_A's XGB legs are fit on [0, 1.15M) only, while S1's old xgb was a full refit: TS_A currently gives up the last ~13 h of train, the rows nearest test. | data freshness (deep-research finding 3) | not measurable on V2; removes a handicap vs S1 | ~$2-3 chow | needs Siddhant's OK |
| 2 | Stable core minus raw timestamps feature57/58/59 (ages kept) | fact 2 | +0..+0.00005 | $0.3 | **running** |
| 3 | Stable core + PCA-2 summaries of the 8 dropped blocks (16 cols) | fact 3 | +0..+0.00005 | $0.3 | **running** |
| 4 | Stable core + N1b past-only neighbour columns (combine the two independent wins) | both wins are additive in kind | +0.00003..+0.00008 | $0.5 + N1b matrices | needs the tabr session's N1b columns |
| 5 | Drift-pruned + stable-core recipe for CatBoost (cb decays fastest vs the blend, -0.000104/h; solo 0.83978) | applying a win to a second family beats the 1/n dilution | +0.00001..+0.00004 | ~$1 | not started |
| 6 | Iterative adversarial elimination inside the core (next: feature253/254/237 after the timestamps) | fact 2 | +0..+0.00003 | $0.3 per step | after #2 |
| 7 | Drift-pruned inputs for an NN leg (RealMLP on chow; drop the 137 cols) | fact 1 | +0..+0.00003 (NN legs already gain with horizon) | ~$1 | low priority |

Not proposed (in §A.2 or contradicted by the EDA): more seeds/bags, more regularisation, recency weighting, counter
rescaling, clock-hour normalisation as a replacement for dropping (fact 4: it loses signal; the drift is multivariate).

## Results (19:55, LOG "Round-2 arms")

- #2 timestamp drop: 0.84085 / 0.84084 vs core 0.84104 -> dead. #3 PCA summaries: 0.84106 / 0.84085 -> dead.
- #4 as one model (core + N1b-A cols): 0.84108 / 0.84104 -> +0.00002, dead. As separate legs next to TS_A:
  N1b A + B +0.000025 (6/8) -> merge item once N1b full fits exist.
- #5 numeric CatBoost core: 0.83876, blend-negative -> dead. #6 / #7: not run (see LOG).
- Still open: #1 full refits of the 5 drift-robust XGB legs (Siddhant: later).
