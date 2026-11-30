# N1b dataset diagnostics: which columns and entities make growth / age features useful (measured on our data, CPU only)

All numbers come from one script and its outputs. Nothing here is from the web. Sources:
- Script: [work/tabr/n1b_diag.py](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/n1b_diag.py) (sha256 `aba0bd1d651c`). Stages: `A` profile, then B-E features + evaluation, then `null` calibration.
- Results: [work/tabr/results/n1b_diag.json](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json) (sha256 `4f698fb56e78`). Keys: `profile_summary`, `coverage`, `univariate`, `redundancy_with_raw`, `increments`, `per_column`, `decay`, `null_calibration`.
- Per-column profile cache: [out/tabr/n1b_diag_profile.json](file:///~/Downloads/ML-Competitions/sharechat-recsys/out/tabr/n1b_diag_profile.json) (sha256 `369e10d1321d`; all 584 columns).
- Prior facts: [LOG.md](file:///~/Downloads/ML-Competitions/sharechat-recsys/LOG.md), entries 25 Nov 16:05 and 16:20. [work/tabr/results/n3_probe.json](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n3_probe.json).

Setup:
- Fit window = rows [0, 1,150,000), 58.8 h. V2 = rows [1,150,000, 1,537,638), 13.2 h. V2 half 1 = the first 8.1 h.
- V2 rows use only fit-window history, and only history rows with t_b <= t_q - 4 h, as in N1b.
- The history lookup was checked against brute force on 1,200 random queries (item and author keys): 0 mismatches.
- Bases: ctrl XGB (V2 0.84100), N1 XGB (0.84073) and the ~20-model pool logit.
- Increment protocol: as in n3_probe.py. A logistic regression on [base logit, features] is fit on V2 half 1 and scored by AUC on half 2. The reverse direction (fit on half 2, score half 1) is also reported.
  - One change from n3: features are winsorised at the half-1 0.5 / 99.5 % quantiles. Missing history is filled with 0 and a has-history flag is added.
- Scope: "~795 numeric features" means the 797 ctrl-XGB inputs. Only the 584 raw numeric columns (NUM_COLS) can grow within an item. The other ~213 inputs are derived from the embeddings (emb_cross, latent, emb_pca).

## Q0. How to read increments here: the logistic-increment protocol has a large, feature-count-dependent noise floor

### Takeaway
- Positives are only 4.9 % of V2 rows. Because of that, k pure-noise columns cost the logistic protocol about −1e-5 (k=1), −0.00025 (k=31) and −0.0010 (k=121) of AUC, and the spread between seeds is up to ±0.0002.
- So family increments must be read as excess over a null with the same number of columns.
- Read this way, n3's "<= 0" results are largely the noise floor, not proof of no signal. But nothing measured below clears the floor convincingly either.

### Cited Findings
- Null increments over ctrl XGB, fit on half 1 and scored on half 2. Each is the mean ± SD over seeds of k N(0,1) columns, with the range in brackets. Source: [n1b_diag.json: null_calibration.ctrl_xgb](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json). The pool base gives nearly the same numbers.

  | k | mean | SD | range |
  |---|---|---|---|
  | 1 | −0.000010 | 0.000021 | [−0.000063, +0.000008] |
  | 3 | −0.000021 | 0.000033 | [−0.000071, +0.000037] |
  | 5 | −0.000028 | 0.000015 | |
  | 7 | −0.000087 | 0.000085 | [−0.000243, +0.000032] |
  | 13 | −0.000132 | 0.000092 | |
  | 31 | −0.000246 | 0.000116 | [−0.000437, −0.000107] |
  | 61 | −0.000500 | 0.000098 | |
  | 121 | −0.001048 | 0.000183 | |

- The 30-noise-column control inside the main run drew −0.000557 (half 1 → half 2) and −0.000362 (half 2 → half 1). That is a −2.7 SD draw, which shows how wide a single run can land. Source: [n1b_diag.json: increments.ctrl_xgb.noise30](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).
- XGB residual check: depth 3, base logit as base_margin, early stopping on the last 20 % of half 1. With 30 noise columns it still lost −0.00012 / −0.00011 (28 rounds). Source: [n1b_diag.json: increments.*.noise30.xgb_h1_to_h2](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).
- Rereading n3 against this null ([n3_probe.json](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n3_probe.json)):
  - TE, 2 columns: −0.00007.
  - trend, 5 columns: −0.00014. This is below the k=5 null range [−0.00005, 0.00000], so worse than noise.
  - all, 12 columns: −0.00028, about −1.6 SD versus k=13.

### Inferences
- A feature family helps on V2 only if its increment beats the size-matched null by well over one null SD. Few columns at a time (k ≤ 5) is the only regime where +1e-5..1e-4 effects are visible at all.
- When a family is *worse* than its size-matched null, it is evidence of non-stationary relationships (a sign flip between halves), not just of no signal. This happens for the trend/rate-type features below.

### Gaps
- The null for 278 columns (the `all_entity` family) was not run. A linear extrapolation gives about −0.0024.
- The null SDs come from only 3-8 seeds, so they are rough.

## Q1. Which numeric columns vary WITHIN an item over time? (top 30 + univariate V2 AUC)

### Takeaway
- 227 of 584 columns have material item-specific variation over time. That means at least 5 % of their rank variance is within-item, between-hour variation left after removing the global clock-hour mean.
- The top 30 are almost all one block, feature585-608 (plus 179/180, 362/363, 591-594, 615/616). These columns are continuously updated and drift *down* within an item (within-item correlation with time −0.06 to −0.14). But they are nearly uninformative: V2 AUC 0.48-0.53.
- The predictive item columns (the feature408-431 family, AUC 0.63-0.71) are 76-98 % item-static and move only a little.
- N1b's current growth list (418 / 53 / 430 / 515) sits at ranks 249-310 of 584 by item-specific movement.

### Cited Findings
- Method: decomposition of rank-transformed values on fit rows, keyed by (item, clock hour) cells with ≥ 3 rows. Those cells cover 60 % of fit rows; 98 % of fit rows belong to items with ≥ 2 rows.
  - static = between-item share.
  - time = between-hour within-item share, noise-corrected.
  - row = within-cell share.
  - time_resid = time share after removing the global clock-hour mean.
  - Source: [n1b_diag.py stage_a2](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/n1b_diag.py); [n1b_diag.json: profile_summary.coverage](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).
- Raw-variance shares were rejected because outliers and zero-inflation dominate them. Example: feature179 has a raw time share of 0.54, yet 99.5 % of same-item row pairs ≥ 2 h apart are equal. Source: [n1b_diag_profile.json: cols.feature179](file:///~/Downloads/ML-Competitions/sharechat-recsys/out/tabr/n1b_diag_profile.json).
- Column classes (out of 584). Source: [n1b_diag.json: profile_summary.class_counts](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).
  - 68 are item-static (static ≥ 0.95). feature54 is exactly static (1.000).
  - 227 are item-specific time-varying (time_resid ≥ 0.05).
  - 257 are row-level (row ≥ 0.5).
  - 291 are user-static (within-user SD share ≥ 0.95).
  - 86 are author-level: equal across different items of the same author within 15 min at least 0.3 above the base equality rate.
  - 1 is clock-like: feature3, global-hour share 1.000.
- The asked-for statistic, within-item SD / total SD, does not find growth columns on its own. The top 30 by that ratio (0.98-0.997) are all viewer-level columns (user-static ≈ 1.0, item time_resid ≈ 0). Examples: feature325 / 326 / 324 / 92. Source: [n1b_diag.json: profile_summary.top30_by_raw_sd_ratio](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).
- Top 30 by item-specific time variation. Source: [n1b_diag.json: profile_summary.top30_time_varying](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).
  - Columns: rank time_resid / rank static / raw within-item SD ratio / within-item corr with time / P(equal) for same-item rows < 15 min apart / V2 AUC.

  | col | time_resid | static | SD ratio | corr_t | P(eq) <15 min | AUC V2 |
  |---|---|---|---|---|---|---|
  | feature179 | .584 | .274 | .798 | +.001 | .994 | .492 |
  | feature592 | .529 | .279 | .884 | −.062 | .823 | .487 |
  | feature594 | .526 | .246 | .849 | −.094 | .600 | .516 |
  | feature180 | .521 | .187 | .880 | +.001 | .994 | .494 |
  | feature588 | .498 | .240 | .820 | −.103 | .452 | .497 |
  | feature585 | .488 | .253 | .785 | −.124 | .227 | .488 |
  | feature595 | .483 | .255 | .784 | −.120 | .228 | .484 |
  | feature599 | .481 | .242 | .790 | −.126 | .227 | .497 |
  | feature587 | .479 | .235 | .832 | −.094 | .450 | .499 |
  | feature596 | .477 | .242 | .774 | −.129 | .228 | .482 |
  | feature586 | .477 | .239 | .775 | −.135 | .226 | .486 |
  | feature605 | .476 | .256 | .783 | −.124 | .176 | .489 |
  | feature590 | .472 | .237 | .835 | −.098 | .509 | .499 |
  | feature601 | .466 | .245 | .789 | −.129 | .173 | .499 |
  | feature600 | .466 | .230 | .781 | −.138 | .226 | .495 |
  | feature606 | .465 | .242 | .773 | −.136 | .174 | .487 |
  | feature593 | .461 | .257 | .863 | −.082 | .598 | .520 |
  | feature603 | .461 | .234 | .802 | −.125 | .185 | .512 |
  | feature607 | .459 | .236 | .798 | −.128 | .173 | .508 |
  | feature602 | .445 | .232 | .781 | −.143 | .172 | .498 |
  | feature589 | .445 | .231 | .849 | −.086 | .506 | .500 |
  | feature604 | .437 | .224 | .794 | −.139 | .185 | .512 |
  | feature591 | .436 | .291 | .904 | −.056 | .822 | .484 |
  | feature608 | .436 | .225 | .790 | −.143 | .172 | .507 |
  | feature597 | .429 | .278 | .789 | −.115 | .309 | .501 |
  | feature363 | .426 | .436 | .809 | −.002 | .475 | .464 |
  | feature598 | .422 | .273 | .774 | −.126 | .309 | .500 |
  | feature616 | .388 | .199 | .865 | −.044 | .409 | .495 |
  | feature362 | .378 | .380 | .863 | −.002 | .560 | .468 |
  | feature615 | .360 | .215 | .880 | −.037 | .409 | .488 |

- Predictive and moving columns, ranked by |fit-row AUC − .5| × sqrt(time_resid). Fit-row AUC was used so V2 labels never chose the columns. Source: [n1b_diag.json: profile_summary.top30_predictive_moving](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).
  - Leaders, with time_resid / static / V2 AUC:

    | col | time_resid | static | AUC V2 |
    |---|---|---|---|
    | feature428 | .111 | .830 | .655 |
    | feature429 | .101 | .855 | .663 |
    | feature413 | .126 | .807 | .645 |
    | feature416 | .068 | .891 | .689 |
    | feature408 | .076 | .880 | .677 |
    | feature412 | .142 | .759 | .633 |
    | feature409 | .068 | .906 | .687 |
    | feature417 | .058 | .917 | .699 |

  - In this family, only 17-19 % of same-item row pairs < 15 min apart are equal, and 0.1-14 % of pairs ≥ 2 h apart. These columns update between almost every pair of rows, by small amounts.
- N1b's current GROW columns. Source: [n1b_diag.json: profile_summary.cur4](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).

  | col | time_resid | rank | static | AUC V2 |
  |---|---|---|---|---|
  | feature418 | .017 | 295 | .974 | .711 |
  | feature53 | .013 | 306 | .988 | .611 |
  | feature430 | .045 | 249 | .944 | .665 |
  | feature515 | .012 | 310 | .979 | .469 |

  - feature53 has the largest within-item correlation with time among them (+.166). This matches LOG 16:20 (+0.14).
- The strongest viewer-level columns are 75-80 % within-item row-level and ≈ 1.0 user-static: feature346 (AUC .690), feature352 (.685), feature340 (.685), feature480 (.671). Users recur in only 5.6 % of V2 rows (LOG 16:05), so these have no usable exact-entity history. Sources: [n1b_diag.json: profile_summary.top20_auc_v2](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json); [LOG.md 16:05](file:///~/Downloads/ML-Competitions/sharechat-recsys/LOG.md).

### Inferences
- In this dataset, "moves within an item" and "predicts the label" are almost disjoint.
  - The columns that move most are weak.
  - The strong item columns are near-static snapshots, which the row already carries.
- The 585-608 block looks like recency-window item counters that decay. They are the natural "growth" columns by construction but carry little label signal.
- If N1b keeps growth columns, the dataset-justified candidates are the 408-431 / 412-413 / 428-429 family. N1b's current 418 / 53 / 515 barely move within an item.

### Gaps
- The semantic meaning of the columns is unknown (anonymised features), so "counter", "rate" and "recency window" are interpretations.
- The rank-based shares are dominated by popular items: (item, hour) cells with ≥ 3 rows cover only 60 % of fit rows.

## Q2. Exact-item, past-only growth for V2 rows: univariate AUC and increments over ctrl / N1 / pool

### Takeaway
- Exact-item growth (own value minus the item's last fit value ≥ 4 h earlier, `dlast`; minus the item's past fit mean, `dmean`) has univariate V2 AUC 0.52-0.55 for predictive columns. It is ~0.47-0.51 for the top time-varying block.
- No growth family beats its size-matched null over ctrl XGB or the pool. Single-column increments of +0.00003 to +0.00006 (feature416 / 417 / 428 / 429) are within what picking the best of 60 null draws gives.
- The most decision-relevant finding is train/serve skew: `dlast` and `rate` are 2.5× weaker on late-fit rows than on V2 rows, and flip sign for a third of columns. `dmean` is much more stable.

### Cited Findings
- History coverage. Source: [n1b_diag.json: coverage](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).
  - V2 rows: 88.9 % have item history ≥ 4 h old, with gap to the last history row median 9.8 h and p90 17.3 h.
  - Late-fit rows (the last 13.2 h of the fit window, 150k sample, past-only within fit): 97.2 % have history, gap median 4.6 h and p90 10.1 h.
- Univariate AUC of `dlast` / `dmean` for N1b's current GROW columns. V2 vs late-fit `dlast` AUC: 418 .519 / .524, 430 .533 / .531, 515 .544 / .539. Source: [n1b_diag.json: univariate](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).

  | col | dlast | dmean |
  |---|---|---|
  | feature418 | .519 | .545 |
  | feature53 | .526 | .528 |
  | feature430 | .533 | .541 |
  | feature515 | .544 | .532 |

- Train/serve skew (late-fit vs V2) over 60 item-growth columns. Source: [n1b_diag.json: univariate](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json), computed from `auc_v2` / `auc_late_fit` / `mean_shift_sd(v2-late)`.
  - `dlast`: mean |AUC−.5| is .0198 on V2 vs .0079 late-fit. 20 / 60 columns flip direction. Median |mean shift| is 0.07 V2-SD, max 0.41.
  - `rate` (dlast / gap): .0201 vs .0077, 19 / 60 flips.
  - `dmean`: .0233 vs .0164, only 2 / 60 flips.
  - Worst flips, V2 vs late-fit `dlast` AUC:

    | col | V2 | late-fit | mean shift |
    |---|---|---|---|
    | feature413 | .540 | .484 | +0.41 SD |
    | feature429 | .535 | .496 | +0.36 SD |
    | feature412 | .528 | .491 | |
    | feature428 | .531 | .502 | +0.24 SD |

- Family increments, half 1 → half 2, over ctrl / N1 / pool, with excess over the size-matched null (ctrl). Source: [n1b_diag.json: increments](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json), [null_calibration](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).

  | family | k | ctrl | N1 | pool | excess vs null (ctrl) | reverse direction (h2 → h1), ctrl |
  |---|---|---|---|---|---|---|
  | cur4 `dlast` | 5 | −0.000028 | −0.000033 | −0.000038 | ≈ 0 | +0.000033 |
  | cur4 `dmean` | 5 | −0.000001 | −0.000001 | −0.000012 | +0.000027 (≈ 1.8 null SD) | +0.000023 (≈ +0.00005 vs null) |
  | grow30 `dlast` | 31 | −0.000510 | −0.000526 | −0.000483 | −0.00026 (−2.3 SD, worse than noise) | |
  | grow30 `dmean` | 31 | −0.000323 | | | −0.00008 | |
  | grow30 `rate` | 31 | −0.000195 | | | | −0.000844 (−0.0006 vs null, ≈ −7 SD) |
  | growP `dlast` | 31 | −0.000293 | | | −0.00005 | |
  | growP `dmean` | 31 | −0.000321 | | | −0.00008 | |
  | growP `rate` | 31 | −0.000121 | | | +0.00013 | −0.000692 (≈ −6 SD) |
  | growP all | 121 | −0.000775 | | | +0.00027 (≈ 1.5 SD) | −0.00268 (≈ −11 SD vs null −0.00097) |
  | grow30 all | 121 | −0.001037 | | | ≈ 0 | −0.002749 |

- XGB residual check, half 1 → half 2, over ctrl / pool. Source: [n1b_diag.json: increments.*.*.xgb_h1_to_h2](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).

  | family | ctrl | pool | rounds kept |
  |---|---|---|---|
  | cur4 `dlast` | −0.000001 | +0.000001 | 0-2 |
  | growP all | −0.000020 | −0.000009 | 30 |
  | grow30 all | −0.000265 | +0.000009 | |
  | all entity features | −0.000092 | −0.000185 | |

  The trees found nothing to split on for cur4 `dlast`.
- Per-column increments, [base, dlast, dmean, has-history], half 1 → half 2. Source: [n1b_diag.json: per_column](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).
  - Over ctrl: 11 / 60 positive, mean −0.000028. The k=3 null mean is −0.000021, SD 0.000033.
  - All 11 positives are predictive-moving columns:

    | col | ctrl | N1 | pool |
    |---|---|---|---|
    | feature429 | +0.000061 | +0.000045 | +0.000046 |
    | feature416 | +0.000058 | +0.000059 | +0.000052 |
    | feature417 | +0.000055 | +0.000051 | +0.000045 |
    | feature428 | +0.000032 | | |

  - 0 / 30 of the pure time-varying block are positive.
  - N1b's current columns over ctrl: 418 −0.000009, 53 −0.000002, 430 +0.000017, 515 −0.000022.
- N1-style kNN deltas (own − video-space neighbour mean; V2 neighbours are all fit rows, so past). Source: [n1b_diag.json: univariate.nbr_*, increments.*.cur4_nbr_*](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).
  - Univariate AUC is higher than exact-item `dlast`: k100 .579 / .566 / .589 / .539 and k10 .541-.561 for 418 / 53 / 430 / 515.
  - Increments, half 1 → half 2 (reverse direction in brackets):

    | base | k10 | k100 |
    |---|---|---|
    | N1 | +0.000057 (+0.000110) | +0.000071 (+0.000085) |
    | ctrl | −0.000052 | −0.000021 |
    | pool | −0.000050 | −0.000021 |

- Redundancy: the exact-item `dlast` / `dmean` columns have max |Spearman| 0.22-0.44 with any raw column, so they are not already in the row. Source: [n1b_diag.json: redundancy_with_raw](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).

### Inferences
- Growth columns built against "last value seen in train" depend on the gap.
  - On fit rows the gap is ~4.6 h; on V2 it is ~10 h; on the 0-78 h test horizon it will be larger still.
  - The label relationship of `dlast` / `rate` changes sign across that range for a third of columns. The reverse-direction collapse of the `rate` families (−6 to −7 null SDs) is the same non-stationarity seen from the other side.
  - A model trained on fit rows would learn the late-fit relationship (|AUC−.5| ≈ .008) and meet the V2 / test one (≈ .020, sometimes opposite).
- `dmean` (own minus the item's own past mean) is the stable form: 2 / 60 flips, closer AUC levels, and the only small family with a positive excess over null in both directions (cur4 `dmean` +0.00003 / +0.00005).
- If N1b keeps a growth arm, the dataset-justified version is `dmean` on a few predictive-moving columns, keeping k small. Candidates: 416, 417, 428, 429, plus 430 and 418 from the current list. Not `dlast` / `rate`, and not the high-movement 585-608 block.
  - Expected value is about +0.00000 to +0.00005 at best.
- The kNN delta helps only over N1, not over ctrl or pool. This suggests it corrects N1's train/serve skew in how neighbour means are used (fit-row neighbours are 54 % future), not new information. That supports N1b's past-only neighbour change itself more than its growth columns.

### Gaps
- No fit-row (training-time) increment was measured. The late-fit comparison is univariate only.
- What N1b-trained XGB would actually do with these columns needs a GPU run (not done here).
- `dmean` was computed over all past fit rows of the item. A recency-weighted mean was not tried.

## Q3. Author-level (feature23) growth

### Takeaway
- 86 columns are author-level by the equality test. The 15 that move most within an author over hours are the feature609-622 block (plus 441 / 443 / 444 / 522).
- They are weak (V2 AUC 0.45-0.515), and their author growth adds nothing: about +0.00003 over its size-matched null, with the XGB check negative.

### Cited Findings
- The author time-varying columns. Source: [n1b_diag.json: profile_summary.author_time_varying](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).
  - Same-author / different-item rows < 15 min apart are equal 75-83 % of the time, against a 36-49 % base rate.
  - Author time_resid 0.21-0.38, author-static 0.10-0.54, item-static only 0.20-0.58.
  - Examples:

    | col | author time_resid | V2 AUC |
    |---|---|---|
    | feature616 | .381 | .495 |
    | feature441 | .363 | .453 |
    | feature615 | .357 | .488 |

- Author history coverage: 94.9 % of V2 rows, 98.9 % of late-fit rows. Source: [n1b_diag.json: coverage](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).
- Univariate AUC of author `dlast` / `dmean`: 0.469-0.497 on V2; 0.485-0.517 on late-fit; 7 / 30 flip direction. Source: [n1b_diag.json: univariate.ag_*](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).
- Family increment (k=31). Source: [n1b_diag.json: increments.*.author_grow](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).

  | base | half 1 → half 2 | half 2 → half 1 |
  |---|---|---|
  | ctrl | −0.000219 | −0.000185 |
  | N1 | −0.000188 | |
  | pool | −0.000213 | |

  - The null for k=31 is −0.000246 ± 0.000116, so the excess is about +0.00003.
  - XGB residual: −0.000325 (ctrl, 54 rounds) and −0.000023 (pool).
- Prior context: the top author covers 44 % of rows (LOG 16:05). Source: [LOG.md 16:05](file:///~/Downloads/ML-Competitions/sharechat-recsys/LOG.md).

### Inferences
- Author-level temporal features are dead for N1b. The moving author columns carry ~no label signal.
- Author-keyed history is dominated by one author, so it is close to a global time series.

### Gaps
- The author-level test (an equality lift) can be fooled by zero-inflated columns. Some author-level columns may have been missed.

## Q4. Item / author age and staleness (time since first seen, time since last seen; past-only)

### Takeaway
- Age and staleness features are weak (V2 AUC 0.43-0.50).
- They are largely redundant with in-row counters: item log-count vs feature212 (ρ 0.92); author log-count vs feature273 (ρ 0.955); item age vs feature237 (ρ 0.68).
- Their increments are at the null.
- They have the largest train/serve shift measured: +1.0 to +1.6 V2-SD between late-fit and V2 rows. For V2 / test rows they encode the hours since the end of the train window.

### Cited Findings
- Univariate AUC, V2 / late-fit. Source: [n1b_diag.json: univariate](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).

  | feature | V2 | late-fit |
  |---|---|---|
  | item_age_first_h | .477 | .472 |
  | item_since_last4_h | .496 | .498 |
  | item_since_last_any_h | .495 | .494 |
  | item_logn_any | .475 | .496 |
  | author_age_first_h | .466 | .458 |
  | author_since_last_any_h | .497 | .558 |
  | author_logn_any | .432 | .434 |
  | item has-history flag | .485 | .502 |

- Shift (V2 mean − late-fit mean, in V2 SD), with SD ratio V2 / late-fit where measured. Source: [n1b_diag.json: univariate](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).

  | feature | shift | SD ratio |
  |---|---|---|
  | item_age_first_h | +1.16 | |
  | item_since_last_any_h | +1.03 | 1.51 |
  | author_age_first_h | +1.58 | |
  | author_since_last_any_h | +1.26 | 1.76 |

- Redundancy with raw columns (max |Spearman| on a 40k V2 sample). Sources: [n1b_diag.json: redundancy_with_raw](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json); [n1b_diag_profile.json](file:///~/Downloads/ML-Competitions/sharechat-recsys/out/tabr/n1b_diag_profile.json).

  | feature | best raw column | ρ |
  |---|---|---|
  | item_logn_any | feature212 | 0.92 |
  | author_logn4 | feature273 | 0.955 |
  | item_age_first_h | feature237 | 0.68 |
  | item_since_last_any_h | feature3 | 0.59 |
  | author_since_last_any_h | feature3 | 0.81 |

  - feature212: item-static .925, within-item corr with time +.20, so it acts like the item's running row count.
  - feature237: item-static .963, equal for 70 % of same-item pairs ≥ 2 h apart, within-item corr with time +.33, so it is a step-wise item counter.
  - feature3 is the clock (global-hour share 1.000).
- Increments, half 1 → half 2 (k=6). Source: [n1b_diag.json: increments](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).

  | family | ctrl | N1 | pool | reverse, ctrl |
  |---|---|---|---|---|
  | item age | −0.000029 | +0.000004 | −0.000023 | −0.000079 |
  | author age | −0.000090 | −0.000075 | −0.000086 | |

  - The null at k=5-7 is −0.00003 to −0.00009.
  - XGB residual for item age: +0.000003 / +0.000006, with 1 round kept.
- Prior: n3's item gap_h had AUC .512 and was inside the "trend" set at −0.00014. Source: [n3_probe.json](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n3_probe.json).

### Inferences
- Exact-entity age / since-last columns should not be added to N1b.
- By the same mechanism, N1b's planned "neighbour age (k10, hours)" column is suspect.
  - For valid / test queries, the bank ends at the train end, so neighbour age grows with the serving horizon. Train rows never see that range.
  - Capping it, or using it only as a relative quantity (age relative to the query's own gap to bank end), would remove the horizon component.
  - This is an inference from the measured +1.0 to +1.6 SD shift of the exact-entity analogues. N1b's neighbour-age column itself was not measured here.

### Gaps
- The kNN neighbour-age column of N1b (`*_past.npy`) was not built locally, so its shift was not measured directly. It needs the past-only kNN, which is a GPU job in N1b.

## Q5. Does the value of growth / age features decay or grow with hours after the fit end?

### Takeaway
- There is no clean monotone decay. History coverage falls (98 % → 85-88 %) and the gap to history rises (median 4.3 h → 12.1 h).
- The univariate AUC of the predictive-moving `dlast` columns rises from 0-2 h to 5-9 h (.51-.52 → .54-.565), then collapses at 9-14 h (.50-.51).
- N1b's current four columns are flat (.51-.55).
- Per-bucket logistic increments stay inside the noise floor in every bucket. The cur4 `dlast` set is mildly positive only in the first 5 h.

### Cited Findings
- Buckets (hours after the fit end). Source: [n1b_diag.json: decay.bucket_n, decay.coverage_by_bucket](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).

  | bucket | rows | item has-history | gap median (h) |
  |---|---|---|---|
  | 0-2 | 46,716 | .980 | 4.3 |
  | 2-5 | 78,587 | .912 | 4.5 |
  | 5-9 | 93,515 | .846 | 7.9 |
  | 9-14 | 168,820 | .877 | 12.1 |

- Univariate AUC by bucket (0-2 / 2-5 / 5-9 / 9-14 h). Source: [n1b_diag.json: decay.univariate_by_bucket](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json).

  | feature | 0-2 | 2-5 | 5-9 | 9-14 |
  |---|---|---|---|---|
  | `dlast` feature429 | .514 | .553 | .565 | .508 |
  | `dlast` feature428 | .520 | .551 | .558 | .500 |
  | `dlast` feature413 | .525 | .553 | .564 | .515 |
  | `dlast` feature515 | .540 | .537 | .543 | .547 |
  | `dlast` feature430 | .535 | .528 | .530 | .535 |
  | `dlast` feature418 | .517 | .511 | .520 | .523 |
  | item_since_last_any_h | .491 | .521 | .486 | .518 |
  | author_since_last_any_h | .501 | .533 | .492 | .530 |

- Cross-fitted logistic increment over ctrl by bucket. The model is fit on one half and scores the other, so the 5-9 h bucket mixes both models. Source: [n1b_diag.json: decay.ctrl_xgb](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json). The pool base is near-identical ([decay.pool](file:///~/Downloads/ML-Competitions/sharechat-recsys/work/tabr/results/n1b_diag.json)).

  | family | 0-2 | 2-5 | 5-9 | 9-14 |
  |---|---|---|---|---|
  | noise30 | −.00043 | −.00034 | −.00057 | −.00055 |
  | cur4 `dlast` | +.00007 | +.00003 | −.00017 | −.00004 |
  | cur4 `dmean` | −.00002 | +.00001 | −.00009 | −.00002 |
  | item age | −.00010 | −.00016 | −.00018 | −.00002 |
  | growP `dlast` | −.00002 | −.00017 | −.00062 | −.00029 |
  | growP all | −.0032 | −.0032 | −.0015 | −.0008 |
  | author growth | −.00021 | −.00023 | −.00024 | −.00027 |

  - Large families are worst in the early buckets, which the half-2-fitted model scores.

### Inferences
- The signal is not stable in the serving horizon.
  - The best growth columns peak mid-window and vanish late.
  - Large families fitted on later rows fail on earlier rows.
  - Both point to time-of-day / regime effects interacting with the history gap, not to a smooth decay.
- Test spans 0-78 h, mostly beyond the 13 h V2 measures. Gap-dependent features (`dlast`, `rate`, since-last, age) will drift further there. Only gap-insensitive forms (`dmean`, or neighbour means themselves) have a chance to hold.

### Gaps
- V2 covers only 13.2 h, so the 13-78 h test horizon cannot be measured.
- The bucket increments mix two half-fitted models. The per-bucket base AUCs differ, so the bucket deltas are not directly comparable across buckets.
- There is no repeat across seeds or folds (V2-only CV rule).
