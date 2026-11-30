# fe_hunt — find the missing feature idea (Claude Code, 2026-11-25, Siddhant's ask)

Goal: the compliant leader is 0.83609 public, we are 0.83529. Look for a feature family we have never tried,
test it on cheap CPU XGB, and push winners into the models that carry the blend (Arsen's 13 + ours).

## Harness (work/fe_hunt/harness.py)
- V2 fold. Fit = fixed random 450k of rows [0, 1.15M); valid = all 387,638 V2 rows; AUC all / h1 / h2.
- Base 704 cols = 584 numerics + 19 ordinal string codes + 49 cross dots + 49 latent sums + 3 ages.
- XGB CPU hist, depth 6, eta .1, colsample .5, lambda 10, ES 60 on V2. Same rows/seed/params for every arm.
- Keep bar: paired gain >= 2x seed noise (2 baseline seeds), and up on BOTH V2 halves.

## What we have already done (do not redo)
TE of item/author/user, counts, native cats, cross TE, date strings, group aggregates (-0.0005), num_cross top-10,
lag_diff (r>0.98 pairs), lag28, 3 of 7 counter-rate blocks, rowstats, denoise (noise lattice), regime (top author),
every embedding transform past the 49 dots (PCA kept +0.0001; k-means, Hadamard, cosines, norms, bilinear,
prototypes, linear score all <= 0). Null flags 313-622 (no signal), hour cyclic, recency weights.

## Never tried — ranked by my expected value
1. **Counter-ratio discovery over the whole file** (arm pair_ratio). CTR-style k/n features are the strongest family in
   every click/watch competition and trees approximate ratios badly. We only ever built ratios for 3 hand-picked
   blocks (36 cols) in 61-166; the 88 int64 and 199 integer-valued float counters elsewhere (189-252, 313-622) were
   never paired. Search: all count-column pairs with a <= b on 99.5% of rows, ranked by AUC gain over both parents
   on fit rows only; top 60 go in.
2. **Arsen's full counter-rate set** (arm arsen_fe): 7 window blocks + 13 trends + minute + missing count. His
   GBDTs reach 0.8406 with NO target encoding; our XGB never had 4 of his 7 rate blocks or his trends.
3. **Recovered denominators** (arm denom). ~25 columns are stored ratios k/n with small n (probe: 99% of values
   are p/q, q <= 50). The support n is invisible to trees; 0/1 and 0/40 look the same. Recover n, k, smoothed
   (k+1)/(n+20). Univariate check: smoothed beats raw on several (f332 .565 -> .589, f356 .574 -> .592).
4. **Velocity** (arm velocity): top-20 counters / age in hours for each of the 3 timestamps (items or users that
   pile up activity fast). Never built; trending signal is core in short-video recsys.
5. **Drift hedge** (arm nocycle): drop the day/night-cycling counters 255-286. Test is 24-60h after train and
   loses ~0.002 AUC at 48-60h; features that mean "what time is it" are the usual suspect. Judge on V2 h2.
6. **Residual search** (if 1-4 come up empty): fit base, then score every generated candidate (ratios, diffs,
   products of top-30, author/hour-conditioned z-scores) by correlation with the fit-row OOF residual.

## Then (only for winners)
- Confirm: 2 seeds + full fit rows on CPU (or 1 GPU run).
- Inject into Arsen's cache (row_features.py `rich` block) -> his GBDTs + TabMs all see it; retrain V2 + full
  on Modal, one GPU job at a time, with Siddhant's OK on cost. Rebuild the 19-model equal mean, submit.

## Clock (deadline 23:59 IST)
11:00-14:30 arms 1-5 (~5 min each, 2 seeds) · 14:30-15:30 confirm + combine · 15:30-19:00 GPU retrains ·
19:00-23:00 submissions.
