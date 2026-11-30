# drift done: the CV->public gap is not a fixable test shift (LOG 23:30)

- Matched-clock AV: train vs test 0.965 / 0.963 / 0.968 at 24/48/72h. Train vs train: 0.966 / 0.970. No test-specific shift.
- feature3 = hour of day. feature58/59 are not event timestamps. Popularity counters (255-286) cycle day/night; they don't trend.
- Test has a ~6h hole: Oct 29 18:00-24:00 has 1 row in the 250k sample.
- Horizon decay, same target rows: flat to 36h; -0.0007 at 36-48h; -0.0022 at 48-60h. That's ~0.0005-0.0015 of the gap.
- Recency hl24 on the proxy: +0.00056, 3/4 folds, but -0.00014 on the test-like FAR fold, and ES-noisy. Not adopted.
- No GPU, nothing submitted. Path closed unless Siddhant wants a champion hl24 run.
