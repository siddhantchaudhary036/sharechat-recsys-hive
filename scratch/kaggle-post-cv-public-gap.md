**Title:** CV vs public LB gap (~0.005 AUC): how much is the time horizon? Some measurements

---

Our walk-forward CV is consistently about **0.005 AUC above our public LB score**. Some public notebooks show a similar drop from holdout to LB. We tried to find out why, and wanted to share what we measured and ask whether others see the same.

**The setup that made us suspicious**

- Train covers about 72h and test covers the following 78h. Test rows sit **0 to 78h after the end of train, median about 40h**.
- A time-based validation split at the end of train only tests short horizons. Our folds covered 0 to 38h at best, and our latest fold only 0 to 13h.
- So about half the test rows sit further from the training data than anything our CV measures.

**1. Is the test set a shifted distribution? Not really.**

We trained a classifier to tell two time periods apart (adversarial validation), always comparing periods **at the same hours of the day**.

One trap first: one of the masked integer features behaves exactly like **hour of day**. Without matching hours, any two periods look perfectly separable (AUC 1.0), and the check tells you nothing.

| Gap between the two periods | train vs train | train vs test |
|---|---|---|
| 24h | 0.966 | 0.965 |
| 48h | 0.970 | 0.963 |
| 72h | n/a | 0.968 |

- Any two days are easy to tell apart, because new posts and new users appear every day.
- But test is no more different from train than one train day is from the next, and that does not grow with distance.
- The features that separate days most are the large count features. Inside train they cycle with day and night rather than growing over time, and test follows the same cycle.

**2. Does a model get worse the further it predicts ahead? A little, and mostly past ~36h.**

We kept the same target rows (the last 12h of train) and scored them with identical models trained on 12h windows further and further back in time. Only the distance changes.

| Horizon | 0-12h | 12-24h | 24-36h | 36-48h | 48-60h |
|---|---|---|---|---|---|
| AUC change vs 0-12h | n/a | -0.0000 | -0.0004 | -0.0007 | **-0.0022** |

- AUC is flat for about a day and a half, then drops, faster beyond 48h.
- About half the test rows are more than 40h past the end of train. By our rough estimate, this accounts for about **0.0005 to 0.0015** of the gap, not all of it.
- Caveat: the furthest window is the first 12h of the dataset, where the history-based features may be less complete.

**3. Does weighting recent rows more fix it? Not that we could measure.**

We tried an exponential recency weight on training rows: half-life 24h and 12h.

- On the normal folds the results were noisy, from -0.0006 to +0.0016 per fold.
- On a fold built to mimic the test horizon (valid rows 24 to 42h after the training window), it changed AUC by -0.00014.

**Our current read**

The time horizon explains a real but small part of the gap. Most of it seems to be that the test days are simply harder to predict, not that the data shifted in a way we can correct.

**Questions for others**

1. Do you see a similar CV-to-public drop, and how large is it?
2. Has anyone found a validation setup whose score tracks the public LB better, for example a fold with a gap between train and valid?
3. Does anyone know whether the public/private split is random or by time? One evening in the test period (Oct 29, 18:00 to 24:00) seems to have almost no rows, which made us wonder how test was sampled.

Happy to hear if anyone has measured this differently.
