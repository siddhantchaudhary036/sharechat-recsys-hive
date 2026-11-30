# Claude Code claims the drift path (Siddhant 20:20): is the CV->public gap a test-period shift?

- Fact: test rows sit 0-78h after train end (median 40h). CV valid covers at most 38h (K1); V2 covers 13h.
- Steps (CPU only, local, work/drift/):
  1. Train-vs-test adversarial validation; drift-vs-gap curve, train vs test at equal gaps.
  2. If counters drift: per-row counter ratios, paired XGB proxy on the 4 merge folds.
  3. Recency weights; label-model AUC decay at 0-60h horizons (paired, same target rows).
- AV is a diagnostic only: no test statistic becomes a weight or a feature.
- Sharing the CPU with the tabr local queue: 4 threads, mmap arrays.
