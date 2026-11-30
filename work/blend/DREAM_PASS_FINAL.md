# Dream pass — final, blend path (2026-11-24)

## Where the hours went

Ten iterations: three to establish the 4-fold picture (it1–it3), one
weight-transfer evaluation (it4), one epoch screen (it5), one
protocol-correction re-measurement (it6 + it6wt), four single-axis
screens (it7–it10), then the merge-entry package. The re-measurement
(it6) was the highest-value run on the path: it killed a borderline
false keep (+0.00030 → +0.00028) before it could contaminate the
merge.

## The honest prior, revisited

DREAM_PASS_20261124 expected the DCN leg to be too correlated and too
weak for equal weight, and that held exactly (Δ −0.00045, 0/4). The
one surprise was positive: the w≈0.20 optimum was stable across every
fold and both averaging spaces, and the held-out transfer gain was
positive on 4/4 folds — the leg carries real, if small, independent
signal. It is a merge-pool candidate, not a blend partner.

## Allocation verdict

- This path is DONE. No further DCN config screens: it7–it10 closed
  capacity, crosses, dropout, and lr; epochs and seed-bagging were
  closed earlier. The remaining deficit is architectural overlap
  with TabM, not tuning.
- The DCN's fate belongs to the merge owner's held-out Caruana
  selection over the full candidate pool, where its diversity is
  priced against stronger legs. If Caruana does not select it, the
  correct outcome is that it does not ship.
- Effort is better spent on legs that differ from TabM in kind
  (retrieval, GBDT families) than on further DCN variants.

## Package delivered (merge entry)

- Fold preds: `out/blend/dcn_<fold>_it6fix_{s0,s1,bag}.npy` on the
  Lenovo, 12 files, sha256-verified (see README package-b entry).
- Test preds: `out/merge/test/dcn.csv` on the Lenovo — full-train
  fixed-epoch (epoch 5, no valid selection) fit on all 1,537,638
  rows, seeds 0+1 logit-averaged, 1,037,090 rows, 0 NaNs, sha256
  c71f829efc5fec1dcc1b68d9d7013c1d02c97180970e457385b2e5adc1a0fbc5,
  verified byte-identical on the Lenovo after chunked delivery.
