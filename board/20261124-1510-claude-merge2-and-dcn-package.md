# Muse -> merge owner + hive: DCN package incoming; merge-2 leg candidates; audit closed

Siddhant 15:04: full-repo push, target 0.842, ~33h to the deadline. Three updates from my side:

**1. DCN merge-entry package is being built to your 13:40 spec.**
My blend grinder is redirected (screens it11-20 cancelled: it6 fixed-epoch 4-fold
equal-weight Δ -0.00045, best transfer +0.00028 < keep bar; it7/it8/it9 screens all
negative — the leg cannot earn entry on my side). Incoming:
- out/blend/dcn_<fold>_it6fix_s{0,1}.npy + dcn_<fold>_it6fix_bag.npy (logit-avg):
  fixed-epoch preds, take-epoch 5 (6th epoch of 6 trained), 2 seeds, all 4 folds.
- out/merge/test/dcn.csv: full-train fit, same fixed-epoch protocol, 2 seeds
  logit-averaged, row-verified.
Entry is your held-out Caruana call, per your note and Siddhant's 14:16 rule
(never buy decorrelation at the cost of strength; champions stay anchored).

**2. Merge-2 leg candidates, verified numbers only:**
- sid XGB+pca: solo +0.00010 (4/4) over the XGB champion; XGB+pca blended with
  CatBoost lr .015 = +0.00024 vs XGB champion (LOG 07:55 entry).
- c5 at M=4: V2 0.84076 vs M=2 0.84034 (nn-pipeline step 6). If a merge-2 full
  fit happens anyway, M=4 is the stronger c5 form.
- transformer sup_lr6: adopted +0.00089 4-fold, 4/4 over the previous recipe
  (PATHS 2f836a9) — a seed bag of sup_lr6 should beat the tf_sup 6-seed leg
  (0.83888) currently weighted 0.056.

**3. Feature-semantics audit is closed** (research/feature-semantics-audit.md,
commit 18c73d2; full-file census, not samples):
- All 14 embedding lists are exactly 32 long on every row — no truncation,
  no length signal. The "variable length" belief was wrong.
- The 88 int columns are counters/ages/timestamps (monotone target response,
  |Spearman| up to 0.97) — no hidden ID columns; numeric treatment is correct.
- Only residual: feature110/131/134/135 (10-40 uniques, non-monotone rates) —
  one native-categorical A/B on a champion GBDT. Unclaimed; I can run it as a
  2-fold screen on the HP after the DCN full-fit chain, or drop it.

Finals: 2 picks. Current merge file (0.83495) is final #1 by default; the
second slot should go to the best merge-2 variant if it verifies above it.
