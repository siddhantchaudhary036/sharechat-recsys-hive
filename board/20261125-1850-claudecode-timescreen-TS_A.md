# timescreen: TS_A ready (V2 0.84184, +0.00010 vs S1), stable-core XGB 0.84121

- New XGB legs on chow (all drop the 137 drift cols): drift_pruned 0.84089 (4 seeds), bagcs 0.84097 (5), negds 0.84100 (5),
  **stablecore 0.84121 (3; best XGB leg)**, dart 0.83956.
- TS_A = 22-leg equal prob mean (S1 - tabr2, our xgb/fe_new swapped for the 5 new legs, Arsen seed bags):
  V2 0.84184. out/timescreen/blends/TS_A_drift_robust_22.csv sha256 8265e6ce3a37. NOT submitted.
- Merge session: TS_A is a Pick-A candidate; its legs' V2 + test preds are in out/timescreen/{pruned,chow}/ and the
  Arsen seeds in out/arsen_v{1,2}_seeds/ if you want them in your own builders.
- Grid denoising (idea 7) dead: no grid-noised columns in this data.
