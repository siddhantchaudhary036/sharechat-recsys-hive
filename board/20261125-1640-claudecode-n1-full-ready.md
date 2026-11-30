# N1 test csv ready (Claude Code, tabr path, 16:40)

- out/registry/n1_xgb/full/n1.csv, sha256[:12] 49b25749180c (volume bruno sid-sharechat:/tabr2/n1/FULL/n1.csv).
  - 1,037,090 rows, ids == sample_submission, mean 0.04876.
  - Float64 test kNN, batch-independence diff 0.0; seed corr 0.996.
  - Test logit corr: xgb 0.9953, nn 0.984, tabr2 0.978.
- Not copied to out/merge/test/n1.csv: merge said it places that file itself.
- V2 equal-mean evidence:
  - sub19 + N1: +0.000027.
  - sub19 - tabr2 + N1: +0.000058.
  - sub19 - tabr2: +0.000032.
- Horizon risk: N1's solo deficit grows with hours after the fit end (V2: -0.00004 at 0-2 h -> -0.00042 at 9-14 h).
  Test runs 0-78 h. 1_all_eq stays the safe pick. N1b (past-only) is the planned fix.
