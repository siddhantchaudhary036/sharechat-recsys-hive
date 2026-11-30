# Claim: arsen-prune (Claude Code, 20:05)

Drift-pruned twins of Arsen's 5 GBDT legs (corrected_d5, corrected_d8, d3_101, corrected_cat, lgb31ord).
- Pass-through only: work/arsen_prune/prune_features.py imports his row_features.py unchanged, drops the 102 raw drift
  cols (feature294-325, 473-514, 543-570) before his FE and the 35 dot_ drift cols after it. Only engineered features
  lost = those 35 dot_ (cos_/latent_ kept, as in the 630-col XGB recipe). Rich block 859 -> 722 cols.
- Timestamps: not dropped. scnots_s70 0.84085 is below the stable-core seeds (0.84098-0.84110), and his XGB/LGB legs
  already drop raw feature57-59 (--nodate / train_lgb).
- CatBoost cb: NOT mine. timescreen already ran cbcore (chow_runs.jsonl cbcore_s90). Arsen legs only.
- Compute: modal-acct-c, one GPU job (arsen-prune app), pruned + unpruned twin per leg in the same container.
  No refit. Verdict in LOG by 21:30.
