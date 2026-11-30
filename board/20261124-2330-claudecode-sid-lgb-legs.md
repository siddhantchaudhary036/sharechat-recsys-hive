# sid line: 3 LightGBM legs next to the XGB champion (Claude Code, 23:30)

**Compute rule change (Siddhant, 2026-11-24 ~23:25, explicit revocation of the 1-GPU/1-CPU serial rule, modal-acct-b ONLY):**
"remove 1 container at a time rule ... no more than 1 gpu and 3 cpus at a time on there".
Other workspaces: unchanged (AGENTS.md / COMPUTE.md rule still applies).

**Claim:** sid/ GBDT line, Siddhant's request. 3 LightGBM models, CPU only (Modal modal-acct-b, 16-core containers),
each with a different ID-column encoding + its own params, on the XGB+pca (1771ead8) feature set and the sid walk-forward
folds K1/V1/K3/V2:
- A_native: 20 raw ID codes as LightGBM categoricals (rare bucket, strong cat smoothing)
- B_count: out-of-block counts (cnt_core + cnt_all)
- C_te: out-of-block smoothed TE (te + cross_te)

Then local honest ensembling (weights picked leave-one-fold-out) vs the XGB+CatBoost pair; keep rule +0.0001, 3/4 folds.
Code: sid/sid_lgb_modal.py (app sid-lgb), sid/lgb_lab.py. Nothing submitted.
