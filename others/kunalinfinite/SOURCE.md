# Source: Kunal Aarse notebook "sharechat_fast_xgb_v3_targeted_interactions"

- **Who:** Kunal Aarse (@kunalinfinite), public LB 0.83383 (rank 80 on 2026-11-24)
- **Link:** https://www.kaggle.com/code/kunalinfinite/sharechat-fast-xgb-v3-targeted-interactions
- **Date pulled:** 2026-11-24 23:40 via `kaggle kernels pull -m` (last run 2026-11-18). GPU T4.
- **Licence:** none stated (Kaggle default). Read-only reference.
- **What:** XGBoost on 1,233 base features (hashed string IDs, date parts, all raw embedding dims, matched-pair geometry, 42 cross-pair cosines), "plus_deeper" on 1,744 features (adds per-dim u_j*v_j and |u_j-v_j| for the 7 matched pairs, plus adjacent-column numeric products/differences). Single 75%-time split. Also an untested DCNv2 cell, a LightGBM cell and a GRU cell.
- **Known score:** claimed valid .839551 / .839688, blend .840214, public .83383. The notebook has no saved outputs; the markdown calls it "an unexecuted update".
- **Compliance read:** row-local only (asserted in-notebook); no request_id, no test statistics.
