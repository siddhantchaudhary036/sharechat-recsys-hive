"""Step 3a: does label-model AUC decay with horizon beyond the 38h CV can see? Paired design, CPU.
Same target rows (train hours [60,72), all rows) scored by proxy XGBs fit on 12h windows [s, s+12), s = 0..48 step 12,
i.e. horizons 48/36/24/12/0 h. Train starts 18:00 so s=0,24,48 are night windows and s=12,36 day windows:
compare within a phase. Fixed 400 rounds (no early stopping, no oracle). 150k rows sampled per fit window.
Usage (repo root): python work/drift/decay.py -> work/drift/results/decay.json"""
import json, time, sys
import numpy as np, xgboost as xgb
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "work/drift"); from common import *

P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", max_depth=8, eta=0.1, subsample=0.8,
         colsample_bytree=0.5, min_child_weight=5, reg_lambda=10.0, max_bin=128, nthread=4)
t0 = time.time()
tgt = np.flatnonzero(H_TR >= 60); Xt = feats(tgt); yt = y[tgt]; ht = H_TR[tgt]
res = {"target_h": [60, 72], "n_target": len(tgt), "runs": []}
for s in (48, 36, 24, 12, 0):
    rows = sample((H_TR >= s) & (H_TR < s + 12), 150_000, s)
    b = xgb.train(P, xgb.DMatrix(feats(rows), y[rows], feature_names=NAMES), 400)
    p = b.inplace_predict(Xt)
    r = dict(fit_h=[s, s + 12], phase="night" if s % 24 == 0 else "day", horizon_h=60 - (s + 12),
             auc=roc_auc_score(yt, p), auc_60_66=roc_auc_score(yt[ht < 66], p[ht < 66]), auc_66_72=roc_auc_score(yt[ht >= 66], p[ht >= 66]))
    res["runs"].append(r)
    print(f"fit [{s},{s+12})h {r['phase']:5s} horizon {r['horizon_h']:2d}-{r['horizon_h']+12}h: AUC on [60,72) {r['auc']:.5f}"
          f"  ([60,66) {r['auc_60_66']:.5f}  [66,72) {r['auc_66_72']:.5f})  [{time.time()-t0:.0f}s]", flush=True)
json.dump(res, open("work/drift/results/decay.json", "w"), indent=1, default=float)
print("saved work/drift/results/decay.json")
