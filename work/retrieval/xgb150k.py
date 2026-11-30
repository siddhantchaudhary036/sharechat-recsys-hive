"""XGB on the retrieval sandbox's exact 150k split, for correlation testing.

Feature recipe = sid's champion signature (base + emb_cross, raw dims dropped),
built from smoke.load_smoke_frame(crosses=True) which includes ID numerics.
Params = the hive's verified XGB line (_XGB_A in work/gbdt-zoo/zoo2_configs.py,
the xgb_f1_a config, CV 0.83085). Split identical to train.py: first 150k rows
in time order, fit = first 80%, val = last 20%.
"""
import sys, json, time
import numpy as np
sys.path.insert(0, ".")
from smoke import load_smoke_frame
from sklearn.metrics import roc_auc_score
import xgboost as xgb

DATA = sys.argv[1]
t0 = time.time()
X, y = load_smoke_frame(DATA, 150000, crosses=True)
n_fit = int(0.8 * len(y))
Xtr, ytr, Xva, yva = X[:n_fit], y[:n_fit], X[n_fit:], y[n_fit:]
print(f"loaded {X.shape} in {time.time()-t0:.0f}s; fit {Xtr.shape} val {Xva.shape}", flush=True)

params = dict(learning_rate=0.05, max_depth=6, subsample=0.8,
              colsample_bytree=0.8, reg_lambda=1.0, min_child_weight=10)
clf = xgb.XGBClassifier(**params, n_estimators=3000, tree_method="hist",
                        n_jobs=4, early_stopping_rounds=100,
                        eval_metric="auc", random_state=0)
clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=200)
p = clf.predict_proba(Xva)[:, 1]
auc = roc_auc_score(yva, p)
print(f"XGB150k AUC {auc:.4f} best_iter {clf.best_iteration} ({time.time()-t0:.0f}s)")
np.savez_compressed("preds/preds_xgb150k.npz", preds=p.astype(np.float32), y=yva.astype(np.float32))
with open("results_xgb.jsonl", "a") as f:
    f.write(json.dumps({"tag": "xgb150k", "params": params, "best_iter": int(clf.best_iteration),
                        "val_auc": round(float(auc), 4)}) + "\n")
