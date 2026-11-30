"""Step 3b: recency sample weights, paired proxy XGB arms on the 4 merge folds + a FAR fold (CPU).
Folds: K1/V1/K3/V2 (fit = 200k rows sampled from [0,F), valid = all of [F,N)); FAR = fit 200k from hours [0,30),
valid hours [54,72) (horizon 24-42h, near the test median of 40h). Arms: half-life none / 24h / 12h, weight
0.5 ** ((t_fitend - t) / half_life). Same sampled rows and seed per fold for every arm. eta 0.15, <=800 rounds, early stopping (50) on a fixed
100k sample of the valid rows, then AUC on all valid rows (the hive's usual oracle-ES convention, same for all arms).
Usage (repo root): python work/drift/rec.py [arms...] -> work/drift/results/rec.json (resumable per fold x arm)"""
import json, time, sys, os
import numpy as np, xgboost as xgb
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "work/drift"); from common import *

P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", max_depth=8, eta=0.15, subsample=0.8,
         colsample_bytree=0.5, min_child_weight=5, reg_lambda=10.0, max_bin=128, nthread=4, seed=0)
ARMS = {"none": None, "hl24": 24.0, "hl12": 12.0}
arms = sys.argv[1:] or list(ARMS)
OUT = "work/drift/results/rec.json"; res = json.load(open(OUT)) if os.path.exists(OUT) else {}
FOLDS = {"FAR": (H_TR < 30, H_TR >= 54)}                     # FAR first: the fold that mimics the test horizon
FOLDS.update({f: (np.arange(N) < s, np.arange(N) >= s) for f, s in START.items()})
t0 = time.time()
for f, (fm, vm) in FOLDS.items():
    if all(f"{f}|{a}" in res for a in arms): continue
    fit = sample(fm, 200_000, 7); va = np.flatnonzero(vm); es = sample(vm, 100_000, 8)
    dtr = xgb.DMatrix(feats(fit), y[fit], feature_names=NAMES); des = xgb.DMatrix(feats(es), y[es], feature_names=NAMES)
    boosters = {}
    for a in arms:
        if f"{f}|{a}" in res: continue
        hl = ARMS[a]; dtr.set_weight((0.5 ** ((H_TR[fit].max() - H_TR[fit]) / hl)).astype(np.float32) if hl else np.ones(len(fit), np.float32))
        boosters[a] = xgb.train(P, dtr, 800, evals=[(des, "es")], early_stopping_rounds=50, verbose_eval=False)
    del dtr, des
    preds = {a: np.empty(len(va), np.float32) for a in boosters}
    for i in range(0, len(va), 150_000):                   # chunked scoring: never hold the full valid matrix
        Xc = feats(va[i:i + 150_000])
        for a, b in boosters.items(): preds[a][i:i + len(Xc)] = b.inplace_predict(Xc, iteration_range=(0, b.best_iteration + 1))
        del Xc
    for a, b in boosters.items():
        k = f"{f}|{a}"; res[k] = dict(auc=roc_auc_score(y[va], preds[a]), best_iter=b.best_iteration + 1)
        json.dump(res, open(OUT, "w"), indent=1, default=float)
        print(f"{f:3s} {a:5s} AUC {res[k]['auc']:.5f}  iters {res[k]['best_iter']}  [{(time.time()-t0)/60:.1f} min]", flush=True)
    del boosters, preds
print("\n== paired deltas vs none")
for a in arms:
    if a == "none": continue
    d = {f: res[f"{f}|{a}"]["auc"] - res[f"{f}|none"]["auc"] for f in FOLDS if f"{f}|{a}" in res and f"{f}|none" in res}
    m4 = np.mean([d[f] for f in START if f in d])
    print(f"{a}: " + " ".join(f"{f} {v:+.5f}" for f, v in d.items()) + f" | 4-fold mean {m4:+.5f}, up {sum(d[f] > 0 for f in START if f in d)}/4")
