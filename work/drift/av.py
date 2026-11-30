"""Step 1: train-vs-test adversarial validation (CPU). Diagnostic only: no AV score is used as a weight or a feature.
A. Clock columns: |Spearman(col, time)| > 0.9 inside train -> excluded from the AV (they separate any two periods).
B. Main AV: last 12h of train vs the 250k test sample (3-fold OOF AUC) + gain importance + per-feature single-col AUC.
C. Drift-vs-gap curves at the same AV recipe: train [0,12h) vs train 6h bands (gap 0..54h)  vs
   train [60,72h) vs test 6h bands (gap 0..72h). Test-specific shift = the test curve sitting above the train curve.
Usage (repo root): python work/drift/av.py   -> work/drift/results/av.json"""
import json, time, sys
import numpy as np, xgboost as xgb
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "work/drift"); from common import *

TH = 4; t0 = time.time(); res = {}
P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", max_depth=6, eta=0.1, subsample=0.8,
         colsample_bytree=0.5, min_child_weight=5, max_bin=128, nthread=TH)


def av_auc(XA, XB, rounds, folds=3, imp=False):
    X = np.vstack([XA, XB]); t = np.r_[np.zeros(len(XA)), np.ones(len(XB))]; oof = np.zeros(len(t))
    rng = np.random.default_rng(0); fid = rng.integers(0, folds, len(t)); gain = {}
    for k in range(folds):
        tr, va = fid != k, fid == k
        b = xgb.train(P, xgb.DMatrix(X[tr], t[tr], feature_names=COLS), rounds)
        oof[va] = b.predict(xgb.DMatrix(X[va], feature_names=COLS))
        if imp:
            for f, g in b.get_score(importance_type="total_gain").items(): gain[f] = gain.get(f, 0) + g
    return roc_auc_score(t, oof), gain


# A. clock columns
s = sample(np.ones(N, bool), 200_000, 1); Xs = feats(s)
Xs = np.where(np.isnan(Xs), np.nanmedian(Xs, 0), Xs)                     # NaN -> column median, then rank corr
from scipy.stats import rankdata                                            # average ranks: ties must not inherit row (=time) order
R = rankdata(Xs, axis=0).astype(np.float32); R -= R.mean(0); ht = H_TR[s] - H_TR[s].mean()
rho = np.abs(R.T @ ht) / (np.sqrt((R ** 2).sum(0)) * np.sqrt((ht ** 2).sum()) + 1e-9); del R
clock = [NAMES[j] for j in np.flatnonzero(np.nan_to_num(rho) > 0.9)]
keep = [j for j in range(len(NAMES)) if NAMES[j] not in clock]; COLS = [NAMES[j] for j in keep]
res["clock_cols"] = {c: float(rho[NAMES.index(c)]) for c in clock}
print(f"A. clock columns (|rho with time|>0.9, excluded): {res['clock_cols']}  [{time.time()-t0:.0f}s]", flush=True)
del Xs

# B. main AV: train tail [60,72h) vs test sample
a = sample(H_TR >= 60, 120_000, 2); b = sample(np.ones(len(H_TE), bool), 120_000, 3)
XA, XB = feats(a)[:, keep], feats(b, "te")[:, keep]
auc, gain = av_auc(XA, XB, 300, imp=True); res["main_auc"] = auc
top = sorted(gain, key=gain.get, reverse=True)[:25]; tot = sum(gain.values()); res["top"] = []
print(f"B. AV train[60,72h) vs test: OOF AUC {auc:.4f}  [{time.time()-t0:.0f}s]\n   top features by gain:")
for f in top:
    j = COLS.index(f); xa, xb = XA[:, j], XB[:, j]; m = ~np.isnan(np.r_[xa, xb])
    sa = roc_auc_score(np.r_[np.zeros(len(xa)), np.ones(len(xb))][m], np.r_[xa, xb][m]) if m.sum() else .5
    row = dict(f=f, gain_share=gain[f] / tot, single_auc=sa, med_tr=float(np.nanmedian(xa)), med_te=float(np.nanmedian(xb)),
               rho_time=float(rho[NAMES.index(f)])); res["top"].append(row)
    print(f"   {f:16s} gain {row['gain_share']:.3f}  1-col AUC {sa:.3f}  median tr {row['med_tr']:.4g} -> te {row['med_te']:.4g}"
          f"  |rho time| {row['rho_time']:.2f}")
del XA, XB

# C. drift vs gap curves (same recipe, 40k vs 40k, 150 rounds)
def curve(A, part, bands, href):
    XA = feats(A)[:, keep]; out = []
    for lo in bands:
        hb = H_TR if part == "tr" else H_TE
        B = sample((hb >= lo) & (hb < lo + 6), 40_000, int(lo)); XB = feats(B, part)[:, keep]
        out.append(dict(gap_h=lo - href, auc=av_auc(XA, XB, 150)[0])); print(f"   {part} band [{lo},{lo+6})h gap {lo-href:3.0f}h: AV AUC {out[-1]['auc']:.4f}", flush=True)
    return out
print("C. drift vs gap")
res["curve_train"] = curve(sample(H_TR < 12, 40_000, 4), "tr", range(12, 72, 6), 12)
res["curve_test"] = curve(sample(H_TR >= 60, 40_000, 5), "te", range(72, 150, 6), 72)
json.dump(res, open("work/drift/results/av.json", "w"), indent=1, default=float)
print(f"saved work/drift/results/av.json  [{(time.time()-t0)/60:.1f} min]")
