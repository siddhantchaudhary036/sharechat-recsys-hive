"""Step 1 (v2): train-vs-test adversarial validation at MATCHED clock hours (CPU, diagnostic only).
v1 (av.py) was confounded: feature3 is hour-of-day, so any two bands at different clock hours separate perfectly.
Here every compared pair of 6h bands sits at the same clock hours, 24/48/72h apart.
Excluded: feature3 (hour), feature57/58/59 (timestamps), and any column whose single-column AUC between train
[0,6h) and [24,30h) (same clock, one day apart) is > 0.9 (date-encoding columns).
Curves: train-vs-train pairs at gaps 24/48h vs train-vs-test pairs at gaps 24/48/72h. A test-specific shift shows as
train-vs-test AV AUC far above train-vs-train at the same gap. Plus a whole-day AV, train [48,72h) vs test [72,96h),
with gain importance.
Usage (repo root): python work/drift/av2.py -> work/drift/results/av2.json"""
import json, time, sys
import numpy as np, xgboost as xgb
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "work/drift"); from common import *

P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", max_depth=6, eta=0.1, subsample=0.8,
         colsample_bytree=0.5, min_child_weight=5, max_bin=128, nthread=4)
t0 = time.time(); res = {}


def band(part, lo, n=30_000):
    H = H_TR if part == "tr" else H_TE
    return feats(sample((H >= lo) & (H < lo + 6), n, int(lo * 7) + (0 if part == "tr" else 1)), part)


def auc1(a, b):
    x = np.r_[a, b]; t = np.r_[np.zeros(len(a)), np.ones(len(b))]; m = ~np.isnan(x)
    if m.sum() < 100 or np.nanstd(x) == 0: return 0.5
    u = roc_auc_score(t[m], x[m]); return max(u, 1 - u)


# date-encoding columns
A0, A1 = band("tr", 0), band("tr", 24)
s1 = np.array([auc1(A0[:, j], A1[:, j]) for j in range(len(NAMES))])
excl = sorted(set(["feature3", "feature57", "feature58", "feature59"]) | {NAMES[j] for j in np.flatnonzero(s1 > 0.9)})
keep = [j for j in range(len(NAMES)) if NAMES[j] not in excl]; COLS = [NAMES[j] for j in keep]
res["excluded"] = {c: float(s1[NAMES.index(c)]) for c in excl}
print("excluded (date/hour/timestamp):", {c: round(v, 3) for c, v in res["excluded"].items()}, f"[{time.time()-t0:.0f}s]", flush=True)
del A0, A1


def av(XA, XB, rounds=150, imp=False):
    X = np.vstack([XA, XB])[:, keep]; t = np.r_[np.zeros(len(XA)), np.ones(len(XB))]; oof = np.zeros(len(t))
    fid = np.random.default_rng(0).integers(0, 3, len(t)); gain = {}
    for k in range(3):
        b = xgb.train(P, xgb.DMatrix(X[fid != k], t[fid != k], feature_names=COLS), rounds)
        oof[fid == k] = b.predict(xgb.DMatrix(X[fid == k], feature_names=COLS))
        if imp:
            for f, g in b.get_score(importance_type="total_gain").items(): gain[f] = gain.get(f, 0) + g
    return roc_auc_score(t, oof), gain


res["pairs"] = []
PAIRS = [("tr", a, "tr", a + g) for a in (0, 6, 12, 18) for g in (24, 48) if a + g + 6 <= 72] + \
        [("tr", a, "te", a + g) for a in (48, 54, 60, 66) for g in (24, 48, 72) if a + g + 6 <= 150]
cache = {}
for pa, a, pb, b in PAIRS:
    XA = cache.setdefault((pa, a), band(pa, a)); XB = band(pb, b)
    u = av(XA, XB)[0]; r = dict(A=f"{pa}[{a},{a+6})", B=f"{pb}[{b},{b+6})", kind=f"{pa}-{pb}", gap_h=b - a, auc=u)
    res["pairs"].append(r); print(f"{r['kind']} gap {r['gap_h']:2d}h  {r['A']:12s} vs {r['B']:14s} AV AUC {u:.4f}  [{time.time()-t0:.0f}s]", flush=True)
print("== mean AV AUC by kind x gap")
for kind in ("tr-tr", "tr-te"):
    for g in (24, 48, 72):
        v = [r["auc"] for r in res["pairs"] if r["kind"] == kind and r["gap_h"] == g]
        if v: print(f"  {kind} gap {g}h: {np.mean(v):.4f} (n={len(v)})")
del cache

# whole-day AV with importance
XA = feats(sample(H_TR >= 48, 100_000, 11)); XB = feats(sample(H_TE < 96, 100_000, 12), "te")
u, gain = av(XA, XB, 300, imp=True); res["day_auc"] = u; tot = sum(gain.values()) or 1
res["day_top"] = [dict(f=f, gain_share=gain[f] / tot, single_auc=auc1(XA[:, NAMES.index(f)], XB[:, NAMES.index(f)]))
                  for f in sorted(gain, key=gain.get, reverse=True)[:20]]
print(f"== whole-day AV train[48,72h) vs test[72,96h): {u:.4f}")
for r in res["day_top"]: print(f"  {r['f']:16s} gain {r['gain_share']:.3f}  1-col AUC {r['single_auc']:.3f}")
json.dump(res, open("work/drift/results/av2.json", "w"), indent=1, default=float)
print(f"saved work/drift/results/av2.json [{(time.time()-t0)/60:.1f} min]")
