"""EDA round 3: multivariate time fingerprints (train-only, CPU).
a) Adversarial XGB (fit sample vs V2) on: full base 685, stable core 548, each dropped block, and per dropped block
   its train-fitted PCA-1/2 + row mean (low-dim summaries). Label-signal of each summary = |AUC-.5| on V2 of a tiny XGB
   fit on the fit sample.
b) Top adversarial-importance columns inside the stable core (candidates for the next pruning step).
   python work/timescreen/eda3.py
"""
import json, sys
from pathlib import Path
import numpy as np, xgboost as xgb
from sklearn.metrics import roc_auc_score as A
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]; C = ROOT / "out/fe_hunt"; R = ROOT / "work/timescreen/results"
sys.path.insert(0, str(ROOT / "work/timescreen")); sys.argv = ["x"]; import screen
NAMES = json.loads((C / "base_names.json").read_text()); B = screen.blocks()
drop = set(json.load(open(R / "drop_driftall.json"))); core = [j for j in range(685) if j not in drop]
FL = ["cyc_255_270", "cyc_271_286", "deep_434_447", "deep_448_461", "deep_462_475", "deep_504_517", "deep_518_531", "deep_588_622"]
Xf, Xv = np.load(C / "base_fit.npy", mmap_mode="r"), np.load(C / "base_val.npy", mmap_mode="r")
yf, yv = np.load(C / "y_fit.npy"), np.load(C / "y_val.npy")
rg = np.random.default_rng(5); a = np.sort(rg.choice(len(yf), 120_000, replace=False)); b = np.sort(rg.choice(len(yv), 120_000, replace=False))
ya = np.r_[np.zeros(len(a)), np.ones(len(b))]; sp = rg.random(len(ya)) < .5
P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", max_depth=5, eta=.2, subsample=.8, max_bin=64, nthread=8, seed=0)


def adv(F, V, rounds=80, imp=False):
    M = np.vstack([F[a], V[b]]); bst = xgb.train(P, xgb.DMatrix(M[sp], label=ya[sp], missing=np.nan), rounds)
    s = A(ya[~sp], bst.predict(xgb.DMatrix(M[~sp], missing=np.nan)))
    return (s, bst) if imp else s


def sig(F, V):
    bst = xgb.train(P, xgb.DMatrix(F, label=yf, missing=np.nan), 80)
    return A(yv, bst.predict(xgb.DMatrix(V, missing=np.nan)))


Fc, Vc = np.asarray(Xf[:, core]), np.asarray(Xv[:, core])
s, bst = adv(Fc, Vc, imp=True)
print(f"adversarial AUC: stable core (548) {s:.4f}", flush=True)
print(f"adversarial AUC: full base (685) {adv(np.asarray(Xf), np.asarray(Xv)):.4f}", flush=True)
g = bst.get_score(importance_type="total_gain"); tot = sum(g.values())
top = sorted(((NAMES[core[int(k[1:])]], v / tot) for k, v in g.items()), key=lambda t: -t[1])[:20]
print("top adversarial-gain cols inside the core:", [(n, round(x, 3)) for n, x in top], flush=True)
print(f"\n{'block':14s} {'advRaw':>7s} {'advPC1':>7s} {'advPC2':>7s} {'advMean':>7s} | {'sigRaw':>7s} {'sigPC2':>7s} {'sigMean':>7s}")
for bname in FL:
    cols = B[bname]; F, V = np.asarray(Xf[:, cols], np.float64), np.asarray(Xv[:, cols], np.float64)
    med = np.nanmedian(F, 0); Fi, Vi = np.where(np.isnan(F), med, F), np.where(np.isnan(V), med, V)
    lf, lv = np.log1p(np.abs(Fi)) * np.sign(Fi), np.log1p(np.abs(Vi)) * np.sign(Vi)
    mu, sd = lf.mean(0), lf.std(0) + 1e-9; zf, zv = (lf - mu) / sd, (lv - mu) / sd
    pca = PCA(2, random_state=0).fit(zf); pf, pv = pca.transform(zf), pca.transform(zv)
    mf, mv = zf.mean(1, keepdims=True), zv.mean(1, keepdims=True)
    print(f"{bname:14s} {adv(F, V):7.4f} {adv(pf[:, :1], pv[:, :1]):7.4f} {adv(pf, pv):7.4f} {adv(mf, mv):7.4f} | "
          f"{sig(F, V):7.4f} {sig(pf, pv):7.4f} {sig(mf, mv):7.4f}", flush=True)
