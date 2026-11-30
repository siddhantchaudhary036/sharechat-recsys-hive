"""Monotone-XGB leg, step 2 (CPU, free): does the monotone constraint help more at a far horizon?
Same paired design as work/drift/decay.py (LOG 2026-11-24 23:30): target = train hours [60,72) (all 359k rows, all in
V2 valid), proxies fit on a 12h window: [48,60) = horizon 0-12h, [0,12) = horizon 48-60h (both night windows, same phase).
150k rows sampled per window, fixed 400 rounds, decay.py params. Features = drift proxy (584 numeric + 49 dots) + the 49
latent sums. Arms per window x seed: none vs mono, where mono directions are re-derived from THAT fit window only
(same rule as directions.py: |bin Spearman| >= 0.9 on the window and both halves, same sign) - no future knowledge.
Usage (repo root): python work/monotone/horizon.py -> work/monotone/results/horizon.json"""
import json, sys, time
import numpy as np, xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "work/drift"); from common import NUM, UI, VI, NAMES, y, _tr, H_TR, feats, sample

P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", max_depth=8, eta=0.1, subsample=0.8,
         colsample_bytree=0.5, min_child_weight=5, reg_lambda=10.0, max_bin=128, nthread=8)
col = {n: i for i, n in enumerate(NUM)}
LAT = [f"latent_u{p}_v{q}" for p in range(7) for q in range(7)]; ALL = NAMES + LAT
CAND = LAT + [f"feature{i}" for i in range(189, 253) if f"feature{i}" in col]
THR, NB = 0.9, 20


def X_of(rows):
    A = feats(rows); X = np.asarray(_tr["num"][rows])
    L = np.stack([A[:, len(NUM) + p * 7 + q] + X[:, col[f"feature{33 + p}"]] + X[:, col[f"feature{47 + q}"]]
                  for p in range(7) for q in range(7)], 1)
    return np.hstack([A, L]).astype(np.float32)


def rho(x, t):
    ok = ~np.isnan(x); x, t = x[ok], t[ok]; q = np.unique(np.quantile(x, np.linspace(0, 1, NB + 1)))
    if len(q) < 4: return np.nan
    b = np.clip(np.searchsorted(q, x, side="right") - 1, 0, len(q) - 2)
    n = np.bincount(b, minlength=len(q) - 1); r = np.bincount(b, weights=t, minlength=len(q) - 1) / np.maximum(n, 1)
    k = n >= 300
    return float(spearmanr(np.arange(len(r))[k], r[k])[0]) if k.sum() >= 4 else np.nan


def directions(X, t):
    idx = {n: i for i, n in enumerate(ALL)}; cons = [0] * len(ALL); H = len(t) // 2; picked = {}
    for n in CAND:
        x = X[:, idx[n]]; rr = np.array([rho(x, t), rho(x[:H], t[:H]), rho(x[H:], t[H:])])
        if np.all(np.isfinite(rr)) and np.all(np.abs(rr) >= THR) and len(set(np.sign(rr))) == 1:
            cons[idx[n]] = int(np.sign(rr[0])); picked[n] = cons[idx[n]]
    return "(" + ",".join(map(str, cons)) + ")", picked


t0 = time.time()
tgt = np.flatnonzero(H_TR >= 60); Xt = X_of(tgt); yt = y[tgt]
res = {"target_h": [60, 72], "n_target": len(tgt), "runs": []}
for s, hz in ((48, "0-12h"), (0, "48-60h")):
    rows = sample((H_TR >= s) & (H_TR < s + 12), 150_000, s); Xf = X_of(rows); yf = y[rows].astype(np.float32)
    mono, picked = directions(Xf, yf)
    print(f"fit [{s},{s+12})h horizon {hz}: {len(picked)} constrained ({sum(v > 0 for v in picked.values())}+ / "
          f"{sum(v < 0 for v in picked.values())}-)", flush=True)
    d = xgb.DMatrix(Xf, yf, feature_names=ALL)
    for seed in (0, 1):
        r = dict(fit_h=[s, s + 12], horizon=hz, seed=seed, n_cons=len(picked))
        for arm in ("none", "mono"):
            p = {**P, "seed": seed, **({"monotone_constraints": mono} if arm == "mono" else {})}
            b = xgb.train(p, d, 400); r[arm] = float(roc_auc_score(yt, b.inplace_predict(Xt)))
        r["delta"] = r["mono"] - r["none"]; res["runs"].append(r)
        print(f"  seed {seed}: none {r['none']:.5f}  mono {r['mono']:.5f}  delta {r['delta']:+.5f}  [{time.time()-t0:.0f}s]", flush=True)
    res.setdefault("picked", {})[hz] = picked
for hz in ("0-12h", "48-60h"):
    ds = [r["delta"] for r in res["runs"] if r["horizon"] == hz]; res[f"mean_delta_{hz}"] = float(np.mean(ds))
    print(f"mean delta {hz}: {np.mean(ds):+.5f}")
json.dump(res, open("work/monotone/results/horizon.json", "w"), indent=1, default=float)
print("saved work/monotone/results/horizon.json")
