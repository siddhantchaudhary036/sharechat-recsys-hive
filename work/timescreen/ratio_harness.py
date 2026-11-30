"""Sam's idea A, step 2 (CPU). The declared step-1 gate passed 0 of 2528 ratios (the 0.58 floor sat above every parent).
POST-HOC check, flagged as such: does the relaxed set (adv < 0.60, same direction, beats its better parent by > 0.005 on
V2 univariate AUC; 509 ratios) carry anything a tree can use? Top 40 by t_v2 after |spearman| <= 0.95 de-dup.
Harness = fe_hunt contract: fixed 450k fit sample of [0, 1.15M), all V2 rows, PARAMS of work/fe_hunt/harness.py
(eta .1, depth 6, ES 60 on V2), 2 seeds. Base = stable-core columns (548 = champion 685 minus the 137 drift cols).
  python work/timescreen/ratio_harness.py
"""
import json, time
from pathlib import Path
import numpy as np, xgboost as xgb
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A

ROOT = Path(__file__).resolve().parents[2]; S, N, MID = 1_150_000, 1_537_638, 1_343_819
names = json.load(open(ROOT / "out/fe_hunt/full/names.json"))
keep = json.load(open(ROOT / "out/timescreen/upload/keep630_of767.json")); core = [j for j in keep if j < 685]
scr = json.load(open(ROOT / "work/timescreen/results/ratio_screen.json"))
fit = np.sort(np.random.default_rng(0).choice(S, 450_000, replace=False)); val = np.arange(S, N)
X = np.load(ROOT / "out/fe_hunt/full/X_train.npy", mmap_mode="r"); y = np.load(ROOT / "out/sid/y.npy")
t0 = time.time(); Xf = np.asarray(X[fit]); Xv = np.asarray(X[val]); print(f"loaded in {time.time() - t0:.0f}s", flush=True)
ix = {n: i for i, n in enumerate(names)}

def ratio(M, a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(M[:, ix[b]] != 0, M[:, ix[a]] / M[:, ix[b]], np.nan).astype(np.float32)

relax = sorted(scr["relaxed"], key=lambda r: -r["t_v2"]); sel, R = [], []
for r in relax:
    x = rankdata(np.nan_to_num(ratio(Xf[:150_000], r["a"], r["b"]), nan=-1e30))
    if all(abs(np.corrcoef(x, k)[0, 1]) <= 0.95 for k in R): sel.append(r); R.append(x)
    if len(sel) == 40: break
print("selected", len(sel), [f"{r['a'][7:]}/{r['b'][7:]}" for r in sel][:12], "...", flush=True)

PARAMS = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", max_depth=6, eta=0.1, subsample=0.85,
              colsample_bytree=0.7, reg_lambda=10, min_child_weight=20, max_bin=128, nthread=8)
yf, yv = y[fit], y[val]; h = MID - S; out = {"selected": [(r["a"], r["b"]) for r in sel], "runs": []}
Bf, Bv = Xf[:, core], Xv[:, core]
Rf = np.column_stack([ratio(Xf, r["a"], r["b"]) for r in sel]); Rv = np.column_stack([ratio(Xv, r["a"], r["b"]) for r in sel])
import sys
ONLY = sys.argv[1:]   # optional "arm:seed" filters, e.g. base548+ratios40:1
for arm, (F, V) in (("base548", (Bf, Bv)), ("base548+ratios40", (np.hstack([Bf, Rf]), np.hstack([Bv, Rv])))):
    if ONLY and not any(o.split(":")[0] == arm for o in ONLY): continue
    df = xgb.QuantileDMatrix(F, label=yf, missing=np.nan, max_bin=128); dv = xgb.QuantileDMatrix(V, label=yv, missing=np.nan, max_bin=128, ref=df)
    for seed in (0, 1):
        if ONLY and f"{arm}:{seed}" not in ONLY: continue
        t0 = time.time(); b = xgb.train({**PARAMS, "seed": seed}, df, 3000, evals=[(dv, "v")], early_stopping_rounds=60, verbose_eval=False)
        p = b.predict(dv, iteration_range=(0, b.best_iteration + 1))
        r = dict(arm=arm, seed=seed, v2=A(yv, p), h1=A(yv[:h], p[:h]), h2=A(yv[h:], p[h:]), iters=b.best_iteration + 1, min=round((time.time() - t0) / 60, 1))
        if arm != "base548":
            g = b.get_score(importance_type="total_gain"); tot = sum(g.values())
            r["ratio_gain_share"] = sum(v for k, v in g.items() if int(k[1:]) >= len(core)) / tot
        out["runs"].append(r); print(r, flush=True)
with open(ROOT / "work/timescreen/results/ratio_harness_runs.jsonl", "a") as fh:
    for r in out["runs"]: fh.write(json.dumps(r) + "\n")
