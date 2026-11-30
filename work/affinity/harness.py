"""CPU screen of the affinity features (fe_hunt contract = work/timescreen/ratio_harness.py): fixed 450k fit sample of
[0, 1.15M) (seed 0), all V2 rows, eta .1 depth 6, ES 60 on V2, 2 seeds. Base = stable-core 548 columns.
Arms: base548 | +aff17 (point-in-time, mode v2) | +aff17 drop16 (DropoutNet item mask on 16% of fit rows).
  python work/affinity/harness.py [arm ...]
"""
import json, sys, time
from pathlib import Path
import numpy as np, xgboost as xgb
from sklearn.metrics import roc_auc_score as A

ROOT = Path(__file__).resolve().parents[2]; S, N, MID = 1_150_000, 1_537_638, 1_343_819
keep = json.load(open(ROOT / "out/timescreen/upload/keep630_of767.json")); core = [j for j in keep if j < 685]; assert len(core) == 548
fit = np.sort(np.random.default_rng(0).choice(S, 450_000, replace=False)); val = np.arange(S, N)
X = np.load(ROOT / "out/fe_hunt/full/X_train.npy", mmap_mode="r"); y = np.load(ROOT / "out/sid/y.npy")
t0 = time.time()
Bf = np.concatenate([np.asarray(X[fit[i:i + 50_000]])[:, core] for i in range(0, len(fit), 50_000)])
Bv = np.concatenate([np.asarray(X[S + i:min(S + i + 50_000, N)])[:, core] for i in range(0, N - S, 50_000)])
print(f"loaded {Bf.shape} {Bv.shape} in {time.time() - t0:.0f}s", flush=True)
PARAMS = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", max_depth=6, eta=0.1, subsample=0.85,
              colsample_bytree=0.7, reg_lambda=10, min_child_weight=20, max_bin=128, nthread=8)
yf, yv = y[fit], y[val]; h = MID - S; blocks = np.array_split(np.arange(N - S), 8)
RES = ROOT / "work/affinity/results/harness.jsonl"; done = set()
if RES.exists(): done = {(r["arm"], r["seed"]) for r in map(json.loads, RES.read_text().splitlines())}
ARMS = {"base548": None, "aff17": "v2", "aff17_drop16": "v2drop"}
for arm in (sys.argv[1:] or list(ARMS)):
    src = ARMS[arm]
    if src:
        Fa = np.load(ROOT / f"out/affinity/aff_{src}_train.npy", mmap_mode="r"); F, V = np.hstack([Bf, Fa[fit]]), np.hstack([Bv, Fa[S:]])
    else: F, V = Bf, Bv
    df = xgb.QuantileDMatrix(F, label=yf, missing=np.nan, max_bin=128); dv = xgb.QuantileDMatrix(V, label=yv, missing=np.nan, max_bin=128, ref=df)
    for seed in [int(s) for s in __import__("os").environ.get("SEEDS", "0,1").split(",")]:
        if (arm, seed) in done: continue
        t0 = time.time(); b = xgb.train({**PARAMS, "seed": seed}, df, 3000, evals=[(dv, "v")], early_stopping_rounds=60, verbose_eval=False)
        p = b.predict(dv, iteration_range=(0, b.best_iteration + 1))
        np.save(ROOT / f"work/affinity/results/pred_{arm}_s{seed}.npy", p.astype(np.float32))
        r = dict(arm=arm, seed=seed, v2=A(yv, p), h1=A(yv[:h], p[:h]), h2=A(yv[h:], p[h:]), blocks=[A(yv[bk], p[bk]) for bk in blocks],
                 iters=b.best_iteration + 1, ncol=F.shape[1], min=round((time.time() - t0) / 60, 1), at=time.strftime("%H:%M"))
        if src:
            g = b.get_score(importance_type="total_gain"); tot = sum(g.values())
            r["aff_gain_share"] = sum(v for k, v in g.items() if int(k[1:]) >= len(core)) / tot
        with open(RES, "a") as f: f.write(json.dumps(r) + "\n")
        print({k: v for k, v in r.items() if k != "blocks"}, flush=True)
    del df, dv, F, V
