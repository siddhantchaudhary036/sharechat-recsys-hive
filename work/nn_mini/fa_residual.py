"""What does TabM-mini (k250 bag) MISS? Feature analysis for NN-side 'fw54'-style tricks (Siddhant 23:25). CPU.
1. Rebuild Arsen's row features (his transform(), read-only import) for the V2 rows from data/sharechat/train.parquet.
2. Residual XGB: base_margin = logit(NN 2-seed bag), fit on V2 first half (time), eval on second half; colsample 1.0.
   Gain of a feature here = signal the NN leaves on the table. h2 AUC lift says how much is left in total.
3. Tag each top feature: in the NN input set (k250) or excluded (not top-250 / high-card categorical / feature2,57-59),
   plus univariate AUC on V2. Also adds the raw high-card IDs as fit-window frequency counts (what the NN never sees).
  python work/nn_mini/fa_residual.py -> work/nn_mini/results/fa_residual.json
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, xgboost as xgb
from sklearn.metrics import roc_auc_score as A
ROOT = Path(__file__).resolve().parents[2]; t0 = time.time()
sys.path.insert(0, str(ROOT / "others/arsen123/modules-v2-20261124/extracted")); import row_features as rf
sch = json.load(open(ROOT / "out/arsen_v1/schema.json")); numeric = sch["numeric"]
z = np.load(ROOT / "out/blendlab/pool_v2.npz"); y = z["y"].astype(int); n = len(y)
pf = pq.ParquetFile(ROOT / "data/sharechat/train.parquet"); N = pf.metadata.num_rows; S = N - n
cats = [f"feature{i}" for i in rf.CAT]
cols = numeric + cats + [f"feature{i}" for i in rf.EMB] + ["feature1"]
xs, pos = [], 0
for rb in pf.iter_batches(batch_size=65536, columns=cols):
    lo, hi = pos, pos + rb.num_rows; pos = hi
    if hi <= S: continue
    t = pa.Table.from_batches([rb]).slice(max(0, S - lo))
    x, names, blocks = rf.transform(t, numeric, {})      # cats via empty maps -> NaN (cats handled below)
    xs.append(x)
X = np.vstack(xs); assert len(X) == n, (len(X), n); print(f"features {X.shape} t {time.time() - t0:.0f}s", flush=True)
rich = blocks["rich"]; X = X[:, [names.index(c) for c in rich]]; names = list(rich)
# high-card IDs the NN never sees -> fit-window frequency (log count) as analysis columns
idc = ["feature5", "feature18", "feature23"]
tr = pq.read_table(ROOT / "data/sharechat/train.parquet", columns=idc).to_pandas()
for c in idc:
    if c not in tr: continue
    vc = tr[c].iloc[:S].value_counts(); f = np.log1p(tr[c].iloc[S:].map(vc).fillna(0).to_numpy(np.float32))
    X = np.column_stack([X, f]); names.append(f"cnt_{c}")
cfg = json.load(open(ROOT / "out/nn_mini/k250/artifacts/mini_k250_s202_validation.json")); nn_in = set(cfg["names"])
p = np.mean([np.load(ROOT / f"out/nn_mini/k250/predictions/mini_k250_s{s}_valid.npy") for s in (202, 303)], 0).astype(np.float64)
m = np.log(p / (1 - p))
tms = np.load(ROOT / "out/sid/tr_tms.npy")[S:]; h1 = tms < np.median(tms); h2 = ~h1
print(f"NN bag V2 {A(y, p):.5f} h1 {A(y[h1], p[h1]):.5f} h2 {A(y[h2], p[h2]):.5f}", flush=True)
d1 = xgb.DMatrix(X[h1], y[h1], base_margin=m[h1], feature_names=names); d2 = xgb.DMatrix(X[h2], y[h2], base_margin=m[h2], feature_names=names)
prm = dict(objective="binary:logistic", eval_metric="auc", max_depth=3, eta=0.05, subsample=0.8, colsample_bytree=1.0,
           min_child_weight=50, reg_lambda=10, tree_method="hist", nthread=8, seed=0)
bst = xgb.train(prm, d1, 600, evals=[(d2, "h2")], early_stopping_rounds=60, verbose_eval=100)
r2 = bst.predict(d2, iteration_range=(0, bst.best_iteration + 1), output_margin=True)
lift = A(y[h2], r2) - A(y[h2], m[h2]); print(f"residual XGB h2 lift {lift:+.5f} at {bst.best_iteration + 1} rounds", flush=True)
g = bst.get_score(importance_type="total_gain"); tot = sum(g.values())
rows = []
for f, v in sorted(g.items(), key=lambda t: -t[1])[:40]:
    j = names.index(f); col = X[:, j]; ok = np.isfinite(col)
    u = A(y[ok], col[ok]) if ok.sum() > 1000 and np.nanstd(col) > 0 else np.nan
    tag = "IN" if f in nn_in else ("ID-cnt(never)" if f.startswith("cnt_") else ("dropped57-59" if f in ("feature2", "feature57", "feature58", "feature59") else "not-top250"))
    rows.append(dict(f=f, share=v / tot, uni=float(abs(u - .5) + .5) if u == u else None, nan=float(1 - ok.mean()), tag=tag))
    print(f"{f:22s} gain {v / tot:6.3f}  uniAUC {rows[-1]['uni'] or 0:.4f}  nan {rows[-1]['nan']:.3f}  {tag}")
json.dump(dict(lift=lift, iters=bst.best_iteration + 1, top=rows), open(ROOT / "work/nn_mini/results/fa_residual.json", "w"), indent=1)
print(f"t {time.time() - t0:.0f}s")
