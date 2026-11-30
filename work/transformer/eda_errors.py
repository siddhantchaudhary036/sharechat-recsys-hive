"""Error analysis of the transformer champion (tf_sup, 4-fold OOF) vs sid's XGB base and TabM-v0, on K3's validation
rows (CPU, local; train-window rows only, nothing from test).
  1. segments: top author vs rest, null user/video embeddings, hour bands, early vs late half of the window
  2. residual probe: XGB with base_margin = logit(transformer) on the first half of the window, scored on the
     second half -> AUC gain = signal in the raw columns the transformer does not capture; gain importance by
     token group tells which tokens lose information (grouping compression vs missing interactions)
  3. seed noise: tf_sup seed 0 vs seed 1 on K3, and their 2-seed average
Usage (from repo root):  python -u work/transformer/eda_errors.py
"""
import os, json, time
import numpy as np, pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score as auc

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
C = f"{ROOT}/out/sid"; T = f"{ROOT}/out/tf"; OUT = f"{ROOT}/work/transformer/results"
t0 = time.time()
y = np.load(f"{C}/y.npy").astype(np.float32); N = len(y); F = 1_000_000
va = np.arange(F, N); yv = y[va]
P = dict(tf=np.load(f"{T}/tf_sup__K3_va.npy"), tf_s1=np.load(f"{T}/tf_sup_s1__K3_va.npy"),
         tf_snap=np.load(f"{T}/tf_sup__K3_snap_va.npy"), xgb=np.load(f"{ROOT}/out/nn/xgb_ref/43ac4112__K3_va.npy"),
         tabm_v0=np.load(f"{ROOT}/out/nn/W1/v0__K3_va.npy"))
P["tf_2seed"] = (P["tf"] + P["tf_s1"]) / 2
res = {"auc": {k: auc(yv, v) for k, v in P.items()}}
print("K3 AUC:", {k: round(v, 5) for k, v in res["auc"].items()})
print("corr:", {f"{a}~{b}": round(float(np.corrcoef(P[a], P[b])[0, 1]), 4)
                for a, b in [("tf", "tf_s1"), ("tf", "xgb"), ("tf", "tabm_v0"), ("xgb", "tabm_v0")]})

types = {f.name: str(f.type) for f in pq.ParquetFile(f"{ROOT}/data/sharechat/train.parquet").schema_arrow}
LIST = [c for c, t in types.items() if t.startswith("list")]
STR = [c for c, t in types.items() if t == "string" and c != "request_id"]
NUM = [c for c in types if c not in LIST + STR + ["request_id", "watched", "feature1"]]
Xn = np.load(f"{C}/tr_num.npy", mmap_mode="r"); codes = np.load(f"{C}/tr_codes.npy", mmap_mode="r")
En = np.load(f"{C}/tr_embnull.npy", mmap_mode="r")
a23 = np.asarray(codes[:, STR.index("feature23")]); top = int(np.bincount(a23[:F][a23[:F] >= 0]).argmax())
seg = {"top_author": a23[va] == top, "rest": a23[va] != top,
       "user_emb_null": np.asarray(En[va, :7]).any(1), "early_half": np.arange(len(va)) < len(va) // 2}
seg["late_half"] = ~seg["early_half"]
hour = np.asarray(Xn[va, NUM.index("feature3")])
for lo, hi in [(0, 6), (6, 12), (12, 18), (18, 24)]:
    seg[f"hour_{lo}_{hi}"] = (hour >= lo) & (hour < hi)
res["segments"] = {}
for s, m in seg.items():
    if m.sum() < 1000 or len(np.unique(yv[m])) < 2:
        continue
    r = {k: auc(yv[m], P[k][m]) for k in ("tf", "tf_2seed", "xgb", "tabm_v0")}
    r["n"], r["pos_rate"] = int(m.sum()), float(yv[m].mean())
    res["segments"][s] = r
    print(f"{s:14s} n={r['n']:7d} pos={r['pos_rate']:.3f} | tf {r['tf']:.4f} 2seed {r['tf_2seed']:.4f} "
          f"xgb {r['xgb']:.4f} tabm {r['tabm_v0']:.4f} | tf-tabm {r['tf']-r['tabm_v0']:+.4f}")

# --- residual probe (time-ordered halves of the K3 window)
import xgboost as xgb
X = np.asarray(Xn[va], np.float32)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
h = len(va) // 2; a, b = np.arange(h), np.arange(h, len(va))
prm = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", eta=0.05, max_depth=5,
           min_child_weight=50, subsample=0.8, colsample_bytree=0.5, reg_lambda=10, nthread=4, seed=0)
res["probe"] = {}
for base in ("tf", "tf_2seed"):
    da = xgb.DMatrix(X[a], yv[a], base_margin=lg(P[base][a]), feature_names=NUM)
    db = xgb.DMatrix(X[b], yv[b], base_margin=lg(P[base][b]), feature_names=NUM)
    bst = xgb.train(prm, da, 400, evals=[(db, "b")], early_stopping_rounds=50, verbose_eval=False)
    pb = bst.predict(db, iteration_range=(0, bst.best_iteration + 1))
    g = bst.get_score(importance_type="total_gain"); tot = sum(g.values()) or 1
    top_g = sorted(g.items(), key=lambda kv: -kv[1])[:15]
    res["probe"][base] = dict(auc_base_b=auc(yv[b], P[base][b]), auc_probe_b=auc(yv[b], pb), best_iter=bst.best_iteration,
                              top_gain={k: v / tot for k, v in top_g})
    print(f"probe on {base}: second-half AUC {res['probe'][base]['auc_base_b']:.5f} -> {res['probe'][base]['auc_probe_b']:.5f} "
          f"(+{res['probe'][base]['auc_probe_b']-res['probe'][base]['auc_base_b']:.5f}, {bst.best_iteration} trees) | "
          f"top residual columns {[(k, round(v, 3)) for k, v in top_g[:8]]}")
# positive control: the same probe on XGB's own OOF and on TabM-v0
for base in ("xgb", "tabm_v0"):
    da = xgb.DMatrix(X[a], yv[a], base_margin=lg(P[base][a])); db = xgb.DMatrix(X[b], yv[b], base_margin=lg(P[base][b]))
    bst = xgb.train(prm, da, 400, evals=[(db, "b")], early_stopping_rounds=50, verbose_eval=False)
    pb = bst.predict(db, iteration_range=(0, bst.best_iteration + 1))
    res["probe"][base] = dict(auc_base_b=auc(yv[b], P[base][b]), auc_probe_b=auc(yv[b], pb), best_iter=bst.best_iteration)
    print(f"probe on {base}: {res['probe'][base]['auc_base_b']:.5f} -> {res['probe'][base]['auc_probe_b']:.5f} "
          f"(+{res['probe'][base]['auc_probe_b']-res['probe'][base]['auc_base_b']:.5f})")
json.dump(res, open(f"{OUT}/eda_errors.json", "w"), indent=1, default=float)
print(f"done {time.time()-t0:.0f}s -> results/eda_errors.json")
