"""Free local check for the LR-offset leg (Siddhant 25 Nov ~13:30).
1. Logistic regression on the 49 raw user x video embedding dots + 14 bias-like scalars (feature33-39, 47-53),
   fit on V2 fit rows [0, 1.15M), scored on V2 valid rows -> its solo AUC (LOG #105 had 0.811 on K3).
2. Mechanics smoke: small CPU XGB on a 200k fit sample / all valid rows, numeric cols only, with and without the LR
   logit as base_margin (checks QuantileDMatrix base_margin, ES and predict use the offset). Not a verdict.
Same standardisation as sid_xgb_modal._bil_inputs (fit-window stats, nan -> 0 after standardising).
Writes out/lr_offset/lr_logit_tr.npy (all train rows) + work/lr_offset/results/lr_local.json."""
import json, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "out/lr_offset"; OUT.mkdir(parents=True, exist_ok=True)
(ROOT / "work/lr_offset/results").mkdir(parents=True, exist_ok=True)
F = 1_150_000
A = json.load(open(ROOT / "out/sid/eda_artifacts.json")); NUM = A["NUM_COLS"]; L = A["LIST_COLS"]
y = np.load(ROOT / "out/sid/y.npy").astype(np.int8); N = len(y)
E = np.load(ROOT / "out/sid/tr_emb.npy", mmap_mode="r"); Xn = np.load(ROOT / "out/sid/tr_num.npy", mmap_mode="r")
ui = [L.index(f"feature{i}") for i in range(26, 33)]; vi = [L.index(f"feature{i}") for i in range(40, 47)]
bias_cols = [NUM.index(f"feature{i}") for i in list(range(33, 40)) + list(range(47, 54))]
t0 = time.time()
D = np.empty((N, 49), np.float32)
for lo in range(0, N, 200_000):
    e = np.nan_to_num(np.asarray(E[lo:lo + 200_000], dtype=np.float32))
    U = e.reshape(len(e), 14, 32)[:, ui]; Vv = e.reshape(len(e), 14, 32)[:, vi]
    D[lo:lo + 200_000] = np.einsum("npd,nqd->npq", U, Vv).reshape(-1, 49)
Bz = np.asarray(Xn[:, bias_cols], dtype=np.float32)
Z = np.hstack([D, Bz]); r = np.random.default_rng(0).choice(F, 200_000, replace=False)
mu, sd = np.nanmean(Z[r], 0), np.nanstd(Z[r], 0) + 1e-6
Z = np.nan_to_num((Z - mu) / sd).astype(np.float32)
print(f"features built {time.time() - t0:.0f}s, nan-share bias {np.isnan(Bz).mean():.3f}")
lrm = LogisticRegression(C=1.0, max_iter=500, tol=1e-6).fit(Z[:F], y[:F])
s = (Z @ lrm.coef_[0] + lrm.intercept_[0]).astype(np.float32)
res = dict(lr_fit_auc=float(roc_auc_score(y[:F], s[:F])), lr_v2_auc=float(roc_auc_score(y[F:], s[F:])),
           dots_only_v2=None, n_iter=int(lrm.n_iter_[0]), intercept=float(lrm.intercept_[0]))
d_only = LogisticRegression(C=1.0, max_iter=500).fit(Z[:F, :49], y[:F])
res["dots_only_v2"] = float(roc_auc_score(y[F:], Z[F:, :49] @ d_only.coef_[0]))
# calibration of the offset on V2 (mean predicted vs observed)
p = 1 / (1 + np.exp(-s)); res["v2_mean_pred"], res["v2_mean_y"] = float(p[F:].mean()), float(y[F:].mean())
res["fit_mean_pred"], res["fit_mean_y"] = float(p[:F].mean()), float(y[:F].mean())
np.save(OUT / "lr_logit_tr.npy", s)
print(json.dumps(res, indent=1))

# 2. mechanics smoke (CPU, small): numeric cols only
import xgboost as xgb
fs = np.sort(np.random.default_rng(1).choice(F, 200_000, replace=False)); va = np.arange(F, N)
Xs = np.asarray(Xn[fs], dtype=np.float32); Xv = np.asarray(Xn[F:], dtype=np.float32)
P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", eta=0.1, max_depth=6, subsample=0.8,
         colsample_bytree=0.5, reg_lambda=10, max_bin=128, nthread=8, seed=0)
for arm in ("ctrl", "offset"):
    bm_f = s[fs] if arm == "offset" else None; bm_v = s[F:] if arm == "offset" else None
    dtr = xgb.QuantileDMatrix(Xs, label=y[fs], base_margin=bm_f, max_bin=128)
    dva = xgb.QuantileDMatrix(Xv, label=y[F:], base_margin=bm_v, ref=dtr, max_bin=128)
    b = xgb.train(P, dtr, 2000, evals=[(dva, "va")], early_stopping_rounds=50, verbose_eval=False)
    pv = b.predict(dva, iteration_range=(0, b.best_iteration + 1))
    res[f"smoke_{arm}"] = dict(auc=float(roc_auc_score(y[F:], pv)), best_iter=int(b.best_iteration + 1))
    if arm == "offset":   # predict must include the offset: trees-only margin + s must equal the full margin
        m_tree = b.predict(xgb.DMatrix(Xv[:1000]), output_margin=True, iteration_range=(0, b.best_iteration + 1))
        m_full = b.predict(xgb.DMatrix(Xv[:1000], base_margin=s[F:F + 1000]), output_margin=True,
                           iteration_range=(0, b.best_iteration + 1))
        res["smoke_offset_check_maxdiff"] = float(np.abs(m_full - m_tree - s[F:F + 1000]).max())
        res["smoke_trees_only_auc"] = float(roc_auc_score(y[F:], b.predict(xgb.DMatrix(Xv), output_margin=True,
                                                                             iteration_range=(0, b.best_iteration + 1))))
    print(arm, res[f"smoke_{arm}"], flush=True)
json.dump(res, open(ROOT / "work/lr_offset/results/lr_local.json", "w"), indent=1)
print(json.dumps(res, indent=1))
