"""Free CPU probe (tabr theory pass, 25 Nov): what can entity-keyed retrieval add BEYOND the in-row history counters?

Theory: retrieval beats a parametric model through entity memory; here the row already carries precomputed item /
author aggregates, so plain entity TE should add ~0 (measured: video-kNN TE +0.00000; sid W1 ID TE <= +0.00014).
What in-row counters may NOT carry: (1) trend = recent vs long-run watch rate, (2) audience composition = who watched.
Bank = fit rows [0, 1.15M) (all strictly before every V2 query); queries = ALL V2 rows. Exact IDs: item feature18,
author feature23. Features per entity e:
  te_all, te_rec6 (fit rows of e in the last 6 h of the fit window), trend = logit(te_rec6) - logit(te_all),
  mom = log((n_rec6 + 1) / (n_all + 6)), gap_h = query time - e's last fit time,
  aff = cos(own user key, centroid of user keys of e's WATCHED fit rows) - cos(own, centroid of NOT-watched rows).
Test: logistic on [base logit, feature set], fit on V2 half 1, AUC on half 2, vs base alone (ctrl XGB, N1, pool).
"""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
F, CUT = 1_150_000, 1_343_819
y = np.load(ROOT / "out/sid/y.npy").astype(np.float64); N = len(y); p0 = y[:F].mean()
t = np.load(ROOT / "out/sid/tr_tms.npy").astype(np.float64) / 3.6e6
STR = json.load(open(ROOT / "out/sid/eda_artifacts.json"))["STR_COLS"]; C = np.load(ROOT / "out/sid/tr_codes.npy", mmap_mode="r")
E = np.load(ROOT / "out/sid/tr_emb.npy", mmap_mode="r")
A = np.nan_to_num(np.asarray(E[:, :224], np.float32)); smp = np.random.default_rng(0).choice(F, 200_000, replace=False)
mu = A[smp].mean(0); _, _, vt = np.linalg.svd(A[smp] - mu, full_matrices=False)
Zu = (A - mu) @ vt[:32].T; Zu /= np.linalg.norm(Zu, axis=1, keepdims=True) + 1e-8; del A
lgt = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
rec = t[:F] >= t[F - 1] - 6.0
feats = {}
for nm, col in (("item", "feature18"), ("author", "feature23")):
    c = np.asarray(C[:, STR.index(col)]).astype(np.int64); K = c.max() + 2; ci = np.where(c >= 0, c, K - 1)
    cf, yf = ci[:F], y[:F]
    n_all = np.bincount(cf, minlength=K); s_all = np.bincount(cf, weights=yf, minlength=K)
    n_rec = np.bincount(cf[rec], minlength=K); s_rec = np.bincount(cf[rec], weights=yf[rec], minlength=K)
    last = np.full(K, -np.inf); np.maximum.at(last, cf, t[:F])
    te_all = (s_all + 20 * p0) / (n_all + 20); te_rec = (s_rec + 20 * te_all) / (n_rec + 20)
    cp = np.zeros((K, 32)); cn = np.zeros((K, 32))
    np.add.at(cp, cf[yf > 0.5], Zu[:F][yf > 0.5]); np.add.at(cn, cf[yf < 0.5], Zu[:F][yf < 0.5])
    cp /= np.linalg.norm(cp, axis=1, keepdims=True) + 1e-8; cn /= np.linalg.norm(cn, axis=1, keepdims=True) + 1e-8
    v = ci[F:]; zq = Zu[F:]
    feats[f"{nm}_te_all"] = te_all[v]; feats[f"{nm}_te_rec6"] = te_rec[v]
    feats[f"{nm}_trend"] = lgt(te_rec[v]) - lgt(te_all[v]); feats[f"{nm}_mom"] = np.log((n_rec[v] + 1) / (n_all[v] + 6))
    feats[f"{nm}_gap_h"] = np.where(np.isfinite(last[v]), t[F:] - last[v], 200.0)
    aff = (zq * cp[v]).sum(1) - (zq * cn[v]).sum(1); aff[(s_all[v] == 0) | (n_all[v] - s_all[v] == 0)] = 0.0
    feats[f"{nm}_aff"] = aff
yv = y[F:]; h1 = np.arange(F, N) < CUT
res = {"univariate": {k: float(roc_auc_score(yv, v)) for k, v in feats.items()}}
print("univariate AUC:", {k: round(v, 4) for k, v in res["univariate"].items()})
bases = {"ctrl_xgb": lgt(np.load(ROOT / "out/tabr/n1/V2/ctrl_va.npy").astype(np.float64)),
         "n1_xgb": lgt(np.load(ROOT / "out/tabr/n1/V2/n1_va.npy").astype(np.float64)),
         "pool": np.load(ROOT / "out/tabr/blend_pool_v2_logit.npy")}
sets = {"te": ["item_te_all", "author_te_all"], "trend": ["item_trend", "item_mom", "item_gap_h", "author_trend", "author_mom"],
        "aff": ["item_aff", "author_aff"], "all": list(feats)}
for b, z in bases.items():
    a0 = roc_auc_score(yv[~h1], z[~h1]); res[b] = {"base_h2": float(a0)}
    for s, fs in sets.items():
        X = np.column_stack([z] + [feats[f] for f in fs]); X = (X - X[h1].mean(0)) / (X[h1].std(0) + 1e-9)
        m = LogisticRegression(max_iter=2000).fit(X[h1], yv[h1]); res[b][s] = float(roc_auc_score(yv[~h1], m.decision_function(X[~h1])) - a0)
    print(f"{b:9s} half2 {a0:.5f} " + " ".join(f"+{s} {res[b][s]:+.5f}" for s in sets))
(ROOT / "work/tabr/results/n3_probe.json").write_text(json.dumps(res, indent=1))
