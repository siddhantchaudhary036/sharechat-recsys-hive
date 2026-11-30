"""CPU checks for the pasted review (Siddhant 2026-11-24), NN view, fold V2 (fit rows [0,F), valid [F,N)).
Read-only on the local sid cache (out/sid) and nn-pipeline preds (out/nn). No GPU.

  python probe_userdata.py

1. validation like test: c5 on unseen-user rows only        2. noise floor: c5 seed spread (4 seeds, V2)
3. AUC by hours after the fit window                         5/6. plain logistic regression on 49 dots + 14 biases (+ cos, norms)
7-9, 11. residual probe: does c5 miss watcher-prototype (item/author x user-vector geometry, smoothed, LDA-whitened, cosine)
         or watch-rate signal? LR stack on logit(c5 x4) + block, fit on the first half of V2 valid rows (time), scored on the 2nd.
         Valid rows only see fit-window statistics, so every feature here is past-only by construction.
"""
import os, json, time, numpy as np
from sklearn.metrics import roc_auc_score as A
from sklearn.linear_model import LogisticRegression

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")) + "/"
F = 1_150_000; t0 = time.time()
STR = ['feature2', 'feature4', 'feature5', 'feature6', 'feature7', 'feature8', 'feature9', 'feature10', 'feature11', 'feature12',
       'feature13', 'feature14', 'feature15', 'feature16', 'feature17', 'feature18', 'feature19', 'feature20', 'feature21',
       'feature22', 'feature23', 'feature24', 'feature25']                     # cache meta STR order (build_cache)
NUM = json.load(open(os.environ["NN_META"]))["NUM"] if os.environ.get("NN_META") else None
y = np.load(R + "out/nn/y.npy").astype(np.int8); N = len(y); yv = y[F:]
C = np.load(R + "out/sid/tr_codes.npy", mmap_mode="r")
usr, item, auth = (np.asarray(C[:, STR.index(c)]).astype(np.int64) for c in ("feature5", "feature18", "feature23"))
Xn = np.load(R + "out/sid/tr_num.npy", mmap_mode="r"); E = np.load(R + "out/sid/tr_emb.npy", mmap_mode="r")
tms = np.load(R + "out/sid/tr_tms.npy")
L = lambda d, s: np.load(f"{R}out/nn/epochs/{d}/s{s}_ep4.npy").astype(np.float64)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
c5s = [L("c4_adinit", 0), L("c4_adinit", 1), L("W10_c5_s23_V2", 2), L("W10_c5_s23_V2", 3)]
c5 = np.mean(c5s, 0); out = {}

# 1. unseen users
seen_u = np.zeros(usr.max() + 1, bool); seen_u[usr[:F][usr[:F] >= 0]] = True
unseen = ~seen_u[usr[F:]]
out["unseen_user_share"] = round(float(unseen.mean()), 4)
out["c5x4: all / unseen users / returning"] = [round(A(yv, c5), 5), round(A(yv[unseen], c5[unseen]), 5), round(A(yv[~unseen], c5[~unseen]), 5)]
seen_i = np.zeros(item.max() + 1, bool); seen_i[item[:F][item[:F] >= 0]] = True
out["unseen_item_share"] = round(float((~seen_i[item[F:]]).mean()), 4)

# 2. noise floor
single = [A(yv, p) for p in c5s]; pairs = [A(yv, (c5s[i] + c5s[j]) / 2) for i in range(4) for j in range(i + 1, 4)]
out["seed single AUCs"] = [round(a, 5) for a in single]; out["seed single sd"] = round(float(np.std(single, ddof=1)), 6)
out["2-seed AUCs (6 pairs)"] = [round(a, 5) for a in pairs]; out["2-seed sd"] = round(float(np.std(pairs, ddof=1)), 6)

# 3. decay with hours after the fit window
h = (tms[F:] - tms[F - 1]) / 3.6e6
qs = np.quantile(h, np.linspace(0, 1, 7))
out["auc by hours after fit window (lo, hi, c5x4)"] = [
    (round(float(qs[i]), 1), round(float(qs[i + 1]), 1), round(A(yv[(h >= qs[i]) & (h <= qs[i + 1])], c5[(h >= qs[i]) & (h <= qs[i + 1])]), 5))
    for i in range(6)]
print(json.dumps(out, indent=1), flush=True); t1 = time.time()

# 5/6. LR on 49 dots + 14 biases (+ 49 cos + 14 norms)
bias_cols = None
if NUM:
    col = {c: j for j, c in enumerate(NUM)}; bias_cols = [col[f"feature{k}"] for k in list(range(33, 40)) + list(range(47, 54))]


def dots(rows):
    e = np.asarray(E[rows], np.float32); U, W = e[:, :224].reshape(-1, 7, 32), e[:, 224:].reshape(-1, 7, 32)
    d = np.einsum("bik,bjk->bij", U, W).reshape(len(rows), 49)
    nu, nw = np.linalg.norm(U, axis=2), np.linalg.norm(W, axis=2)
    cs = d / (np.repeat(nu, 7, 1) * np.tile(nw, 7) + 1e-6)
    b = np.nan_to_num(np.asarray(Xn[rows][:, bias_cols], np.float32))
    return d, b, cs, np.concatenate([nu, nw], 1)


rng = np.random.default_rng(0); fs = np.sort(rng.choice(F, 300_000, replace=False)); va = np.arange(F, N)
Df, Bf, Cf, Nf = dots(fs); Dv, Bv, Cv, Nv = dots(va)


def lr(Xf, Xv):
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
    m = LogisticRegression(C=1.0, max_iter=3000).fit((Xf - mu) / sd, y[fs]); return round(A(yv, m.decision_function((Xv - mu) / sd)), 5)


r5 = {"LR 49 dots + 14 biases": lr(np.hstack([Df, Bf]), np.hstack([Dv, Bv])),
      "LR + 49 cos + 14 norms": lr(np.hstack([Df, Bf, Cf, Nf]), np.hstack([Dv, Bv, Cv, Nv]))}
print(json.dumps(r5, indent=1), f"{time.time() - t1:.0f}s", flush=True); t1 = time.time()
del Df, Cf, Nf, Dv, Cv, Nv

# 7-9, 11. watch rates and watcher prototypes from the fit window
gm = y[:F].mean()


def rate(key, a=50):
    k = key[:F]; ok = k >= 0; K = key.max() + 1
    n = np.bincount(k[ok], minlength=K); s = np.bincount(k[ok], weights=y[:F][ok], minlength=K)
    kv = np.clip(key[F:], 0, None); nv = np.where(key[F:] >= 0, n[kv], 0); sv = np.where(key[F:] >= 0, s[kv], 0)
    return (sv + a * gm) / (nv + a), np.log1p(nv)


ri, ci = rate(item); ra, ca = rate(auth)


def protos(U, key, parent=None, a=20.0):
    """Mean user vector of watchers (lab 1) / non-watchers (lab 0) per key over the fit window, smoothed toward
    `parent` (per-key prior means) or the global mean: (S + a * prior) / (n + a)."""
    k = key[:F]; ok = k >= 0; K = key.max() + 1; res = {}
    for lab in (1, 0):
        m = ok & (y[:F] == lab); n = np.bincount(k[m], minlength=K).astype(np.float64)
        S = np.stack([np.bincount(k[m], weights=U[m, d], minlength=K) for d in range(U.shape[1])], 1)
        P = parent[lab] if parent is not None else U[y[:F] == lab].mean(0)[None, :]
        res[lab] = (S + a * P) / (n[:, None] + a)
    return res


K = item.max() + 1; first_auth = np.zeros(K, np.int64); ii = np.arange(F)[::-1]
first_auth[np.clip(item[:F][ii], 0, None)] = np.clip(auth[:F][ii], 0, None)      # author of each fit item
cnt_i = np.log1p(np.bincount(item[:F][item[:F] >= 0], minlength=K)[np.clip(item[F:], 0, None)])
f_item, f_auth, f_lda, f_cos = [], [], [], []
for i in range(7):
    U = np.asarray(E[:F, i * 32:(i + 1) * 32], np.float64); Uv = np.asarray(E[F:, i * 32:(i + 1) * 32], np.float64)
    pa = protos(U, auth)
    pi = protos(U, item, parent={lab: pa[lab][first_auth] for lab in (1, 0)})
    di = pi[1][np.clip(item[F:], 0, None)] - pi[0][np.clip(item[F:], 0, None)]
    da = pa[1][np.clip(auth[F:], 0, None)] - pa[0][np.clip(auth[F:], 0, None)]
    Sig = np.cov(U[rng.choice(F, 200_000, replace=False)].T); Sig += np.eye(32) * 1e-3 * np.trace(Sig) / 32
    Si = np.linalg.inv(Sig)
    f_item.append((Uv * di).sum(1)); f_auth.append((Uv * da).sum(1)); f_lda.append((Uv * (di @ Si)).sum(1))
    f_cos.append(f_item[-1] / (np.linalg.norm(Uv, axis=1) * np.linalg.norm(di, axis=1) + 1e-9))
    print(f"f{26 + i}: univariate AUC  item-diff {A(yv, f_item[-1]):.4f}  author-diff {A(yv, f_auth[-1]):.4f}  "
          f"LDA {A(yv, f_lda[-1]):.4f}  cos {A(yv, f_cos[-1]):.4f}   ({time.time() - t1:.0f}s)", flush=True)
    del U, Uv

half = len(yv) // 2; a_, b_ = slice(0, half), slice(half, None)


def probe(blocks=()):
    X = np.column_stack([lg(c5)] + list(blocks))
    mu, sd = X[a_].mean(0), X[a_].std(0) + 1e-9; Z = (X - mu) / sd
    m = LogisticRegression(C=1.0, max_iter=3000).fit(Z[a_], yv[a_]); return A(yv[b_], m.decision_function(Z[b_]))


base = probe(); res = {"c5x4 alone, 2nd half of V2 (LR-recalibrated)": round(base, 5)}
res["positive control: + sid XGB base logit (known blend partner)"] = round(probe([lg(np.load(R + "out/nn/xgb_ref/43ac4112__V2_va.npy").astype(np.float64))]) - base, 5)
for nm, blk in [("+ item/author watch rate + log counts", [ri, ci, ra, ca]),
                ("+ 7 item watcher-diff + item count", f_item + [cnt_i]),
                ("+ 7 author watcher-diff", f_auth),
                ("+ 7 item LDA-whitened + count", f_lda + [cnt_i]),
                ("+ 7 item cosine + count", f_cos + [cnt_i]),
                ("+ all of the above", f_item + f_auth + f_lda + f_cos + [ri, ci, ra, ca])]:
    res[nm] = round(probe(blk) - base, 5)
print(json.dumps(res, indent=1), f"total {time.time() - t0:.0f}s", flush=True)

# 7-9, 11 (nonlinear): XGB residual probe, base_margin = logit(c5 x4), same recipe as work/transformer/eda_errors.py.
# Fit on the first half of V2 valid (time), early-stop + score on the second half (optimistic for every arm alike).
import xgboost as xgb
prm = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", eta=0.05, max_depth=5, min_child_weight=50,
           subsample=0.8, colsample_bytree=0.5, reg_lambda=10, nthread=8, seed=0)
Xraw = np.asarray(Xn[F:], np.float32)
UD = np.column_stack(f_item + f_auth + f_lda + f_cos + [ri, ci, ra, ca, cnt_i]).astype(np.float32)


def xprobe(X):
    m = lg(c5)
    da = xgb.DMatrix(X[a_], yv[a_], base_margin=m[a_]); db = xgb.DMatrix(X[b_], yv[b_], base_margin=m[b_])
    bst = xgb.train(prm, da, 400, evals=[(db, "b")], early_stopping_rounds=50, verbose_eval=False)
    return round(A(yv[b_], bst.predict(db, iteration_range=(0, bst.best_iteration + 1))) - A(yv[b_], c5[b_]), 5), bst.best_iteration


xr = {"raw numerics (control: column residual left in c5)": xprobe(Xraw),
      "user-data block only (watcher protos + watch rates + counts)": xprobe(UD),
      "raw numerics + user-data block": xprobe(np.hstack([Xraw, UD]))}
print(json.dumps(xr, indent=1), f"total {time.time() - t0:.0f}s", flush=True)
