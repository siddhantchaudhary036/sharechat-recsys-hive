# Residual signal on top of the NN v0: what extra information lifts AUC beyond NN?
# Stacker fit on the first half of each fold's validation window (time order), scored on the second half.
import sys, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0] if "/" in __file__ else ".")
from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

Y = y()
hour = col("hour").astype(np.int64)
author, item, user = col("feature23"), col("feature18"), col("feature5")
f418 = col("feature418"); f37, f53 = col("feature37"), col("feature53")
lat = col("lat_30_46"); unull = col("unull").astype(float); del f37, f53


def lr_auc(XA, yA, XB, yB):
    m = LogisticRegression(C=1.0, max_iter=300); mu, sd = XA.mean(0), XA.std(0) + 1e-9
    m.fit((XA - mu) / sd, yA); return auc(yB, m.decision_function((XB - mu) / sd))


def hgb_auc(XA, yA, XB, yB, it=200):
    m = HistGradientBoostingClassifier(max_iter=it, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
                                       l2_regularization=1.0, random_state=0)
    m.fit(XA, yA); return auc(yB, m.predict_proba(XB)[:, 1])


def onehot(v, K):
    return np.eye(K)[v]


for f in ["K1", "V1", "K3"]:
    F = FOLDS[f]; va = np.arange(F, N); yv = Y[va]; pn, px = nn(f), xgb(f)
    h = len(va) // 2; A, B = np.arange(h), np.arange(h, len(va))
    ln, lx = logit(pn), logit(px)
    ac, ic = fit_counts(author, F)[va], fit_counts(item, F)[va]
    top = np.bincount(author[:F][author[:F] >= 0]).argmax(); isTop = (author[va] == top).astype(float)
    aTE, iTE = logit(fit_te(author, Y, F)[va]), logit(fit_te(item, Y, F)[va])
    # recency TE: last 12h-ish of fit (last 200k fit rows)
    iTE_rec = logit(fit_te(np.where(np.arange(N) >= F - 200_000, item, -1), Y, F, m=100.0)[va])
    lac, lic = np.log1p(np.maximum(ac, 0)), np.log1p(np.maximum(ic, 0))
    aband = np.select([isTop > 0, ac <= 0, ac < 10, ac < 100, ac < 1000, ac < 10000], [0, 1, 2, 3, 4, 5], 6)
    iband = np.select([ic <= 0, ic < 10, ic < 100, ic < 1000], [0, 1, 2, 3], 4)
    yA, yB = yv[A], yv[B]
    print(f"\n===== {f}: half B n={len(B)}  NN(B) {auc(yB, pn[B]):.5f}  XGB(B) {auc(yB, px[B]):.5f}")
    base = auc(yB, pn[B])
    class R(dict):
        def __setitem__(s, k, v):
            print(f"  {k:<40} {v:.5f}  {v-base:+.5f}", flush=True)
    res = R()
    res["LR nn+xgb"] = lr_auc(np.c_[ln, lx][A], yA, np.c_[ln, lx][B], yB)
    S = np.c_[onehot(aband, 7), onehot(iband, 5), onehot(hour[va] // 3, 8), unull[va][:, None]]
    res["LR nn + seg dummies (offsets)"] = lr_auc(np.c_[ln, S][A], yA, np.c_[ln, S][B], yB)
    res["LR nn + seg dummies + nn*isTop"] = lr_auc(np.c_[ln, S, ln * isTop][A], yA, np.c_[ln, S, ln * isTop][B], yB)
    Z = np.c_[ln, aTE, iTE, lac, lic]
    res["LR nn + authTE,itemTE,logcnts"] = lr_auc(Z[A], yA, Z[B], yB)
    Z2 = np.c_[ln, iTE_rec, iTE, lic]
    res["LR nn + itemTE(recent200k)+itemTE"] = lr_auc(Z2[A], yA, Z2[B], yB)
    Z3 = np.c_[ln, lx, aTE, iTE, lac, lic]
    res["LR nn + xgb + TE + cnts"] = lr_auc(Z3[A], yA, Z3[B], yB)
    H = np.c_[ln, isTop, aTE, iTE, lac, lic, hour[va], f418[va], lat[va], unull[va]]
    res["HGB nn + TE/cnt/top/hour/418/lat"] = hgb_auc(H[A], yA, H[B], yB)
    res["HGB nn only (monotone ctrl)"] = hgb_auc(ln[A, None], yA, ln[B, None], yB)
    H2 = np.c_[ln, lx, isTop, aTE, iTE, lac, lic, hour[va], f418[va], lat[va], unull[va]]
    res["HGB nn + xgb + all above"] = hgb_auc(H2[A], yA, H2[B], yB)
    # XGB signal within NN deciles (whole valid)
    q = np.quantile(pn, np.linspace(0, 1, 11)); d = np.clip(np.searchsorted(q[1:-1], pn, "right"), 0, 9)
    print("  within NN decile: AUC(NN) / AUC(XGB) / AUC(itemTE) / AUC(authTE) / pos%")
    for k in range(10):
        m = d == k
        print(f"   d{k}: {auc(yv[m], pn[m]):.4f} / {auc(yv[m], px[m]):.4f} / {auc(yv[m], iTE[m]):.4f} / {auc(yv[m], aTE[m]):.4f} / {100*yv[m].mean():.2f}")
