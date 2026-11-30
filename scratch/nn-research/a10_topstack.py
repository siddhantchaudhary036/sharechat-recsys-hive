# Inside top-author rows only: does any single key feature (binned) add to the NN? (fit valid half A, score half B)
import sys, numpy as np
sys.path.insert(0, ".")
from common import *
from sklearn.linear_model import LogisticRegression
Y = y(); author = col("feature23")
X = {c: col(c).astype(np.float64) for c in ["feature418", "feature419", "feature488", "feature500", "feature37", "feature53", "feature33", "feature47", "lat_30_46", "dot_32_43", "hour"]}
def bins(x, xa, K=20):
    q = np.unique(np.nanquantile(xa, np.linspace(0, 1, K + 1)[1:-1])); b = np.where(np.isnan(x), len(q) + 1, np.searchsorted(q, x, "right"))
    return np.eye(len(q) + 2)[b][:, 1:]
def lr(XA, yA, XB, yB):
    mu, sd = XA.mean(0), XA.std(0) + 1e-9
    return auc(yB, LogisticRegression(max_iter=300).fit((XA - mu) / sd, yA).decision_function((XB - mu) / sd))
for f in ["K1", "K3"]:
    F = FOLDS[f]; va = np.arange(F, N); top = np.bincount(author[:F][author[:F] >= 0]).argmax()
    g = author[va] == top; idx = va[g]; yv = Y[idx]; ln = logit(nn(f)[g]); lx = logit(xgb(f)[g])
    h = len(idx) // 2; A, B = slice(0, h), slice(h, None); base = auc(yv[B], ln[B])
    out = [f"xgb {lr(np.c_[ln, lx][A], yv[A], np.c_[ln, lx][B], yv[B]) - base:+.5f}"]
    ic = np.log1p(np.maximum(fit_counts(col('feature18'), F)[idx], 0))
    for c, x in list(X.items()) + [("log_item_cnt", None)]:
        xx = ic if x is None else x[idx]; Bn = bins(xx, xx[A])
        out.append(f"{c} {lr(np.c_[ln, Bn][A], yv[A], np.c_[ln, Bn][B], yv[B]) - base:+.5f}")
    print(f"== {f} TOP rows half B NN {base:.5f}: " + " | ".join(out))
