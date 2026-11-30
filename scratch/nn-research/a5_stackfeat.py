# Per-feature stacking gain over the NN: LR on [logit NN, 20-bin one-hot of x] fit on valid half A, AUC on half B.
import sys, numpy as np, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
sys.path.insert(0, ".")
from common import *
from sklearn.linear_model import LogisticRegression
Y = y()
pf = pq.ParquetFile(f"{ROOT}/data/sharechat/train.parquet")
RAW = ["feature52", "feature152", "feature58", "feature59", "feature57", "feature37", "feature581", "feature115", "feature439", "feature479", "feature53", "feature47"]
raw = {}
for c in RAW:
    raw[c] = np.concatenate([pc.cast(pf.read_row_group(g, columns=[c])[c], pa.float64()).to_numpy(zero_copy_only=False) for g in range(pf.metadata.num_row_groups)])
ts = col("feature1").astype(np.float64) / 1000
def ep(v): return np.where(v > 1e11, v / 1000, v)
raw["age58_d"] = (ts - ep(raw["feature58"])) / 86400; raw["age59_d"] = (ts - ep(raw["feature59"])) / 86400; raw["age57_d"] = (ts - ep(raw["feature57"])) / 86400
for c in ["lat_30_46", "dot_32_43", "dot_30_46", "hour"]:
    raw[c] = col(c).astype(np.float64)
def bins(x, xa, K=20):
    q = np.unique(np.nanquantile(xa, np.linspace(0, 1, K + 1)[1:-1]))
    b = np.where(np.isnan(x), len(q) + 1, np.searchsorted(q, x, "right"))
    return np.eye(len(q) + 2)[b][:, 1:]
def lr(XA, yA, XB, yB):
    mu, sd = XA.mean(0), XA.std(0) + 1e-9
    m = LogisticRegression(C=1.0, max_iter=300).fit((XA - mu) / sd, yA); return auc(yB, m.decision_function((XB - mu) / sd))
for f in ["K1", "K3"]:
    F = FOLDS[f]; va = np.arange(F, N); yv = Y[va]; pn, px = nn(f), xgb(f); ln = logit(pn)
    h = len(va) // 2; A, B = slice(0, h), slice(h, None)
    base = auc(yv[B], pn[B]); print(f"\n== {f} NN(B) {base:.5f}")
    cands = {**{k: v[va] for k, v in raw.items()}, "xgb_logit": logit(px)}
    for c, x in cands.items():
        Xb = bins(x, x[A]); XA = np.c_[ln[A], Xb[A]]; XB = np.c_[ln[B], Xb[B]]
        g = lr(XA, yv[A], XB, yv[B])
        g2 = lr(np.c_[XA, ln[A, None] * Xb[A]], yv[A], np.c_[XB, ln[B, None] * Xb[B]], yv[B])
        print(f"  {c:<12} +bins {g-base:+.5f}   +bins*nn {g2-base:+.5f}", flush=True)
