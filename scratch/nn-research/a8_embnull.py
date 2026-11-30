# Emb-null rows: how much global AUC is at stake? offset sweep + in-segment XGB substitution (upper bound).
import sys, numpy as np
sys.path.insert(0, ".")
from common import *
Y = y(); un = col("unull").astype(bool); vn = col("vnull").astype(bool)
for f in ["K1", "V1", "K3"]:
    F = FOLDS[f]; va = np.arange(F, N); yv = Y[va]; ln, lx = logit(nn(f)), logit(xgb(f)); g = un[va]
    base = auc(yv, ln)
    r = {d: auc(yv, ln + d * g) - base for d in [-1, -0.5, -0.3, -0.2, -0.1, 0.1]}
    # substitute: inside null rows use XGB logit shifted to NN's mean there (ordering from XGB)
    sub = ln.copy(); sub[g] = lx[g] - lx[g].mean() + ln[g].mean()
    print(f"{f}: null rows {g.sum()} pos {yv[g].sum():.0f}  offsets " + " ".join(f"{d:+.1f}:{v:+.5f}" for d, v in r.items())
          + f" | XGB-order inside null {auc(yv, sub)-base:+.5f} | video-null rows {vn[va].sum()}")
