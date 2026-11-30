# Sensitivity of global AUC to a logit offset on top-author rows (between-regime calibration), per fold and per valid half.
import sys, numpy as np
sys.path.insert(0, ".")
from common import *
Y = y(); author = col("feature23")
ds = [-0.3, -0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2, 0.3]
for f in ["K1", "V1", "K3"]:
    F = FOLDS[f]; va = np.arange(F, N); yv = Y[va]; ln = logit(nn(f)); lx = logit(xgb(f))
    top = np.bincount(author[:F][author[:F] >= 0]).argmax(); g = (author[va] == top).astype(float)
    h = len(va) // 2
    for nm, sl in [("all", slice(None)), ("half A", slice(0, h)), ("half B", slice(h, None))]:
        r = [auc(yv[sl], (ln + d * g)[sl]) for d in ds]; b = int(np.argmax(r))
        rx = [auc(yv[sl], (lx + d * g)[sl]) for d in ds]; bx = int(np.argmax(rx))
        print(f"{f} {nm:<6} NN: best d {ds[b]:+.2f} gain {r[b]-r[4]:+.5f} [{' '.join(f'{v-r[4]:+.4f}' for v in r)}] | XGB best d {ds[bx]:+.2f} gain {rx[bx]-rx[4]:+.5f}")
