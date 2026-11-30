# Within-NN-decile ordering, split by regime: where does XGB order rows better than the NN?
import sys, numpy as np
sys.path.insert(0, ".")
from common import *
Y = y(); author = col("feature23"); f418 = col("feature418")
for f in ["K1", "V1", "K3"]:
    F = FOLDS[f]; va = np.arange(F, N); yv = Y[va]; pn, px = nn(f), xgb(f)
    top = np.bincount(author[:F][author[:F] >= 0]).argmax(); g = author[va] == top
    q = np.quantile(pn, np.linspace(0, 1, 11)); d = np.clip(np.searchsorted(q[1:-1], pn, "right"), 0, 9)
    row = []
    for k in range(10):
        s = []
        for m in [g, ~g]:
            mm = (d == k) & m; s.append(f"{auc(yv[mm], pn[mm]):.3f}/{auc(yv[mm], px[mm]):.3f}")
        row.append(f"d{k} T {s[0]} R {s[1]} top%{100*g[d==k].mean():.0f}")
    print(f"== {f}  (NN/XGB within decile, T=top author, R=rest)"); print("\n".join("   " + r for r in row))
