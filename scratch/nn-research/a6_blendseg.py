# Where does XGB's complementary signal live? blend gain by regime + pair decomposition of global AUC.
import sys, numpy as np
sys.path.insert(0, ".")
from common import *
Y = y(); author = col("feature23"); f418 = col("feature418")
def pair_decomp(yy, p, g):
    """AUC split into within-group pairs and cross-group pairs (g boolean)."""
    from scipy.stats import rankdata
    out = {}
    for name, mpos, mneg in [("within TOP", g, g), ("within rest", ~g, ~g), ("pos TOP x neg rest", g, ~g), ("pos rest x neg TOP", ~g, g)]:
        P = p[(yy == 1) & mpos]; Nn = p[(yy == 0) & mneg]
        allv = np.concatenate([P, Nn]); r = rankdata(allv)
        U = r[:len(P)].sum() - len(P) * (len(P) + 1) / 2
        out[name] = (U / (len(P) * len(Nn)), len(P) * len(Nn))
    return out
for f in ["K1", "V1", "K3"]:
    F = FOLDS[f]; va = np.arange(F, N); yv = Y[va]; pn, px = nn(f), xgb(f)
    top = np.bincount(author[:F][author[:F] >= 0]).argmax(); g = author[va] == top
    print(f"\n== {f}")
    for w in [0.0, 0.2, 0.3]:
        pb = (1 - w) * pn + w * px
        d = pair_decomp(yv, pb, g); tot = sum(v[1] for v in d.values())
        print(f"  w_xgb={w:.1f} global {auc(yv, pb):.5f} | " + " | ".join(f"{k} {v[0]:.5f} ({100*v[1]/tot:.0f}%)" for k, v in d.items()))
    # optimal per-regime weight
    for name, m in [("TOP", g), ("rest", ~g)]:
        r = [(w, auc(yv[m], (1 - w) * pn[m] + w * px[m])) for w in [0, .1, .2, .3, .4, .5]]
        b = max(r, key=lambda t: t[1]); print(f"  {name}: NN {r[0][1]:.5f} best w {b[0]} -> {b[1]:.5f} ({b[1]-r[0][1]:+.5f})")
