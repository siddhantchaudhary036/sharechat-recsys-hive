# NN v0 vs XGB base: AUC / calibration by segment, per fold.
import sys, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0] if "/" in __file__ else ".")
from common import *

Y = y()
ts = col("feature1"); hour = ((ts // 1000 + 19800) % 86400) // 3600          # IST hour
author, item, user = col("feature23"), col("feature18"), col("feature5")
f418, f37, f53 = col("feature418"), col("feature37"), col("feature53")
u30, v46 = col("feature30"), col("feature46")
lat = np.einsum("nd,nd->n", u30, v46) + np.nan_to_num(f37) + np.nan_to_num(f53)
unull = col("feature30_null") | col("feature32_null") | col("feature26_null")
f3 = col("feature3")
print("feature3 values:", np.unique(f3, return_counts=True))


def table(title, seg, labels, va, yv, pn, px):
    print(f"\n-- {title}")
    print(f"{'seg':<22}{'n':>9}{'rows%':>7}{'pos%':>7}{'aucNN':>8}{'aucXGB':>8}{'dNN-X':>8}{'NN/y':>7}{'X/y':>7}{'bl82':>8}")
    for k, lab in enumerate(labels):
        m = seg == k
        if m.sum() < 200:
            continue
        yy = yv[m]; a, b = auc(yy, pn[m]), auc(yy, px[m]); bl = auc(yy, 0.8 * pn[m] + 0.2 * px[m])
        print(f"{lab:<22}{m.sum():>9}{100*m.mean():>7.1f}{100*yy.mean():>7.2f}{a:>8.4f}{b:>8.4f}{a-b:>+8.4f}"
              f"{pn[m].mean()/max(yy.mean(),1e-9):>7.3f}{px[m].mean()/max(yy.mean(),1e-9):>7.3f}{bl:>8.4f}")


for f in ["K1", "V1", "K3"]:
    F = FOLDS[f]; va = np.arange(F, N); yv = Y[va]; pn, px = nn(f), xgb(f)
    print(f"\n================ fold {f}  F={F}  nvalid={len(va)}  NN {auc(yv,pn):.5f}  XGB {auc(yv,px):.5f}  pos {yv.mean():.4f}"
          f"  meanNN {pn.mean():.4f} meanX {px.mean():.4f}")
    a_cnt = fit_counts(author, F); i_cnt = fit_counts(item, F); u_cnt = fit_counts(user, F)
    top = np.bincount(author[:F][author[:F] >= 0]).argmax()
    # author bands
    ac = a_cnt[va]; isTop = author[va] == top
    bands = np.select([isTop, ac < 0, ac == 0, ac < 10, ac < 100, ac < 1000, ac < 10000], [0, 1, 2, 3, 4, 5, 6], 7)
    table("author (fit-window count)", bands, ["TOP author", "null", "unseen", "1-9", "10-99", "100-999", "1k-10k", "10k+ (non-top)"], va, yv, pn, px)
    ic = i_cnt[va]
    bands = np.select([ic < 0, ic == 0, ic < 10, ic < 100, ic < 1000], [0, 1, 2, 3, 4], 5)
    table("item (fit-window count)", bands, ["null", "unseen", "1-9", "10-99", "100-999", "1000+"], va, yv, pn, px)
    # item seen x top author
    seg = (ic > 0).astype(int) * 2 + isTop.astype(int)
    table("item seen x top-author", seg, ["unseenItem,rest", "unseenItem,TOP", "seenItem,rest", "seenItem,TOP"], va, yv, pn, px)
    uc = u_cnt[va]
    bands = np.select([uc < 0, uc == 0, uc < 5], [0, 1, 2], 3)
    table("user (fit-window count)", bands, ["null", "unseen", "1-4", "5+"], va, yv, pn, px)
    table("hour IST (3h)", hour[va] // 3, [f"{3*h:02d}-{3*h+2:02d}" for h in range(8)], va, yv, pn, px)
    qe = np.nanquantile(f418[:F], np.linspace(0, 1, 11)); d = np.where(np.isnan(f418[va]), 10, np.clip(np.searchsorted(qe[1:-1], f418[va], "right"), 0, 9))
    table("feature418 decile (fit edges)", d, [f"d{i}" for i in range(10)] + ["NaN"], va, yv, pn, px)
    qe = np.quantile(lat[:F], np.linspace(0, 1, 11)); d = np.clip(np.searchsorted(qe[1:-1], lat[va], "right"), 0, 9)
    table("latent dot(30,46)+f37+f53 decile", d, [f"d{i}" for i in range(10)], va, yv, pn, px)
    table("user-emb null (26/30/32 any)", unull[va].astype(int), ["emb ok", "emb null"], va, yv, pn, px)
    vals = np.unique(f3[va]); m3 = {v: k for k, v in enumerate(vals)}
    table("feature3", np.vectorize(m3.get)(f3[va]) if len(vals) < 20 else np.zeros(len(va), int), [str(v) for v in vals], va, yv, pn, px)
    six = np.minimum((np.arange(len(va)) * 6) // len(va), 5)
    table("valid-window sixth", six, [f"s{i}" for i in range(6)], va, yv, pn, px)
