# Learning curve on COMMON rows (same rows scored by models fit on 600k/800k/1.0M/1.15M), plus disagreement anatomy.
import sys, numpy as np
sys.path.insert(0, ".")
from common import *
Y = y()
P = {f: (nn(f) if f != "V2" else None, xgb(f)) for f in FOLDS}
for lo in [1_000_000, 1_150_000]:
    yy = Y[lo:]; print(f"\ncommon rows [{lo}, N): n={N-lo} pos={yy.mean():.4f}")
    for f, F in FOLDS.items():
        if F > lo: continue
        pn, px = P[f]; o = lo - F
        s = f"  fit {f} ({F//1000}k): XGB {auc(yy, px[o:]):.5f}"
        if pn is not None:
            s += f"  NN {auc(yy, pn[o:]):.5f}  NN-XGB {auc(yy, pn[o:])-auc(yy, px[o:]):+.5f}  blend82 {auc(yy, .8*pn[o:]+.2*px[o:]):.5f}"
            s += f"  meanNN/y {pn[o:].mean()/yy.mean():.3f}"
        print(s)
    # cross-fold NN averaging on common rows (proxy for 'more members' / data-diverse ensembling)
    if lo == 1_000_000:
        a = {f: P[f][0][lo - FOLDS[f]:] for f in ["K1", "V1", "K3"]}
        print(f"  NN avg(K1,V1,K3) {auc(yy, (a['K1']+a['V1']+a['K3'])/3):.5f}   avg(V1,K3) {auc(yy, (a['V1']+a['K3'])/2):.5f}")
        print(f"  corr NN K1-K3 {np.corrcoef(a['K1'], a['K3'])[0,1]:.4f}  V1-K3 {np.corrcoef(a['V1'], a['K3'])[0,1]:.4f}")
        x = {f: P[f][1][lo - FOLDS[f]:] for f in ["K1", "V1", "K3"]}
        print(f"  corr XGB K1-K3 {np.corrcoef(x['K1'], x['K3'])[0,1]:.4f}")

# disagreement anatomy on K1
f = "K1"; F = FOLDS[f]; va = np.arange(F, N); yv = Y[va]; pn, px = P[f]
from scipy.stats import rankdata
rn, rx = rankdata(pn) / len(pn), rankdata(px) / len(px)
dd = rn - rx
author = col("feature23"); top = np.bincount(author[:F][author[:F] >= 0]).argmax(); isTop = author[va] == top
unull = col("unull")[va].astype(bool); lat = col("lat_30_46")[va]; f418 = col("feature418")[va]
ic = fit_counts(col("feature18"), F)[va]
print("\nK1 disagreement anatomy (rank NN - rank XGB, as fraction):  |d| quantiles", np.quantile(np.abs(dd), [.5, .9, .99]).round(3))
for name, m in [("NN >> XGB (d>0.3)", dd > 0.3), ("XGB >> NN (d<-0.3)", dd < -0.3), ("all", np.ones(len(dd), bool))]:
    print(f"  {name:<20} n={m.sum():>7} pos%={100*yv[m].mean():5.2f} top%={100*isTop[m].mean():5.1f} embnull%={100*unull[m].mean():5.2f}"
          f" itemUnseen%={100*(ic[m]<=0).mean():5.1f} mean rankNN={rn[m].mean():.3f} rankX={rx[m].mean():.3f}"
          f" lat_med={np.median(lat[m]):.2f} f418_med={np.nanmedian(f418[m]):.3f}")
# who is right in disagreements: among rows ranked top-10% by one model only
for name, m in [("top10% NN only", (rn > .9) & (rx <= .9)), ("top10% XGB only", (rx > .9) & (rn <= .9)), ("both top10%", (rn > .9) & (rx > .9))]:
    print(f"  {name:<18} n={m.sum():>7} pos%={100*yv[m].mean():5.2f} top-author%={100*isTop[m].mean():5.1f} embnull%={100*unull[m].mean():.2f}")
for name, m in [("bot50% NN only", (rn < .5) & (rx >= .5)), ("bot50% XGB only", (rx < .5) & (rn >= .5))]:
    print(f"  {name:<18} n={m.sum():>7} pos%={100*yv[m].mean():5.2f} top-author%={100*isTop[m].mean():5.1f} embnull%={100*unull[m].mean():.2f}")
