"""Cheap column probes on a 200k-row sample of the V2 fit window (train rows [0,1.15M)), CPU only.
Per numeric column: n_unique, frac integer-valued, frac in [0,1], AUC, |spearman| with time, and
'lattice' = fraction of [0,1] values that are p/q with q<=50 (a sign the column is a stored ratio)."""
import json, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]; O = ROOT / "out/sid"
art = json.load(open(O / "eda_artifacts.json")); NUM = art["NUM_COLS"]
X = np.load(O / "tr_num.npy", mmap_mode="r"); y = np.load(O / "y.npy"); t = np.load(O / "tr_tms.npy")
rng = np.random.default_rng(0); idx = np.sort(rng.choice(1_150_000, 200_000, replace=False))
Xs = np.asarray(X[idx], np.float64); ys = y[idx]; tr = rankdata(t[idx])
rows = []
for j, c in enumerate(NUM):
    x = Xs[:, j]; m = np.isfinite(x); xv = x[m]
    if len(xv) < 1000 or np.nanstd(xv) == 0: rows.append(dict(col=c, dead=True)); continue
    u = np.unique(xv); isint = np.mean(np.abs(xv - np.round(xv)) < 1e-6)
    in01 = np.mean((xv >= 0) & (xv <= 1)); lat = np.nan
    if in01 > 0.95 and isint < 0.9:
        v = xv[(xv > 0) & (xv < 1)][:20000]; best = np.full(len(v), False)
        for q in range(2, 51): best |= np.abs(v * q - np.round(v * q)) < 1e-4 * q
        lat = float(best.mean()) if len(v) else np.nan
    a = roc_auc_score(ys[m], xv); r = np.corrcoef(rankdata(xv), tr[m])[0, 1]
    rows.append(dict(col=c, n_unique=int(len(u)), frac_int=float(isint), in01=float(in01), lattice=lat,
                     auc=float(max(a, 1 - a)), time_rho=float(r), null=float(1 - m.mean())))
df = pd.DataFrame(rows); df.to_csv(ROOT / "work/fe_hunt/results/probe.csv", index=False)
d = df[df["dead"].ne(True)] if "dead" in df else df
print("columns:", len(df), "dead:", int(df.get("dead", pd.Series()).fillna(False).sum()))
print("\n== stored-ratio candidates (in [0,1], non-integer, lattice q<=50 share):")
print(d[d.lattice.notna()].sort_values("lattice", ascending=False)[["col", "n_unique", "lattice", "auc", "time_rho"]].head(25).to_string())
print("\n== time proxies |rho with time| > 0.3:")
print(d[d.time_rho.abs() > 0.3].sort_values("time_rho", key=abs, ascending=False)[["col", "n_unique", "auc", "time_rho", "frac_int"]].to_string())
print("\n== integer-valued float columns (counts stored as float):", int((d.frac_int > 0.99).sum()))
