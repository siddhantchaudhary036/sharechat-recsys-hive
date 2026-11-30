"""Denominator recovery for stored-ratio columns: x = k/n with small n -> recover n (min q with x*q integer), k.
Checks on a 200k fit-window sample: does n carry signal (AUC), is it already in the row (max |spearman| vs all cols),
and does the smoothed rate beat the raw ratio."""
import json, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]; O = ROOT / "out/sid"
NUM = json.load(open(O / "eda_artifacts.json"))["NUM_COLS"]; col = {c: j for j, c in enumerate(NUM)}
pr = pd.read_csv(ROOT / "work/fe_hunt/results/probe.csv")
cands = pr[(pr.lattice > 0.9)].col.tolist()
X = np.load(O / "tr_num.npy", mmap_mode="r"); y = np.load(O / "y.npy")
idx = np.sort(np.random.default_rng(0).choice(1_150_000, 200_000, replace=False))
Xs = np.asarray(X[idx], np.float64); ys = y[idx]
R = np.apply_along_axis(rankdata, 0, np.nan_to_num(Xs[:, ::1], nan=-1))  # ranks of all cols for max-corr check
def A(v, m=None):
    m = np.isfinite(v) if m is None else m; a = roc_auc_score(ys[m], v[m]); return max(a, 1 - a)
def recover(x, qmax=200):
    n = np.full(len(x), np.nan)
    for q in range(1, qmax + 1):
        hit = np.isnan(n) & np.isfinite(x) & (np.abs(x * q - np.round(x * q)) < 1e-4 * q); n[hit] = q
    return n
out = []
for c in cands:
    x = Xs[:, col[c]]; n = recover(x); k = np.round(x * n); m = np.isfinite(n)
    prior = np.nanmean(x); sm = (k + prior * 5) / (n + 5)
    rn = rankdata(np.nan_to_num(n, nan=-1)); mc = np.abs([np.corrcoef(rn, R[:, j])[0, 1] for j in range(R.shape[1]) if NUM[j] != c])
    jbest = int(np.nanargmax(mc)); others = [d for d in NUM if d != c]
    out.append(dict(col=c, recovered=float(m.mean()), n_median=float(np.nanmedian(n)), auc_raw=A(x), auc_n=A(n), auc_k=A(k),
                    auc_smooth=A(sm), n_max_corr=float(mc[jbest]), n_twin=others[jbest]))
    print(out[-1], flush=True)
pd.DataFrame(out).to_csv(ROOT / "work/fe_hunt/results/denom.csv", index=False)
