"""EDA for the retrieval path: is there neighbourhood signal, and where?

Probes (all on the standard 60k time split, fit = first 48k):
  1. Pure kNN readout AUC in several spaces (no training): all-626
     standardised, geometry-only (42), top-40 univariate features,
     PCA-whitened all-626. Readout = mean label of k nearest fit rows.
  2. Neighbour author/item overlap: fraction of a val row's 50 nearest
     neighbours (all-626 space) sharing its author (feature23) or item
     (feature18), vs the base rate — tests whether retrieval collapses
     onto author identity (i.e. is just target encoding in disguise).
  3. Neighbour label separation by k: mean neighbour positive rate for
     positive vs negative val rows.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from smoke import load_smoke_frame

ROWS = 60000
DATA = "/home/hatch/workspace/sharechat-dayone/data/raw/train.parquet"


def knn_readout(x_fit, y_fit, x_val, ks=(10, 50, 200), chunk=2000):
    """Mean neighbour label for each val row at each k (one sort)."""
    xf = x_fit / (np.linalg.norm(x_fit, axis=1, keepdims=True) + 1e-9)
    xv = x_val / (np.linalg.norm(x_val, axis=1, keepdims=True) + 1e-9)
    out = {k: np.empty(len(x_val)) for k in ks}
    idx_out = np.empty((len(x_val), max(ks)), dtype=np.int64)
    for i in range(0, len(x_val), chunk):
        sim = xv[i:i + chunk] @ xf.T
        part = np.argpartition(-sim, max(ks), axis=1)[:, :max(ks)]
        rows = np.arange(part.shape[0])[:, None]
        order = np.argsort(-sim[rows, part], axis=1)
        nn = part[rows, order]
        idx_out[i:i + chunk] = nn
        lab = y_fit[nn]
        for k in ks:
            out[k][i:i + chunk] = lab[:, :k].mean(axis=1)
    return out, idx_out


def main():
    x, y = load_smoke_frame(DATA, ROWS)
    n_fit = int(0.8 * len(x))
    x_fit, y_fit = x[:n_fit], y[:n_fit]
    x_val, y_val = x[n_fit:], y[n_fit:]
    mu, sd = x_fit.mean(0), x_fit.std(0) + 1e-6
    xs_fit, xs_val = (x_fit - mu) / sd, (x_val - mu) / sd

    uni = np.array([roc_auc_score(y_fit, x_fit[:, j]) for j in range(x.shape[1])])
    uni = np.maximum(uni, 1 - uni)
    top40 = np.argsort(-uni)[:40]

    spaces = {
        "all626_std": (xs_fit, xs_val),
        "geometry42": (xs_fit[:, -42:], xs_val[:, -42:]),
        "top40_uni": (xs_fit[:, top40], xs_val[:, top40]),
    }
    # PCA-whitened space from fit covariance (eigh on 626x626 is fine).
    cov = np.cov(xs_fit.T) + 1e-4 * np.eye(xs_fit.shape[1])
    evals, evecs = np.linalg.eigh(cov)
    w = evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 1e-6))) @ evecs.T
    spaces["all626_whitened"] = (xs_fit @ w, xs_val @ w)

    nn_idx = None
    for name, (a, b) in spaces.items():
        ro, idx = knn_readout(a, y_fit, b)
        line = " | ".join(
            f"k={k}: {roc_auc_score(y_val, ro[k]):.4f}" for k in ro)
        print(f"[eda] space {name:16s} kNN readout AUC  {line}", flush=True)
        if name == "all626_std":
            nn_idx = idx
            for k in (10, 50, 200):
                lab = y_fit[idx[:, :k]]
                sep = lab[y_val > 0.5].mean() - lab[y_val < 0.5].mean()
                print(f"[eda]   k={k}: neighbour pos-rate separation "
                      f"(pos rows - neg rows) = {sep:.4f}", flush=True)

    # Author / item overlap of the neighbourhood (all626 space).
    df = (pl.scan_parquet(DATA)
          .select(["feature23", "feature18"]).limit(ROWS).collect())
    author = df["feature23"].to_numpy()
    item = df["feature18"].to_numpy()
    a_fit, a_val = author[:n_fit], author[n_fit:]
    i_fit, i_val = item[:n_fit], item[n_fit:]
    same_a = (a_fit[nn_idx[:, :50]] == a_val[:, None]).mean()
    same_i = (i_fit[nn_idx[:, :50]] == i_val[:, None]).mean()
    vc = pl.Series(a_fit).value_counts(sort=True)
    print(f"[eda] neighbour overlap @k50: same-author {same_a:.3f} "
          f"(top author is {vc[0,1]/len(a_fit):.2f} of fit rows), "
          f"same-item {same_i:.3f} (item base rate ~{1/len(set(i_fit)):.5f})",
          flush=True)
    # kNN readout using ONLY same-author neighbours vs cross-author:
    # if same-author readout >> all-neighbour readout, retrieval here is
    # mostly author TE in disguise.
    print("[eda] done")


if __name__ == "__main__":
    main()
