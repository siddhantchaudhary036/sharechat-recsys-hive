"""Monotone-XGB leg, step 1 (CPU, free): pick constraint directions from the V2 FIT rows only [0, 1.15M).
Candidates (Siddhant 25 Nov): the 49 latent sums dot(u_p, v_q) + feature(33+p) + feature(47+q), and feature189-252.
Per candidate: 20 quantile bins on fit rows, watch rate per bin, Spearman(bin, rate) on the whole fit window and on each
half (rows [0, 575k) and [575k, 1.15M)). Constrain (+1/-1) only if |rho| >= THR on the whole window AND both halves with
the same sign: a direction that holds across time, which is the whole point (drift robustness).
Output: work/monotone/results/directions.json  {name: {rho, rho_h1, rho_h2, dir}}
Usage (repo root): python work/monotone/directions.py"""
import json, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, "work/drift"); from common import C, NUM, UI, VI, y, _tr

F = 1_150_000; THR = 0.9; NB = 20
col = {n: i for i, n in enumerate(NUM)}


def latent(rows_slice):
    out = np.empty((F, 49), np.float32); CH = 100_000
    for s in range(0, F, CH):
        e = min(s + CH, F); E = np.nan_to_num(np.asarray(_tr["emb"][s:e], dtype=np.float32)); X = np.asarray(_tr["num"][s:e])
        out[s:e] = np.stack([(E[:, UI[p] * 32:(UI[p] + 1) * 32] * E[:, VI[q] * 32:(VI[q] + 1) * 32]).sum(1)
                                  + X[:, col[f"feature{33 + p}"]] + X[:, col[f"feature{47 + q}"]]
                                  for p in range(7) for q in range(7)], 1)
    return out


def curve_rho(x, t):
    ok = ~np.isnan(x); x, t = x[ok], t[ok]
    q = np.unique(np.quantile(x, np.linspace(0, 1, NB + 1)))
    if len(q) < 4: return np.nan, len(q) - 1
    b = np.clip(np.searchsorted(q, x, side="right") - 1, 0, len(q) - 2)
    n = np.bincount(b, minlength=len(q) - 1); r = np.bincount(b, weights=t, minlength=len(q) - 1) / np.maximum(n, 1)
    keep = n >= 500
    if keep.sum() < 4: return np.nan, int(keep.sum())
    return float(spearmanr(np.arange(len(r))[keep], r[keep])[0]), int(keep.sum())


yf = y[:F].astype(np.float32); H = F // 2
cands = {f"latent_u{p}_v{q}": None for p in range(7) for q in range(7)}
L = latent(None)
for j, n in enumerate(cands): cands[n] = L[:, j]
for i in range(189, 253):
    n = f"feature{i}"
    if n in col: cands[n] = np.asarray(_tr["num"][:F, col[n]], dtype=np.float32)
res = {}
for n, x in cands.items():
    r, nb = curve_rho(x, yf); r1, _ = curve_rho(x[:H], yf[:H]); r2, _ = curve_rho(x[H:], yf[H:])
    rr = np.array([r, r1, r2]); d = 0
    if np.all(np.isfinite(rr)) and np.all(np.abs(rr) >= THR) and len(set(np.sign(rr))) == 1: d = int(np.sign(r))
    res[n] = dict(rho=r, rho_h1=r1, rho_h2=r2, bins=nb, nan_frac=float(np.isnan(x).mean()), dir=d)
    print(f"{n:16s} rho {r:+.3f} h1 {r1:+.3f} h2 {r2:+.3f} bins {nb:2d} nan {res[n]['nan_frac']:.2f} -> {d:+d}", flush=True)
n_c = sum(v["dir"] != 0 for v in res.values())
print(f"constrained {n_c} / {len(res)}  (+1: {sum(v['dir'] > 0 for v in res.values())}, -1: {sum(v['dir'] < 0 for v in res.values())})")
json.dump(dict(thr=THR, bins=NB, fit_rows=F, feats=res), open("work/monotone/results/directions.json", "w"), indent=1, default=float)
