"""Local EDA for the transformer's token design (CPU, reads the local sid cache out/sid/*.npy via mmap).
Questions (each answer changes a config knob):
  Q1 token coherence: are contiguous 16-column chunks coherent families? vs correlation clusters fit on the
     K1 fit window (rows [0, 600k) -- the smallest fit window, so the grouping is a legal train-only statistic for
     every fold and for the final fit).                                           -> cfg grouping = "chunk" | "corr"
  Q2 bins: how many columns have < 32 distinct values (bins collapse to steps).    -> num_enc / n_bins
  Q3 drift: per token group, early-vs-late adversarial AUC (rows [0,300k) vs the last 300k). Layer 6's feature
     corruption is a robustness prior; drifting groups are where it should matter.    -> fc_rate, per-group rates
  Q4 signal: per token group, max univariate |AUC-0.5| on the fit window.          -> which tokens carry label
Writes work/transformer/results/eda_tokens.json and corr_groups.json (column-name groups).
Usage (from repo root):  python -u work/transformer/eda_tokens.py
"""
import json, os, time
import numpy as np, pyarrow.parquet as pq
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
C = f"{ROOT}/out/sid"; OUTD = f"{ROOT}/work/transformer/results"; os.makedirs(OUTD, exist_ok=True)
t0 = time.time()
types = {f.name: str(f.type) for f in pq.ParquetFile(f"{ROOT}/data/sharechat/train.parquet").schema_arrow}
LIST = [c for c, t in types.items() if t.startswith("list")]
STR = [c for c, t in types.items() if t == "string" and c != "request_id"]
NUM = [c for c in types if c not in LIST + STR + ["request_id", "watched", "feature1"]]
Xn = np.load(f"{C}/tr_num.npy", mmap_mode="r"); y = np.load(f"{C}/y.npy").astype(np.float32)
N = len(y); assert Xn.shape == (N, len(NUM)), (Xn.shape, len(NUM))
keep = [j for j, c in enumerate(NUM) if c not in ("feature57", "feature58", "feature59")]
names = [NUM[j] for j in keep]
rng = np.random.default_rng(0)
FIT = 600_000
s_fit = np.sort(rng.choice(FIT, 150_000, replace=False))
s_early = np.sort(rng.choice(300_000, 60_000, replace=False))
s_late = np.sort(rng.choice(np.arange(N - 300_000, N), 60_000, replace=False))
A = np.asarray(Xn[s_fit][:, keep], np.float64); ya = y[s_fit]
print(f"loaded {A.shape} in {time.time()-t0:.0f}s", flush=True)


def fast_auc(x, yy):
    ok = ~np.isnan(x)
    if ok.sum() < 100 or len(np.unique(yy[ok])) < 2:
        return 0.5
    r = rankdata(x[ok]); p = yy[ok] > 0.5; n1 = float(p.sum()); n0 = float(len(p)) - n1
    return float((r[p].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# Q2 cardinality
nun = np.array([len(np.unique(a[~np.isnan(a)])) for a in A.T])
# Q4 univariate signal
uauc = np.array([fast_auc(a, ya) for a in A.T]); strength = np.abs(uauc - 0.5)
# Q3 per-column drift: AUC of the column separating early vs late rows
E = np.asarray(Xn[s_early][:, keep], np.float64); L = np.asarray(Xn[s_late][:, keep], np.float64)
lab = np.r_[np.zeros(len(E)), np.ones(len(L))]
drift = np.array([abs(fast_auc(np.r_[E[:, j], L[:, j]], lab) - 0.5) for j in range(len(keep))])
print(f"univariate + drift done {time.time()-t0:.0f}s", flush=True)

# Q1 correlation structure (Spearman on the fit window, NaN -> column median rank)
R = np.empty_like(A)
for j in range(A.shape[1]):
    a = A[:, j]; m = np.isnan(a); r = np.empty(len(a)); r[~m] = rankdata(a[~m]); r[m] = np.nanmean(r[~m]) if (~m).any() else 0
    R[:, j] = r
const = R.std(0) < 1e-9
R = (R - R.mean(0)) / (R.std(0) + 1e-12)
CORR = np.abs(R.T @ R / len(R)); CORR[const, :] = 0; CORR[:, const] = 0; np.fill_diagonal(CORR, 1.0)
print(f"corr {CORR.shape} done {time.time()-t0:.0f}s", flush=True)


def coherence(groups):
    w = []; n = []
    for g in groups:
        if len(g) > 1:
            sub = CORR[np.ix_(g, g)]; w.append((sub.sum() - len(g)) / (len(g) * (len(g) - 1))); n.append(len(g))
    return float(np.average(w, weights=n)), float(np.mean(CORR[np.triu_indices(len(CORR), 1)]))


chunk = [list(range(s, min(s + 16, len(names)))) for s in range(0, len(names), 16)]
Z = linkage(squareform(1 - CORR, checks=False), "average")
res = {}
for k in (24, 37, 50, 74):
    lab_k = fcluster(Z, k, "maxclust")
    groups = [list(np.flatnonzero(lab_k == c)) for c in np.unique(lab_k)]
    # cap token width at 24 columns: split oversized clusters in column order (keeps projections small)
    capped = [g[i:i + 24] for g in groups for i in range(0, len(g), 24)]
    res[k] = dict(n_tokens=len(capped), coherence=coherence(capped)[0], max_size=max(map(len, capped)),
                  groups=[[names[j] for j in g] for g in capped])
ch, base = coherence(chunk)
print(f"Q1 coherence (weighted mean within-token |rho|): chunk16 {ch:.3f} ({len(chunk)} tokens) | random pair {base:.3f}")
for k, r in res.items():
    print(f"   corr-cluster k={k}: {r['coherence']:.3f} ({r['n_tokens']} tokens after cap 24, max size {r['max_size']})")


def per_group(groups):
    return [dict(cols=[names[j] for j in g][:3] + (["..."] if len(g) > 3 else []), size=len(g),
                 signal_max=float(strength[g].max()), signal_mean=float(strength[g].mean()),
                 drift_max=float(drift[g].max()), drift_mean=float(drift[g].mean()),
                 low_card=int((nun[g] < 32).sum())) for g in groups]


pg = per_group(chunk)
print("Q2 columns with < 32 distinct values:", int((nun < 32).sum()), "of", len(nun), "| constant:", int((nun <= 1).sum()))
print("Q3 drift |AUC-0.5| early vs late: median", round(float(np.median(drift)), 4), "p90", round(float(np.quantile(drift, .9)), 4),
      "max", round(float(drift.max()), 4), names[int(drift.argmax())])
print("   top drifting chunk16 tokens:", sorted([(round(g["drift_max"], 3), g["cols"][0]) for g in pg], reverse=True)[:6])
print("Q4 top signal chunk16 tokens:", sorted([(round(g["signal_max"], 3), g["cols"][0]) for g in pg], reverse=True)[:8])
print("   tokens with max |AUC-0.5| < 0.02 (near-dead):", sum(g["signal_max"] < 0.02 for g in pg), "of", len(pg))
best_k = max(res, key=lambda k: res[k]["coherence"] - 0.0005 * res[k]["n_tokens"])
json.dump(dict(fit_rows=FIT, sample=len(s_fit), chunk16=dict(coherence=ch, groups=pg), random_pair=base,
               corr={k: {kk: v for kk, v in r.items() if kk != "groups"} for k, r in res.items()},
               n_lowcard=int((nun < 32).sum()), drift_median=float(np.median(drift)),
               columns={n: dict(nunique=int(u), auc=float(a), drift=float(d)) for n, u, a, d in zip(names, nun, uauc, drift)}),
          open(f"{OUTD}/eda_tokens.json", "w"), indent=1)
json.dump({str(k): r["groups"] for k, r in res.items()}, open(f"{OUTD}/corr_groups.json", "w"))
print(f"wrote results/eda_tokens.json + corr_groups.json (suggested k={best_k}) in {time.time()-t0:.0f}s")
