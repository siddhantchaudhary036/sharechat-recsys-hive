# Residual probe, part 3: sid-style derived blocks the NN v0 does not have (all row-local; detection fit on rows < F).
#   lagdiff_auto : diffs + ratios of auto-detected near-duplicate column pairs (|r| > 0.98, |id gap| >= 10), like
#                  sid_xgb_modal.py `lag_diff`, minus the 388..412 / +28 pairs NN v0 already has
#   ratios_arsen : Arsen's other counter-ratio blocks (87-98)/86, (100-105)/99, (155-167)/154, (168-180)/167, (181-188)/180
#   rowstats     : NaN count + mean/std/min/max of z-scored 313-512 block (sid `rowstats`)
#   numcross     : x, /, - for the top-6 univariate columns (sid `num_cross`, smaller)
import sys, json, time, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
FOLD = sys.argv[1] if len(sys.argv) > 1 else "K3"; F = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000}[FOLD]
C = "out/sid"; M = json.load(open(f"{C}/eda_artifacts.json")); NUM = M["NUM_COLS"]; col = {c: j for j, c in enumerate(NUM)}
Xn = np.load(f"{C}/tr_num.npy", mmap_mode="r"); y = np.load(f"{C}/y.npy").astype(float); N = len(y); yv = y[F:]; half = (N - F) // 2
pn = np.load(f"out/nn/W1/v0__{FOLD}_va.npy").astype(float); lg = np.log(np.clip(pn, 1e-6, 1 - 1e-6) / np.clip(1 - pn, 1e-6, 1))
t0 = time.time(); p = lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
P = dict(num_leaves=15, learning_rate=0.08, min_data_in_leaf=500, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
         verbose=-1, objective="binary", seed=0, num_threads=4)
def probe(extra):
    X = lg[:, None] if extra is None else np.column_stack([lg, extra])
    return np.array([roc_auc_score(yv[b], lgb.train(P, lgb.Dataset(X[a], yv[a]), 150).predict(X[b]))
                     for a, b in [(slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))]])
base = probe(None); res = {"_base": base.tolist()}; p(FOLD, "probe(nn)", np.round(base, 5))
def report(nm, ex):
    d = probe(ex) - base; res[nm] = d.tolist(); p(f"{nm:20s} n={ex.shape[1] if ex.ndim > 1 else 1:4d} delta {d.mean():+.5f} ({d[0]:+.5f}, {d[1]:+.5f})")
Xv = np.concatenate([np.asarray(Xn[s:s + 50_000]) for s in range(F, N, 50_000)])          # valid rows, all numerics
fs = np.sort(np.random.default_rng(0).choice(F, 100_000, replace=False)); Xf = np.concatenate([np.asarray(Xn[fs[s:s+20000]]) for s in range(0, len(fs), 20000)])
# lag pairs
fl = [c for c in NUM if 60 <= int(c[7:])]; S = Xf[:, [col[c] for c in fl]].astype(float)
S = np.where(np.isnan(S), np.nanmedian(S, 0), S); sd = S.std(0); keep = sd > 0; fl = [c for c, k in zip(fl, keep) if k]; S = S[:, keep]
R = np.corrcoef(S.T); np.fill_diagonal(R, 0); fid = np.array([int(c[7:]) for c in fl]); cand = []
for i, j in zip(*np.where(np.triu(np.abs(R) > 0.98))):
    a, b = fid[i], fid[j]
    if abs(a - b) >= 10 and not (388 <= min(a, b) <= 412 and abs(a - b) == 28): cand.append((abs(R[i, j]), fl[i], fl[j]))
cand.sort(reverse=True); used = {}; pairs = []
for r, a, b in cand:
    if used.get(a, 0) < 2 and used.get(b, 0) < 2: pairs.append((a, b)); used[a] = used.get(a, 0) + 1; used[b] = used.get(b, 0) + 1
    if len(pairs) >= 40: break
p("auto lag pairs:", len(pairs), pairs[:12])
L = []
for a, b in pairs:
    x1, x2 = Xv[:, col[a]].astype(float), Xv[:, col[b]].astype(float); L += [x1 - x2, x1 / (np.abs(x2) + 1e-6)]
report("lagdiff_auto", np.column_stack(L))
Rt = []
for lo, hi, den in [(87, 98, 86), (100, 105, 99), (155, 167, 154), (168, 180, 167), (181, 188, 180)]:
    d = Xv[:, col[f"feature{den}"]].astype(float)
    Rt += [Xv[:, col[f"feature{i}"]] / (np.abs(d) + 1) for i in range(lo, hi + 1) if f"feature{i}" in col]
report("ratios_arsen", np.column_stack(Rt))
blk = [col[c] for c in NUM if 313 <= int(c[7:]) <= 512]; mu = np.nanmean(Xf[:, blk], 0); sdv = np.nanstd(Xf[:, blk], 0) + 1e-6
Z = (Xv[:, blk] - mu) / sdv
report("rowstats", np.column_stack([np.isnan(Xv).sum(1), np.nanmean(Z, 1), np.nanstd(Z, 1), np.nanmin(Z, 1), np.nanmax(Z, 1)]))
top = ["feature418", "feature419", "feature352", "feature346", "feature410", "feature488"]; NC = []
for i in range(len(top)):
    for j in range(i + 1, len(top)):
        a1, a2 = Xv[:, col[top[i]]].astype(float), Xv[:, col[top[j]]].astype(float); NC += [a1 * a2, a1 / (np.abs(a2) + 1e-6), a1 - a2]
report("numcross_top6", np.column_stack(NC))
json.dump(res, open(f"scratch/nn-research/enc_probe3_{FOLD}.json", "w"), indent=1); p("done")

# rational-denominator recovery on the STRONGEST exact-rational columns (enc_probe_b found 80 such columns)
def denom(v, nmax=256, tol=2e-7):
    out = np.zeros(len(v), np.int32)
    for n in range(1, nmax + 1):
        r = v * n; ok = (out == 0) & (np.abs(r - np.round(r)) < tol * n); out[ok] = n
    return out
rat = ["feature352", "feature351", "feature345", "feature339", "feature357", "feature333", "feature330", "feature348"]
Dn, Kn = [], []
for c in rat:
    x = Xv[:, col[c]].astype(float); ins = (x > 0) & (x < 1)
    d = denom(np.where(ins, x, 0.5)).astype(float); d[~ins] = np.nan; Dn.append(d); Kn.append(np.round(x * d))
Dn, Kn = np.column_stack(Dn), np.column_stack(Kn)
nmax = np.nanmax(np.where(np.isnan(Dn), -1, Dn), 1).astype(float); nmax[nmax < 0] = np.nan
p("denominator coverage (share of valid rows with >=1 recovered n):", float(np.mean(~np.isnan(nmax))), "| median n", float(np.nanmedian(nmax)))
report("rational_top8_n", Dn)
report("rational_top8_n_k", np.column_stack([Dn, Kn]))
report("rational_row_nmax", nmax[:, None])
json.dump(res, open(f"scratch/nn-research/enc_probe3_{FOLD}.json", "w"), indent=1); p("done2")
