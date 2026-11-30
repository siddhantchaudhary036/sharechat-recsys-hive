"""Every remaining ensembling TYPE on the 24-leg V2 pool, same honest protocol as optimise.py:
fit on V2 h1 (earlier hours), score on V2 h2 (later hours); reference = equal prob mean; paired bootstrap on h2.
Types: hierarchical/family blends, stackers (LR, LightGBM), pairwise-AUC linear (RankNet-style), time-based blends
(time-tilted weights, recency-weighted fits, stacker with an hours feature, latest-block fits).
  python work/blendlab/ens_types.py  -> work/blendlab/results/ens_types.json
"""
import json, time, warnings
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score as A
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]; RES = ROOT / "work/blendlab/results"
z = np.load(ROOT / "out/blendlab/pool_v2.npz")
P, y, H, legs = z["P"].astype(np.float64), z["y"].astype(np.int64), int(z["H"]), list(z["legs"])
n, k = P.shape; t0 = time.perf_counter(); J = {l: j for j, l in enumerate(legs)}
h1, h2 = np.arange(H), np.arange(H, n); y1, y2 = y[h1], y[h2]
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
L = lg(P); eq = P.mean(1)
tms = np.load(ROOT / "out/sid/tr_tms.npy"); S = len(tms) - n; hrs = (tms[S:] - tms[S - 1]) / 3.6e6
te = np.load(ROOT / "out/sid/te_tms.npy"); th = (te - tms[-1]) / 3.6e6
print(f"V2 hours after fit end: h1 {hrs[h1].min():.1f}-{hrs[h1].max():.1f}, h2 {hrs[h2].min():.1f}-{hrs[h2].max():.1f} | "
      f"TEST hours after train end: p10 {np.percentile(th,10):.1f} median {np.median(th):.1f} p90 {np.percentile(th,90):.1f} max {th.max():.1f}")

def fauc(yy, s):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = yy.sum(); return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))

FAM = {"xgb_new": ["drift_pruned", "bagcs", "negds", "stablecore", "dart"], "xgb_n1b": ["n1bA", "n1bB"],
       "xgb_arsen": ["d3_101_bag", "corrected_d5", "corrected_d8"], "lgb": ["lgb31ord"], "cat": ["cb", "corrected_cat_bag"],
       "tabm": ["nn", "tabm_ple", "tabm_ple32", "tabm_rawple", "tabm_raw42", "tabm_raw48", "mini101_bag", "miniraw101_bag", "minitop250_bag"],
       "tf": ["tf"], "mlp": ["realmlp"]}
assert sorted(sum(FAM.values(), [])) == sorted(legs)
F = {f: P[:, [J[l] for l in ls]].mean(1) for f, ls in FAM.items()}; fams = list(FAM)
FM = np.column_stack([F[f] for f in fams])
GB = ["xgb_new", "xgb_n1b", "xgb_arsen", "lgb", "cat"]; NN = ["tabm", "tf", "mlp"]

def caruana(M, yy, steps=40, init=None, wrow=None):
    kk = M.shape[1]; cnt = np.zeros(kk)
    sc0 = [fauc(yy, M[:, j]) for j in range(kk)]; j0 = int(np.argmax(sc0)); cnt[j0] = 1; s = M[:, j0].copy()
    best, bc = sc0[j0], cnt.copy()
    for t in range(1, steps):
        sc = [fauc(yy, (s + M[:, j]) / (t + 1)) for j in range(kk)]; j = int(np.argmax(sc)); s += M[:, j]; cnt[j] += 1
        if sc[j] > best: best, bc = sc[j], cnt.copy()
    return bc / bc.sum()

SC = {}   # name -> score vector over all V2 rows (only h2 part is judged; h1 part only for the in-sample column)
SC["eq_prob (ref)"] = eq
# --- hierarchical / family
SC["family-equal (8 families, 1 vote each)"] = FM.mean(1)
SC["GBDT 50 / NN 50 (families equal inside)"] = 0.5 * np.mean([F[f] for f in GB], 0) + 0.5 * np.mean([F[f] for f in NN], 0)
w = caruana(FM[h1], y1); SC["Caruana over 8 family means"] = FM @ w; FW = dict(zip(fams, np.round(w, 3)))
print(f"family caruana {time.perf_counter() - t0:.0f}s  weights {FW}")
# --- stackers on 24 logits (fit h1)
for C in (1.0, 0.01):
    m = LogisticRegression(C=C, max_iter=2000).fit(L[h1], y1); SC[f"LR stacker on logits C={C}"] = m.decision_function(L)
prm = dict(objective="binary", num_leaves=7, learning_rate=0.03, min_data_in_leaf=2000, feature_fraction=0.8, verbose=-1, num_threads=4, seed=0)
SC["LightGBM stacker (logits, 300 r)"] = lgb.train(prm, lgb.Dataset(L[h1], y1), 300).predict(L, raw_score=True)
print(f"stackers {time.perf_counter() - t0:.0f}s")
# --- pairwise AUC-direct linear (RankNet on pos-neg logit differences)
rng = np.random.default_rng(0); pos, neg = h1[y1 == 1], h1[y1 == 0]
pi, ni = rng.choice(pos, 400_000), rng.choice(neg, 400_000); Dx = L[pi] - L[ni]
X2 = np.vstack([Dx, -Dx]); Y2 = np.r_[np.ones(len(Dx)), np.zeros(len(Dx))]
wr = LogisticRegression(C=0.1, fit_intercept=False, max_iter=2000).fit(X2, Y2).coef_[0]; SC["pairwise-AUC linear (RankNet, logits)"] = L @ wr
print(f"pairwise {time.perf_counter() - t0:.0f}s")
# --- time-based
# (a) time tilt: leg slope vs the equal mean estimated INSIDE h1 only; weight_j(h) = exp(g * z_j * h / 10)
eb = [0, 1.5, 3, 4.5, hrs[h1].max() + 1e-9]; bk = [(hrs[h1] >= a) & (hrs[h1] < b) for a, b in zip(eb[:-1], eb[1:])]
mids = np.array([np.mean(hrs[h1][m]) for m in bk])
sl = np.array([np.polyfit(mids, [A(y1[m], P[h1][m, j]) - A(y1[m], eq[h1][m]) for m in bk], 1)[0] for j in range(k)])
zs = sl / np.mean(np.abs(sl))
for g in (0.25, 0.5, 1.0):
    Wt = np.exp(g * np.outer(hrs / 10, zs)); SC[f"time-tilt weights g={g} (slopes from h1)"] = (P * Wt).sum(1) / Wt.sum(1)
# (b) static strength tilt with the SAME z (control: is it time or strength?)  weight_j = exp(g * z_j * mean_h2_hours / 10)
Wst = np.exp(0.5 * zs * np.mean(hrs[h2]) / 10); SC["static tilt, same z, g=0.5 (control)"] = P @ (Wst / Wst.sum())
# (c) recency: Caruana fit on the LATEST half of h1 vs on all of h1
late = h1[hrs[h1] >= np.median(hrs[h1])]
SC["Caruana fit on all h1 (24 legs, 40 steps)"] = P @ caruana(P[h1], y1)
SC["Caruana fit on latest half of h1 only"] = P @ caruana(P[late], y[late])
print(f"recency caruana {time.perf_counter() - t0:.0f}s")
# (d) LightGBM stacker with hours-after-cut as a feature (time-conditional weighting)
SC["LightGBM stacker (logits + hours)"] = lgb.train(prm, lgb.Dataset(np.column_stack([L[h1], hrs[h1]]), y1), 300).predict(np.column_stack([L, hrs]), raw_score=True)
# (e) LR stacker with leg x hours interactions (linear time-varying weights)
XI = np.column_stack([L, L * (hrs[:, None] / 10)]); SC["LR stacker logits + logits*hours"] = LogisticRegression(C=0.01, max_iter=3000).fit(XI[h1], y1).decision_function(XI)
print(f"time stackers {time.perf_counter() - t0:.0f}s")

# score everything on h2 (+ the latest quarter of V2 = most test-like)
q4 = np.arange(n - (n - H) // 2, n)
h2b = np.array_split(h2, 4); bidx = [H + rng.integers(0, n - H, n - H) for _ in range(100)]
out = {"test_hours": dict(p10=float(np.percentile(th, 10)), median=float(np.median(th)), p90=float(np.percentile(th, 90))),
       "family_caruana_w": {k_: float(v) for k_, v in FW.items()}, "h1_slopes": dict(zip(legs, map(float, sl))), "methods": {}}
print(f"\n{'type (fit h1 -> score h2)':44s} {'dh1(in)':>9s} {'dh2':>9s} {'dQ4':>9s} {'blk+':>5s} {'boot dh2 95%':>24s} {'P>0':>5s}")
for nm, s in SC.items():
    d1 = fauc(y1, s[h1]) - fauc(y1, eq[h1]); d2 = A(y2, s[h2]) - A(y2, eq[h2]); d4 = A(y[q4], s[q4]) - A(y[q4], eq[q4])
    bk4 = [A(y[b], s[b]) - A(y[b], eq[b]) for b in h2b]
    bs = np.array([fauc(y[i], s[i]) - fauc(y[i], eq[i]) for i in bidx]) if "ref" not in nm else np.zeros(1)
    out["methods"][nm] = dict(d_h1=d1, d_h2=d2, d_q4=d4, h2_blocks=bk4, boot=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], p_pos=float((bs > 0).mean()))
    print(f"{nm:44s} {d1:+.6f} {d2:+.6f} {d4:+.6f} {sum(x > 0 for x in bk4):3d}/4 [{np.percentile(bs, 2.5):+.6f},{np.percentile(bs, 97.5):+.6f}] {(bs > 0).mean():5.2f}")
print("\nh1 slopes per 10 h (leg - eq):", ", ".join(f"{l} {v*10:+.5f}" for l, v in sorted(zip(legs, sl), key=lambda t: -t[1])))
(RES / "ens_types.json").write_text(json.dumps(out, indent=1))
print(f"\ntotal {time.perf_counter() - t0:.0f}s -> work/blendlab/results/ens_types.json")
