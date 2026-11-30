"""Blend-method sweep on the 24-leg V2 pool (out/blendlab/pool_v2.npz from bench.py). CPU, no files built.
Reference = equal probability mean of the 24 legs (the final-file rule). Methods:
  1. per-leg Platt calibration (fit on one V2 half), then prob mean        -> cross-fit: fit h1 score h2, fit h2 score h1
  1b. per-leg isotonic calibration, then prob mean                         -> same cross-fit
  2. z-scored logit mean (label-free; each leg's logit standardised over the scored rows)
  3. leave-one-leg-out table: drop each leg from the equal mean (8-block sign count + block SE)
  4. paired bootstrap CIs (100 resamples, same draws for every method) on each method's delta
  python work/blendlab/sweep.py   -> work/blendlab/results/sweep.json
"""
import json, time
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score as A

ROOT = Path(__file__).resolve().parents[2]; RES = ROOT / "work/blendlab/results"; RES.mkdir(parents=True, exist_ok=True)
z = np.load(ROOT / "out/blendlab/pool_v2.npz")
P, y, H, legs = z["P"].astype(np.float64), z["y"].astype(np.int64), int(z["H"]), list(z["legs"])
n, k = P.shape; t0 = time.perf_counter()
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
sg = lambda x: 1 / (1 + np.exp(-x))
L = lg(P); eq = P.mean(1)
h1, h2 = np.arange(H), np.arange(H, n)
blocks = np.array_split(np.arange(n), 8)            # blocks 1-4 = h1, 5-8 = h2 (H = n/2)

def fauc(yy, s):
    r = rankdata(s); n1 = yy.sum(); return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))

def calib(kind, fit, score):
    """per-leg monotone map fit on rows `fit`, applied to rows `score`; returns prob mean on `score`."""
    out = np.zeros(len(score))
    for j in range(k):
        if kind == "platt":
            m = LogisticRegression(C=1e6, max_iter=1000).fit(L[fit, j:j + 1], y[fit]); out += sg(m.decision_function(L[score, j:j + 1]))
        else:
            m = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1 - 1e-6).fit(L[fit, j], y[fit]); out += m.predict(L[score, j])
    return out / k

def zlogit(rows):
    Z = L[rows]; return ((Z - Z.mean(0)) / Z.std(0)).mean(1)

# scores for every method on every V2 row (calibration cross-fit: each half scored by maps fit on the other half)
S = {"ref_eq_prob": eq}
for kind in ("platt", "iso"):
    s = np.empty(n); s[h2] = calib(kind, h1, h2); s[h1] = calib(kind, h2, h1); S[f"{kind}_then_prob_mean"] = s
s = np.empty(n); s[h1] = zlogit(h1); s[h2] = zlogit(h2); S["zlogit_mean_per_half"] = s     # stats from the scored half only
S["zlogit_mean_allV2"] = zlogit(np.arange(n))
S["plain_logit_mean"] = L.mean(1)                                                              # control (aggrule: -0.00004)
print(f"methods built in {time.perf_counter() - t0:.1f} s")

rng = np.random.default_rng(0); B = 100
idx = {"h1": [rng.integers(0, H, H) for _ in range(B)], "h2": [H + rng.integers(0, n - H, n - H) for _ in range(B)]}
out = {"legs": legs, "n_rows": n, "H": H, "bootstrap_B": B, "methods": {}}
print(f"\n{'method':24s} {'V2':>8s} {'dV2':>9s} {'dh1':>9s} {'dh2':>9s} {'blk+':>5s} {'boot dh2 [2.5,97.5]%':>24s} {'P(dh2>0)':>8s}")
for nm, s in S.items():
    bd = [A(y[b], s[b]) - A(y[b], eq[b]) for b in blocks]
    r = dict(v2=A(y, s), d_v2=A(y, s) - A(y, eq), d_h1=A(y[h1], s[h1]) - A(y[h1], eq[h1]),
             d_h2=A(y[h2], s[h2]) - A(y[h2], eq[h2]), blocks=bd, blocks_pos=int(sum(x > 0 for x in bd)))
    if nm != "ref_eq_prob":
        bs = np.array([fauc(y[i], s[i]) - fauc(y[i], eq[i]) for i in idx["h2"]])
        r["boot_h2"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]; r["p_pos_h2"] = float((bs > 0).mean())
        ci = f"[{r['boot_h2'][0]:+.6f},{r['boot_h2'][1]:+.6f}]"
    else: ci, r["p_pos_h2"] = "", float("nan")
    out["methods"][nm] = r
    print(f"{nm:24s} {r['v2']:.5f} {r['d_v2']:+.6f} {r['d_h1']:+.6f} {r['d_h2']:+.6f} {r['blocks_pos']:3d}/8 {ci:>24s} {r['p_pos_h2']:8.2f}")
print(f"(methods done at {time.perf_counter() - t0:.0f} s)")

# 3. leave-one-leg-out from the equal mean: delta = AUC(mean without leg j) - AUC(all 24); > 0 means the leg drags
print(f"\nleave-one-leg-out (drop leg -> delta vs 24-leg mean; > 0 = mean is better WITHOUT it)")
print(f"{'leg':20s} {'solo V2':>8s} {'dV2':>9s} {'dh1':>9s} {'dh2':>9s} {'blk+':>5s} {'blockSE':>8s} {'corr':>6s}")
loo = {}
for j, l in enumerate(legs):
    s = (eq * k - P[:, j]) / (k - 1)
    bd = np.array([A(y[b], s[b]) - A(y[b], eq[b]) for b in blocks])
    loo[l] = dict(solo=A(y, P[:, j]), d_v2=A(y, s) - A(y, eq), d_h1=A(y[h1], s[h1]) - A(y[h1], eq[h1]),
                  d_h2=A(y[h2], s[h2]) - A(y[h2], eq[h2]), blocks_pos=int((bd > 0).sum()), block_se=float(bd.std(ddof=1) / np.sqrt(8)),
                  logit_corr_vs_rest=float(np.corrcoef(L[:, j], np.delete(L, j, 1).mean(1))[0, 1]))
for l, r in sorted(loo.items(), key=lambda t: -t[1]["d_v2"]):
    print(f"{l:20s} {r['solo']:.5f} {r['d_v2']:+.6f} {r['d_h1']:+.6f} {r['d_h2']:+.6f} {r['blocks_pos']:3d}/8 {r['block_se']:.6f} {r['logit_corr_vs_rest']:.3f}")
out["loo"] = loo
(RES / "sweep.json").write_text(json.dumps(out, indent=1))
print(f"\ntotal {time.perf_counter() - t0:.0f} s -> work/blendlab/results/sweep.json")
