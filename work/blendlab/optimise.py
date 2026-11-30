"""Weight optimisation on the 24-leg V2 pool (Siddhant 22:45: Caruana / hill-climbing / Optuna / rank averaging allowed).
Honest protocol: every weight set is FIT on V2 h1 (earlier 0-~6 h) and SCORED on V2 h2 (later, forward in time).
Reference = equal prob mean of 24 legs. Report dh2 + h2 blocks (4) + paired bootstrap on h2 (100 resamples).
Also: per-leg time slope inside V2 (relative AUC vs the equal mean by hours after the fit end).
  python work/blendlab/optimise.py  -> work/blendlab/results/optimise.json
"""
import json, time, warnings
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]; RES = ROOT / "work/blendlab/results"
z = np.load(ROOT / "out/blendlab/pool_v2.npz")
P, y, H, legs = z["P"].astype(np.float64), z["y"].astype(np.int64), int(z["H"]), list(z["legs"])
n, k = P.shape; t0 = time.perf_counter(); J = {l: j for j, l in enumerate(legs)}
h1, h2 = slice(0, H), slice(H, n)
R1 = np.column_stack([rankdata(P[h1, j]) / H for j in range(k)])          # h1-only ranks for fitting in rank space
R2 = np.column_stack([rankdata(P[h2, j]) / (n - H) for j in range(k)])    # h2 ranked on its own (as test would be)
R = np.vstack([R1, R2])

def fauc(yy, s):                                                           # argsort AUC (exact without ties)
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = yy.sum(); return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))
eq = P.mean(1); y1, y2 = y[h1], y[h2]

def caruana(M, yy, steps=60, rows=None):
    """forward selection with replacement on matrix M (rows x legs), init = best single; returns weight vector."""
    if rows is not None: M, yy = M[rows], yy[rows]
    cnt = np.zeros(k); j0 = int(np.argmax([fauc(yy, M[:, j]) for j in range(k)])); cnt[j0] = 1; s = M[:, j0].copy()
    best, best_cnt = fauc(yy, s), cnt.copy()
    for t in range(1, steps):
        sc = [fauc(yy, (s + M[:, j]) / (t + 1)) for j in range(k)]; j = int(np.argmax(sc))
        s += M[:, j]; cnt[j] += 1
        if sc[j] > best: best, best_cnt = sc[j], cnt.copy()
    return best_cnt / best_cnt.sum()

def optuna_w(M, yy, trials=300, seed=0):
    import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
    def obj(tr):
        w = np.array([tr.suggest_float(f"w{j}", 0, 1) for j in range(k)]); return fauc(yy, M @ (w / (w.sum() + 1e-12)))
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    st.enqueue_trial({f"w{j}": 1.0 for j in range(k)}); st.optimize(obj, n_trials=trials)
    w = np.array([st.best_params[f"w{j}"] for j in range(k)]); return w / w.sum()

def hill(M, yy, w0, iters=4, grid=(-0.5, -0.25, 0.25, 0.5, 1.0)):
    """coordinate hill-climb on multiplicative weight changes, starting from w0."""
    w = w0.copy(); best = fauc(yy, M @ w)
    for _ in range(iters):
        moved = False
        for j in range(k):
            for g in grid:
                v = w.copy(); v[j] = max(0.0, v[j] * (1 + g) if v[j] > 0 else (0.02 if g > 0 else 0)); v /= v.sum()
                s = fauc(yy, M @ v)
                if s > best + 1e-7: best, w, moved = s, v, True
        if not moved: break
    return w

W = {}   # name -> (space, weights fit on h1)
uni = np.ones(k) / k
def hand(mult, drop=()):
    w = np.array([0.0 if l in drop else mult.get(l, 1.0) for l in legs]); return w / w.sum()
D3 = ("corrected_d5", "corrected_d8", "d3_101_bag")
W["eq_prob (ref)"] = ("prob", uni)
W["eq_rank"] = ("rank", uni)
W["hand: drop3"] = ("prob", hand({}, D3))
W["hand: n1bA x2"] = ("prob", hand({"n1bA": 2}))
W["hand: drop3 + n1bA,n1bB,stablecore x2"] = ("prob", hand({"n1bA": 2, "n1bB": 2, "stablecore": 2}, D3))
print("fitting on h1 ...")
W["caruana prob"] = ("prob", caruana(P[h1], y1)); print(f"  caruana prob {time.perf_counter() - t0:.0f}s")
W["caruana rank"] = ("rank", caruana(R1, y1)); print(f"  caruana rank {time.perf_counter() - t0:.0f}s")
rng = np.random.default_rng(0)
bw = [caruana(P[h1], y1, steps=40, rows=rng.choice(H, int(0.6 * H), replace=False)) for _ in range(5)]
W["caruana prob bagged x5"] = ("prob", np.mean(bw, 0)); print(f"  bagged caruana {time.perf_counter() - t0:.0f}s")
W["optuna TPE prob (300)"] = ("prob", optuna_w(P[h1], y1)); print(f"  optuna {time.perf_counter() - t0:.0f}s")
W["hill-climb prob from eq"] = ("prob", hill(P[h1], y1, uni)); print(f"  hill {time.perf_counter() - t0:.0f}s")
W["50/50 shrink: caruana prob + eq"] = ("prob", 0.5 * W["caruana prob"][1] + 0.5 * uni)
W["50/50 shrink: optuna + eq"] = ("prob", 0.5 * W["optuna TPE prob (300)"][1] + 0.5 * uni)

h2blocks = np.array_split(np.arange(H, n), 4)
bidx = [H + rng.integers(0, n - H, n - H) for _ in range(100)]
out = {"legs": legs, "methods": {}}
print(f"\n{'method (fit h1 -> score h2)':40s} {'dh1(in)':>9s} {'dh2':>9s} {'h2 blk+':>7s} {'boot dh2 95%':>24s} {'P>0':>5s} {'#legs':>5s}")
for nm, (sp, w) in W.items():
    M = P if sp == "prob" else R
    s = M @ w
    d1 = fauc(y1, s[h1]) - fauc(y1, eq[h1]); d2 = A(y2, s[h2]) - A(y2, eq[h2])
    bk = [A(y[b], s[b]) - A(y[b], eq[b]) for b in h2blocks]
    bs = np.array([fauc(y[i], s[i]) - fauc(y[i], eq[i]) for i in bidx]) if nm != "eq_prob (ref)" else np.zeros(1)
    r = dict(space=sp, weights={l: round(float(x), 4) for l, x in zip(legs, w) if x > 0}, d_h1=d1, d_h2=d2,
             h2_blocks=bk, boot_h2=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], p_pos=float((bs > 0).mean()))
    out["methods"][nm] = r
    print(f"{nm:40s} {d1:+.6f} {d2:+.6f} {sum(x > 0 for x in bk):5d}/4 [{r['boot_h2'][0]:+.6f},{r['boot_h2'][1]:+.6f}] {r['p_pos']:5.2f} {int((w > 0).sum()):5d}")
print(f"(scored at {time.perf_counter() - t0:.0f}s)")
for nm in ("caruana prob", "caruana prob bagged x5", "optuna TPE prob (300)", "hill-climb prob from eq"):
    w = out["methods"][nm]["weights"]
    print(f"\n{nm} weights (h1 fit): " + ", ".join(f"{l} {x:.3f}" for l, x in sorted(w.items(), key=lambda t: -t[1])))

# per-leg time slope inside V2: relative AUC (leg - equal mean) per hours-after-cut bucket, slope per 10 h
tms = np.load(ROOT / "out/sid/tr_tms.npy"); S = len(tms) - n; hrs = (tms[S:] - tms[S - 1]) / 3.6e6
edges = [0, 2, 4, 6, 9, 14]; mids = np.array([1, 3, 5, 7.5, 11.5]); bk = [(hrs >= a) & (hrs < b) for a, b in zip(edges[:-1], edges[1:])]
print(f"\nper-leg time profile inside V2 (leg AUC - equal-mean AUC per bucket; hrs max {hrs.max():.1f}); slope per 10 h:")
prof = {}
for l in legs:
    g = np.array([A(y[m], P[m, J[l]]) - A(y[m], eq[m]) for m in bk]); sl = float(np.polyfit(mids, g, 1)[0] * 10)
    prof[l] = dict(gaps=[round(float(x), 5) for x in g], slope_per_10h=sl)
for l, r in sorted(prof.items(), key=lambda t: -t[1]["slope_per_10h"]):
    print(f"  {l:18s} {r['gaps']}  slope/10h {r['slope_per_10h']:+.5f}")
out["time_profile"] = prof
(RES / "optimise.json").write_text(json.dumps(out, indent=1))
print(f"\ntotal {time.perf_counter() - t0:.0f}s -> work/blendlab/results/optimise.json")
