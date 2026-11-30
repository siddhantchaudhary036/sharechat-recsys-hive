"""CPU timing bench for ensembling experiments on the 24-leg pool (TS_A_full_24 = B6 22 legs incl. dart + n1bA + n1bB).
Step 1 caches the 24 V2 leg preds + labels to out/blendlab/pool_v2.npz (one-time, via work/timescreen/blends.py loaders).
Step 2 times each blend primitive. Prints timings and one sanity check (equal prob mean V2 vs the build record); no blend
verdicts are printed on purpose (this is the speed bench, not an experiment).
  python work/blendlab/bench.py
"""
import contextlib, io, runpy, time
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A

ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "out/blendlab"; OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "pool_v2.npz"
T = {}
def tick(name, f, n=1):
    t = time.perf_counter(); r = None
    for _ in range(n): r = f()
    T[name] = (time.perf_counter() - t) / n; print(f"{name:48s} {T[name]*1000:10.1f} ms"); return r

if not CACHE.exists():
    t = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(str(ROOT / "work/timescreen/blends.py"))
    V, yv, H = g["V"], g["yv"], g["H"]; legs = list(g["C"]["B6_swap_ourxgb_for_new"])
    for arm, vp in (("A", "A_past_va"), ("B", "B_pastH_va")):
        V[f"n1b{arm}"] = np.load(ROOT / f"out/timescreen/n1b/{vp}.npy").astype(np.float64); legs.append(f"n1b{arm}")
    np.savez(CACHE, P=np.stack([V[l] for l in legs], 1).astype(np.float32), y=yv.astype(np.int8), H=H, legs=np.array(legs))
    print(f"{'first load via blends.py + cache write':48s} {(time.perf_counter()-t)*1000:10.1f} ms")
z = tick("load cached pool (npz)", lambda: np.load(CACHE))
P, y, H, legs = z["P"].astype(np.float64), z["y"].astype(np.int64), int(z["H"]), list(z["legs"])
n, k = P.shape; print(f"pool: {n:,} V2 rows x {k} legs, h1 = {H:,} rows; legs: {', '.join(legs)}")

def fauc(yy, s):                                    # Mann-Whitney AUC with tie-averaged ranks (= sklearn)
    r = rankdata(s); n1 = yy.sum(); return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))
def fauc_noties(yy, s):                             # argsort only; exact when scores have no ties (float64 means)
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = yy.sum(); return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))
eq = P.mean(1)
print(f"sanity: equal prob mean V2 AUC = {A(y, eq):.5f} (build records: 23 legs 0.84186; 24 adds dart)")
print("\n-- single scoring --")
tick("sklearn roc_auc_score, 387k rows", lambda: A(y, eq), 5)
tick("rankdata AUC (exact, ties)", lambda: fauc(y, eq), 5)
tick("argsort AUC (no-ties)", lambda: fauc_noties(y, eq), 5)
blocks = np.array_split(np.arange(n), 8)
tick("full report: V2 + h1 + h2 + 8 blocks (sklearn)", lambda: [A(y, eq), A(y[:H], eq[:H]), A(y[H:], eq[H:])] + [A(y[b], eq[b]) for b in blocks])

print("\n-- fixed-rule transforms (no fitting) --")
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
tick("equal prob mean", lambda: P.mean(1), 5)
L = tick("logit of all 24 legs", lambda: lg(P))
tick("rank-normalised mean (24 rankdata)", lambda: np.mean([rankdata(P[:, j]) for j in range(k)], 0))
tick("z-scored logit mean", lambda: ((L - L.mean(0)) / L.std(0)).mean(1), 5)
tick("power mean p=3", lambda: np.cbrt((P ** 3).mean(1)), 5)

print("\n-- per-leg transforms fit on h1 only (applied to all rows) --")
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
tick("Platt per leg x24 (LR on logit, h1)", lambda: [LogisticRegression(C=1e6).fit(L[:H, j:j+1], y[:H]) for j in range(k)])
tick("isotonic per leg x24 (h1)", lambda: [IsotonicRegression(out_of_bounds="clip").fit(P[:H, j], y[:H]) for j in range(k)])

print("\n-- level-2 models on 24 leg logits (fit h1, predict h2) --")
tick("logistic stacker (L2, 24 feats)", lambda: LogisticRegression(C=1.0, max_iter=500).fit(L[:H], y[:H]).decision_function(L[H:]))
import lightgbm as lgb
tick("LightGBM 300 rounds, 15 leaves, 8 threads", lambda: lgb.train(dict(objective="binary", num_leaves=15, learning_rate=0.05,
     verbose=-1, num_threads=8), lgb.Dataset(L[:H], y[:H]), 300).predict(L[H:]))

print("\n-- robustness loops --")
tick("leave-one-leg-out x24 (mean + sklearn AUC)", lambda: [A(y, (eq * k - P[:, j]) / (k - 1)) for j in range(k)])
rng = np.random.default_rng(0); alt = np.cbrt((P ** 3).mean(1))
def boot(B):
    d = []
    for _ in range(B):
        i = rng.integers(0, n, n); d.append(fauc_noties(y[i], alt[i]) - fauc_noties(y[i], eq[i]))
    return d
tick("paired bootstrap delta, 50 resamples", lambda: boot(50))
print(f"\ntotal timed: {sum(T.values()):.1f} s")
