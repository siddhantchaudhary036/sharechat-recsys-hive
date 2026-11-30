"""Ensembling sweep with a 4-fold TIME-BLOCKED cross-fit on V2 (Siddhant 23:45: keep going through techniques; do we need
full refits first?). V2 split into 4 contiguous time blocks; each method is fit on 3 blocks and scored on the held-out
block. Reference in every fold = FINAL23c's equal prob mean (23 full-refit legs). Report mean d over folds + folds > 0.
Pools:
  P0 FINAL23c 23 legs
  P1 P0 + every other full-refit leg (free: no refit needed; tabr2 excluded by Siddhant 17:35)
  P2 P0 + strong legs WITHOUT full refits (would need a refit: TabM-mini k400, k250f54x3, n1c CA, CB)
Methods: equal over pool; hill-climb from equal (prob space) shrunk to equal at lambda .25/.5/.75/1; Caruana 60 at .5/1;
hill in LOGIT space at .5/1. V2 only, no files built.  python work/ensemble/sweep_cv4.py -> work/ensemble/sweep_cv4.json
"""
import json, time, warnings
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score as A
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]; t0 = time.perf_counter()
rec = json.load(open(ROOT / "work/final22/final23c.json")); P0 = rec["legs"]
Z = np.load(ROOT / "out/blendlab/pool_v2.npz", allow_pickle=True)
V = {l: Z["P"][:, i].astype(np.float64) for i, l in enumerate(Z["legs"])}
y = np.load(ROOT / "out/sid/y.npy").astype(np.int64)[1_150_000:]; n = len(y)
def m(pats):
    import glob
    fs = []
    for p in pats: fs += sorted(glob.glob(str(ROOT / p)))
    assert fs, pats; return np.mean([np.load(f).astype(np.float64).ravel() for f in fs], 0)
V["fw54"] = m(["out/tabr/n2/V2/fw54_s0_va.npy", "out/tabr/n2/V2/fw54_s1_va.npy"])
V["A_fw54"] = m(["out/tabr/n2/V2/A_fw54_s*_va.npy"]); V["B_fw54"] = m(["out/tabr/n2/V2/B_fw54_s*_va.npy"])
V["fwbag"] = m(["out/fwbag/fwbag15x530_s*_v2.npy"])
assert abs(A(y, np.mean([V[l] for l in P0], 0)) - rec["v2"]) < 1e-9
# free full-refit legs outside FINAL23c (bagcs is fwbag's plain twin; n1bB was swapped for B_fw54)
V["xgb"] = m(["out/sid/blend_preds/results__CV__1771ead8__V2_va.npy"]); V["n1"] = m(["out/registry/n1_xgb/v2/n1_va.npy"])
V["fwbag2x530"] = m(["out/fwbag/fwbag2x530_s*_v2.npy"]); V["dcn"] = m(["out/blend/dcn_V2_it6fix_bag.npy"])
FREE = ["corrected_d5", "corrected_d8", "d3_101_bag", "n1bB", "bagcs", "xgb", "n1", "fwbag2x530", "dcn"]
# strong legs that would need a full refit
V["mini_k400"] = m(["out/nn_mini/k400/predictions/mini_k400_s*[0-9]_valid.npy"])
V["mini_k250f54x3"] = m(["out/nn_mini/k250f54x3/predictions/mini_k250f54x3_s*[0-9]_valid.npy"])
V["CA"] = m(["out/n1c/V2/CA_s*_va.npy"]); V["CB"] = m(["out/n1c/V2/CB_s*_va.npy"])
NEED = ["mini_k400", "mini_k250f54x3", "CA", "CB"]
POOLS = {"P0_final23c": P0, "P1_+free_fullrefit": P0 + FREE, "P2_+need_refit": P0 + NEED}
for l in set(sum(POOLS.values(), [])): assert len(V[l]) == n, l
folds = np.array_split(np.arange(n), 4)
eq0 = np.mean([V[l] for l in P0], 0)

def fauc(yy, s):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = yy.sum(); return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))
def hill(M, yy, w0, iters=4, grid=(-0.5, -0.25, 0.25, 0.5, 1.0)):
    k = M.shape[1]; w = w0.copy(); best = fauc(yy, M @ w)
    for _ in range(iters):
        moved = False
        for j in range(k):
            for g in grid:
                v = w.copy(); v[j] = max(0.0, v[j] * (1 + g) if v[j] > 0 else (0.02 if g > 0 else 0)); v /= v.sum()
                s = fauc(yy, M @ v)
                if s > best + 1e-7: best, w, moved = s, v, True
        if not moved: break
    return w
def caruana(M, yy, steps=60):
    k = M.shape[1]; cnt = np.zeros(k); j0 = int(np.argmax([fauc(yy, M[:, j]) for j in range(k)])); cnt[j0] = 1; s = M[:, j0].copy()
    best, bc = fauc(yy, s), cnt.copy()
    for t in range(1, steps):
        sc = [fauc(yy, (s + M[:, j]) / (t + 1)) for j in range(k)]; j = int(np.argmax(sc)); s += M[:, j]; cnt[j] += 1
        if sc[j] > best: best, bc = sc[j], cnt.copy()
    return bc / bc.sum()
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))

def task(pool, f, base):
    legs = POOLS[pool]; M = np.column_stack([V[l] for l in legs]); L = lg(M) if base == "logit" else M
    tr = np.concatenate([folds[g] for g in range(4) if g != f]); k = len(legs); uni = np.ones(k) / k
    w = hill(L[tr], y[tr], uni) if base in ("hill", "logit") else caruana(M[tr], y[tr])
    return pool, f, base, w

jobs = [(p, f, b) for p in POOLS for f in range(4) for b in ("hill", "caruana", "logit")]
print(f"{len(jobs)} fits on 8 cores ...", flush=True)
R = Parallel(n_jobs=8, verbose=0)(delayed(task)(*j) for j in jobs)
print(f"fits done {time.perf_counter() - t0:.0f}s", flush=True)
W = {(p, f, b): w for p, f, b, w in R}
LAM = {"hill": (0.25, 0.5, 0.75, 1.0), "caruana": (0.5, 1.0), "logit": (0.5, 1.0)}
out = {"pools": POOLS, "methods": {}}
print(f"\n{'pool':20s} {'method':16s} {'mean d':>9s} {'per fold d (x1e-6)':>34s} {'+':>3s}  {'legs>0.03':>9s}")
for p, legs in POOLS.items():
    M = np.column_stack([V[l] for l in legs]); L = lg(M); k = len(legs); uni = np.ones(k) / k
    rows = [("equal", None, None)] + [(b, lam, b) for b in LAM for lam in LAM[b]]
    for name, lam, b in rows:
        ds, wl = [], []
        for f in range(4):
            te = folds[f]
            w = uni if b is None else lam * W[(p, f, b)] + (1 - lam) * uni; wl.append(w)
            s = (L if b == "logit" else M)[te] @ w
            ds.append(A(y[te], s) - A(y[te], eq0[te]))
        wm = np.mean(wl, 0); key = f"{name}" + (f" l={lam}" if lam else "")
        out["methods"][f"{p} | {key}"] = dict(mean_d=float(np.mean(ds)), fold_d=[float(x) for x in ds], pos=int(sum(x > 0 for x in ds)),
                                              w_mean={l: round(float(x), 4) for l, x in zip(legs, wm)})
        big = ", ".join(f"{l} {x:.2f}" for l, x in sorted(zip(legs, wm), key=lambda t: -t[1])[:5])
        print(f"{p:20s} {key:16s} {np.mean(ds):+.6f} {' '.join(f'{x * 1e6:+7.1f}' for x in ds):>34s} {sum(x > 0 for x in ds):3d}  {big}")
(ROOT / "work/ensemble/sweep_cv4.json").write_text(json.dumps(out, indent=1))
print(f"\ntotal {time.perf_counter() - t0:.0f}s -> work/ensemble/sweep_cv4.json")
