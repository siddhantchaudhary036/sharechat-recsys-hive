# Read-only analysis of W1 NN v0 fold predictions (2-seed avg) - what does more/more-recent fit data buy, and does AUC decay with horizon?
# Inputs: out/nn/W1/v0__{K1,V1,K3}_va.npy (valid rows [F,N)), out/nn/y.npy, out/sid/tr_tms.npy (ms timestamps). No training.
import numpy as np
from sklearn.metrics import roc_auc_score as auc
R = "~/Downloads/ML-Competitions/sharechat-recsys/out"
y = np.load(f"{R}/nn/y.npy").astype(np.float32); N = len(y)
tms = np.load(f"{R}/sid/tr_tms.npy").astype(np.float64)
F = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000}
P = {k: np.load(f"{R}/nn/W1/v0__{k}_va.npy") for k in F}
X = {k: np.load(f"{R}/nn/xgb_ref/43ac4112__{k}_va.npy")[: N - F[k]] for k in F}
full = {}
for k, f in F.items():
    a = np.full(N, np.nan, np.float32); a[f:] = P[k]; full[k] = a
print("N", N, "time span h", (tms[-1] - tms[0]) / 3.6e6)
for k, f in F.items():
    print(k, "fit end h", (tms[f - 1] - tms[0]) / 3.6e6)
# 1) same rows, different fit windows
for lo, keys in [(1_000_000, ["K1", "V1", "K3"]), (800_000, ["K1", "V1"])]:
    sl = slice(lo, N); yy = y[sl]
    print(f"\nrows [{lo},{N}) n={N-lo}")
    for k in keys:
        print(f"  {k} model AUC {auc(yy, full[k][sl]):.5f}")
    m = np.mean([full[k][sl] for k in keys], 0); print(f"  mean of {keys} AUC {auc(yy, m):.5f}")
    if len(keys) == 3:
        m2 = np.mean([full[k][sl] for k in ["V1", "K3"]], 0); print(f"  mean V1+K3 AUC {auc(yy, m2):.5f}")
        lg = lambda p: np.log(p / (1 - p))
        m3 = 1 / (1 + np.exp(-np.mean([lg(full[k][sl]) for k in keys], 0))); print(f"  logit-mean all AUC {auc(yy, m3):.5f}")
    print("  corr K-models:", {f"{a}-{b}": round(float(np.corrcoef(full[a][sl], full[b][sl])[0, 1]), 4) for i, a in enumerate(keys) for b in keys[i+1:]})
# 2) horizon decay: AUC by 6h bucket of hours since fit end, per fold (NN and XGB)
print("\nAUC by hours since fit end (6h buckets): NN / XGB / n")
for k, f in F.items():
    h = (tms[f:] - tms[f - 1]) / 3.6e6; yy = y[f:]
    out = []
    for b0 in range(0, int(h.max()) + 1, 6):
        m = (h >= b0) & (h < b0 + 6)
        if m.sum() > 20000 and yy[m].sum() > 200:
            out.append(f"{b0:>2}-{b0+6:<2}h {auc(yy[m], P[k][m]):.4f}/{auc(yy[m], X[k][m]):.4f}/{m.sum()//1000}k pos{yy[m].mean():.3f}")
    print(k); [print("   ", o) for o in out]
# 3) same calendar rows, model age: for rows in [1.0M, N), bucket by absolute time, compare K1 vs K3 per bucket
print("\nper absolute 6h bucket on rows>=1.0M: K1 / V1 / K3 NN AUC")
lo = 1_000_000; h = (tms[lo:] - tms[lo]) / 3.6e6; yy = y[lo:]
for b0 in range(0, int(h.max()) + 1, 6):
    m = (h >= b0) & (h < b0 + 6)
    if m.sum() > 20000:
        print(f"   +{b0:>2}h n={m.sum()//1000}k", " / ".join(f"{auc(yy[m], full[k][lo:][m]):.4f}" for k in ["K1", "V1", "K3"]))
# 4) "fold-average instead of refit" analog on rows >= 1.0M (low-memory: slice the per-fold arrays)
del full, X; import gc; gc.collect()
Q = {k: P[k][1_000_000 - F[k]:] for k in F}; yy = y[1_000_000:]
print("rows>=1.0M: mean(K1,V1) %.5f vs K3 %.5f; 0.5*K3+0.25*(K1+V1) %.5f" % (
    auc(yy, (Q["K1"] + Q["V1"]) / 2), auc(yy, Q["K3"]), auc(yy, 0.5 * Q["K3"] + 0.25 * (Q["K1"] + Q["V1"]))))
# Output (2026-11-23): mean(K1,V1) 0.83912 vs K3 0.83925; 0.5*K3+0.25*(K1+V1) 0.83942
