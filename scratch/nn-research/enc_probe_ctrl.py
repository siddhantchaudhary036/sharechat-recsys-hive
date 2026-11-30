# Positive control for the residual probe: sid's XGB `base` OOF on the same valid rows is known to add ~+0.0005 in a
# 0.8/0.2 probability blend with NN v0. If the probe reports a similar delta for it, the probe is sensitive enough that
# the ~0 / negative deltas of the encoding candidates mean "no residual signal", not "probe too blunt".
import sys, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
FOLD = sys.argv[1] if len(sys.argv) > 1 else "K3"; F = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000}[FOLD]
y = np.load("out/sid/y.npy").astype(float); yv = y[F:]; half = len(yv) // 2
pn = np.load(f"out/nn/W1/v0__{FOLD}_va.npy").astype(float); px = np.load(f"out/nn/xgb_ref/43ac4112__{FOLD}_va.npy").astype(float)[:len(yv)]
L = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6) / np.clip(1 - q, 1e-6, 1))
P = dict(num_leaves=15, learning_rate=0.08, min_data_in_leaf=500, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
         verbose=-1, objective="binary", seed=0, num_threads=4)
def probe(X):
    return np.array([roc_auc_score(yv[b], lgb.train(P, lgb.Dataset(X[a], yv[a]), 150).predict(X[b]))
                     for a, b in [(slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))]])
b = probe(L(pn)[:, None]); d = probe(np.column_stack([L(pn), L(px)])) - b
fixed = [roc_auc_score(yv[s], (0.8 * pn + 0.2 * px)[s]) - roc_auc_score(yv[s], pn[s]) for s in (slice(half, None), slice(0, half))]
print(FOLD, "probe delta for XGB-base OOF:", np.round(d, 5), "mean", round(d.mean(), 5), "| fixed 0.8/0.2 blend delta:", np.round(fixed, 5))
