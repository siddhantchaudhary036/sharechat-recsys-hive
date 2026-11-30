# Shared loaders for the NN-vs-XGB diagnosis (read-only on out/ and the column cache).
import os, numpy as np
from sklearn.metrics import roc_auc_score

ROOT = "~/Downloads/ML-Competitions/sharechat-recsys"
CACHE = os.environ.get("NNR_CACHE", "~/AppData/Local/Temp/claude/2c0bab2c5c7942e7/932ab396-3f18-4168-83db-e73de4d400cc/scratchpad/cols")
FOLDS = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000, "V2": 1_150_000}
N = 1_537_638


def y():
    return np.load(f"{ROOT}/out/nn/y.npy").astype(np.float32)


def nn(f):
    return np.load(f"{ROOT}/out/nn/W1/v0__{f}_va.npy").astype(np.float64)


def xgb(f):
    return np.load(f"{ROOT}/out/nn/xgb_ref/43ac4112__{f}_va.npy").astype(np.float64)


def col(c):
    return np.load(f"{CACHE}/{c}.npy")


def auc(yy, p):
    if len(yy) < 50 or yy.min() == yy.max():
        return float("nan")
    return float(roc_auc_score(yy, p))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_counts(codes, F):
    """count of each code in fit rows [0,F) mapped to every row; null code (-1) -> -1."""
    c = codes.astype(np.int64); K = c.max() + 2
    cnt = np.bincount(c[:F][c[:F] >= 0], minlength=K)
    out = np.where(c >= 0, cnt[np.clip(c, 0, K - 1)], -1)
    return out


def fit_te(codes, yy, F, m=200.0):
    c = codes.astype(np.int64); K = c.max() + 2
    ok = c[:F] >= 0
    n = np.bincount(c[:F][ok], minlength=K).astype(np.float64)
    s = np.bincount(c[:F][ok], weights=yy[:F][ok], minlength=K)
    prior = yy[:F].mean()
    te = (s + prior * m) / (n + m)
    return np.where(c >= 0, te[np.clip(c, 0, K - 1)], prior)
