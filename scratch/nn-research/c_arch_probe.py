# Architecture-angle probe (read-only): does NN v0 leave (a) author-regime calibration signal or
# (b) learned-weighted-dot (Hadamard / GMF) signal on the two strongest user x video pairs on the table?
# Stacker = logistic regression with logit(NN) as a feature, fit on the first (earlier) half of each fold's
# validation window, scored on the second half. Gains here are hints about what the NN leaves unused, not CV results.
import sys, gc, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0] if "/" in __file__ else ".")
from common import *
from sklearn.linear_model import LogisticRegression


def colm(c):
    return np.load(f"{CACHE}/{c}.npy", mmap_mode="r")


Y = y()
author = col("feature23")
u30, v46, u32, v43 = colm("feature30"), colm("feature46"), colm("feature32"), colm("feature43")
f37, f53, f39, f50 = [np.nan_to_num(col(c)) for c in ("feature37", "feature53", "feature39", "feature50")]
RNG = np.random.default_rng(0)


def lr_auc(build, A, yA, B, yB, C=1.0, nfit=250_000):
    """build(idx) -> float32 design matrix for validation positions idx. LR fit on <= nfit rows of A, scored on all of B."""
    if len(A) > nfit:
        j = np.sort(RNG.choice(len(A), nfit, replace=False)); A, yA = A[j], yA[j]
    XA = build(A); mu, sd = XA.mean(0), XA.std(0) + 1e-6
    m = LogisticRegression(C=C, max_iter=1000); m.fit((XA - mu) / sd, yA); del XA; gc.collect()
    sc = np.concatenate([m.decision_function((build(B[q:q + 60_000]) - mu) / sd) for q in range(0, len(B), 60_000)])
    return auc(yB, sc)


for f in ["K1", "V1", "K3"]:
    F = FOLDS[f]; va = np.arange(F, N); yv = Y[va]; pn = nn(f); ln = logit(pn).astype(np.float32)
    h = len(va) // 2; A, B = np.arange(h), np.arange(h, len(va)); yA, yB = yv[A], yv[B]
    top = np.bincount(author[:F][author[:F] >= 0]).argmax(); it = (author[va] == top).astype(np.float32)
    hA = np.asarray(u30[F:]) * np.asarray(v46[F:]); hB = np.asarray(u32[F:]) * np.asarray(v43[F:])
    d1, d2 = hA.sum(1), hB.sum(1)
    l1, l2 = d1 + f37[va] + f53[va], d2 + f39[va] + f50[va]
    base = auc(yB, pn[B])
    print(f"\n===== {f}: half B n={len(B)}  NN(B) {base:.5f}   topshare {it.mean():.3f}", flush=True)

    def rep(k, v):
        print(f"  {k:<48} {v:.5f}  {v - base:+.5f}", flush=True)

    rep("regime: nn + isTop + nn*isTop", lr_auc(lambda i: np.c_[ln[i], it[i], ln[i] * it[i]], A, yA, B, yB))
    rep("ctrl: nn + dots(30,46)(32,43) + latents", lr_auc(lambda i: np.c_[ln[i], d1[i], d2[i], l1[i], l2[i]], A, yA, B, yB))
    rep("GMF: nn + had(30,46)[32] + had(32,43)[32]", lr_auc(lambda i: np.c_[ln[i], hA[i], hB[i]], A, yA, B, yB))
    rep("GMF x regime: + isTop, nn*isTop, had*isTop", lr_auc(
        lambda i: np.c_[ln[i], it[i], ln[i] * it[i], hA[i], hB[i], hA[i] * it[i, None], hB[i] * it[i, None]],
        A, yA, B, yB, nfit=120_000))
    pB, yb, tb = pn[B], yB, it[B]
    for name, m in [("top", tb > 0), ("rest", tb == 0)]:
        print(f"  AUC within {name:<5} {auc(yb[m], pB[m]):.5f}  pos% {100 * yb[m].mean():.2f}  mean p {pB[m].mean():.4f}")
    pos_t, neg_r = pB[(tb > 0) & (yb > 0)], pB[(tb == 0) & (yb == 0)]
    pos_r, neg_t = pB[(tb == 0) & (yb > 0)], pB[(tb > 0) & (yb == 0)]

    def pair_auc(p, n):
        a, b = RNG.choice(p, 400_000), RNG.choice(n, 400_000); return float((a > b).mean() + 0.5 * (a == b).mean())
    print(f"  cross pairs AUC: pos_top vs neg_rest {pair_auc(pos_t, neg_r):.4f} | pos_rest vs neg_top {pair_auc(pos_r, neg_t):.4f}", flush=True)
    del hA, hB; gc.collect()
