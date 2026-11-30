"""Free CPU probe (tabr research, 25 Nov): retrieval AFTER the blend = kNN correction of the final blend's errors.

Bank = V2 half 1 rows [1.15M, 1,343,819) (train rows, labels known) with residual r = y - p_blend, p_blend = the
full legs.json pool Caruana-weighted on half 1 (same weights as v2arm_check). Queries = V2 half 2 [1,343,819, N),
strictly later in time, like test vs train. Corrected logit = z_blend + lam * mean_k(r) / (p(1-p) + eps)?  No:
plain logit shift z + lam * mean_k(r) (lam picked on half 1 by self-excluded leave-one-out, then frozen).
Spaces: user-emb PCA32, video-emb PCA32, both concatenated (cosine). Train-only artifacts; row-independent at test.
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
SPEC = json.loads((ROOT / "work/merge/legs.json").read_text())
S, CUT = 1_150_000, 1_343_819; M = CUT - S
y = np.load(ROOT / "out/sid/y.npy").astype(np.float64); yv = y[S:]; ya, yb = yv[:M], yv[M:]
torch.set_num_threads(8)


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def caruana(preds, yy, steps=60):
    b = max(preds, key=lambda l: roc_auc_score(yy, preds[l])); cur = preds[b].copy(); k = 1; hist = []
    for _ in range(steps):
        cand = {l: roc_auc_score(yy, (cur * k + preds[l]) / (k + 1)) for l in preds}
        l = max(cand, key=cand.get); cur = (cur * k + preds[l]) / (k + 1); k += 1; hist.append((l, cand[l]))
    run = {l: 0 for l in preds}; run[b] = 1; best, bc = roc_auc_score(yy, preds[b]), dict(run)
    for l, a in hist:
        run[l] += 1
        if a > best + 1e-7: best, bc = a, dict(run)
    return bc


cache = ROOT / "out/tabr/blend_pool_v2_logit.npy"
if cache.exists():
    z = np.load(cache)
else:
    L = {}
    for k, v in SPEC.items():
        zs, ws = [], []
        for pat, w in v["fold"]:
            for p in sorted(ROOT.glob(pat.format(f="V2"))): zs.append(logit(np.load(p))); ws.append(w)
        if zs: L[k] = sum(w * q for w, q in zip(ws, zs)) / sum(ws)
    cnt = caruana({l: p[:M] for l, p in L.items()}, ya); t = sum(cnt.values())
    z = sum(cnt[l] / t * L[l] for l in L if cnt[l]); np.save(cache, z)
print(f"pool blend half2 AUC {roc_auc_score(yb, z[M:]):.5f}  half1 {roc_auc_score(ya, z[:M]):.5f}")
p = 1 / (1 + np.exp(-z)); r = yv - p

E = np.load(ROOT / "out/sid/tr_emb.npy", mmap_mode="r")
U = np.asarray(E[S:, :224], dtype=np.float32); V = np.asarray(E[S:, 224:448], dtype=np.float32)


def pca(X, d=32):
    mu = X[:M].mean(0); Xc = X - mu; Xc = np.nan_to_num(Xc)
    _, _, vt = np.linalg.svd(Xc[:M][::4], full_matrices=False)
    Z = Xc @ vt[:d].T; return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)


spaces = {"user": pca(U), "video": pca(V)}
spaces["user+video"] = np.concatenate([spaces["user"], spaces["video"]], 1) / np.sqrt(2)
rb = torch.tensor(r[:M], dtype=torch.float64)


def knn_mean(Q, B, ks, excl_self):
    Qt, Bt = torch.tensor(Q), torch.tensor(B); out = {k: [] for k in ks}; kmax = max(ks) + (1 if excl_self else 0)
    for s in range(0, len(Qt), 4096):
        sim = Qt[s:s + 4096] @ Bt.T
        if excl_self: sim[torch.arange(sim.shape[0]), torch.arange(s, s + sim.shape[0])] = -9
        idx = torch.topk(sim, kmax, dim=1).indices
        for k in ks: out[k].append(rb[idx[:, :k]].mean(1))
    return {k: torch.cat(v).numpy() for k, v in out.items()}


ks = (20, 50, 200, 1000); res = {}
for name, Z in spaces.items():
    t0 = time.time()
    m1 = knn_mean(Z[:M], Z[:M], ks, True); m2 = knn_mean(Z[M:], Z[:M], ks, False)
    for k in ks:
        lams = [0, 0.5, 1, 2, 4, 8]
        a1 = {lam: roc_auc_score(ya, z[:M] + lam * m1[k]) for lam in lams}; lam = max(a1, key=a1.get)
        a2 = roc_auc_score(yb, z[M:] + lam * m2[k])
        res[f"{name}_k{k}"] = dict(lam=lam, half1_loo=a1[lam] - a1[0], half2=a2, d_half2=a2 - roc_auc_score(yb, z[M:]))
        print(f"{name:11s} k={k:5d} lam*={lam:4} half1 LOO d {a1[lam]-a1[0]:+.5f} | half2 {a2:.5f} d {res[f'{name}_k{k}']['d_half2']:+.5f}")
    print(f"  ({time.time()-t0:.0f}s)")
(ROOT / "work/tabr/results/blend_knn_correct.json").write_text(json.dumps(res, indent=1))
