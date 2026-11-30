"""Free CPU probe for N1 follow-ups (25 Nov): do LABEL-aware neighbour signals add over xgb / N1 / the full pool?

Queries = 60k random V2 rows; bank = fit rows [0, 1.15M) with labels; neighbours exclude +-4 h (request siblings /
same-video repeats), and the bank is strictly older than every V2 query (as at serving). Spaces = user-emb PCA32 and
video-emb PCA32 (label-free, fit on a 200k fit sample, as in N1).
Signals per space s, other side o:
  te_s_k    : smoothed watch rate of the top-k neighbours (content-similarity target encoding), k = 50 / 200
  aff_s     : audience affinity = cos(own o-key, centroid of o-keys of WATCHED neighbours)
              - cos(own o-key, centroid of o-keys of NOT-watched neighbours), top-200 in space s
              (video space -> "does this user look like the people who watched videos like this")
Test: logistic regression on [base logit, signal(s)] fit on the V2 half-1 sample, AUC on the half-2 sample, vs base alone.
Bases: ctrl XGB (= xgb leg), N1-XGB, full 20-leg pool (Caruana, half-1 weights). Legal: train labels only; row-independent.
"""
import json, time
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
F, CUT = 1_150_000, 1_343_819
torch.set_num_threads(8)
y = np.load(ROOT / "out/sid/y.npy").astype(np.float32); N = len(y); p0 = float(y[:F].mean())
t = np.load(ROOT / "out/sid/tr_tms.npy").astype(np.float64) / 3.6e6
E = np.load(ROOT / "out/sid/tr_emb.npy", mmap_mode="r")
rng = np.random.default_rng(0); smp = rng.choice(F, 200_000, replace=False)


def keys(lo, hi):
    A = np.nan_to_num(np.asarray(E[:, lo:hi], dtype=np.float32)); mu = A[smp].mean(0)
    _, _, vt = np.linalg.svd(A[smp] - mu, full_matrices=False); Z = (A - mu) @ vt[:32].T
    return (Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)).astype(np.float32)


Zu, Zv = keys(0, 224), keys(224, 448)
q = np.sort(rng.choice(np.arange(F, N), 60_000, replace=False)); h1 = q < CUT
tb = torch.tensor(t[:F]); yb = torch.tensor(y[:F])
feats = {}
for s, Zs, Zo in (("video", Zv, Zu), ("user", Zu, Zv)):
    t0 = time.time(); Bs = torch.tensor(Zs[:F]); Bo = torch.tensor(Zo[:F]); cols = {f"te_{s}_50": [], f"te_{s}_200": [], f"aff_{s}": []}
    for c in range(0, len(q), 400):
        qq = q[c:c + 400]; sim = torch.tensor(Zs[qq]) @ Bs.T; tq = torch.tensor(t[qq])
        sim[(tb[None, :] >= tq[:, None] - 4) & (tb[None, :] <= tq[:, None] + 4)] = -9
        idx = torch.topk(sim, 200, dim=1).indices; yl = yb[idx]
        for k in (50, 200):
            cols[f"te_{s}_{k}"].append(((yl[:, :k].sum(1) + 20 * p0) / (k + 20)).numpy())
        o = Bo[idx]; npos = yl.sum(1, keepdim=True)
        cp = (o * yl[..., None]).sum(1) / npos.clamp(min=1); cn = (o * (1 - yl)[..., None]).sum(1) / (200 - npos).clamp(min=1)
        own = torch.tensor(Zo[qq]); cp = torch.nn.functional.normalize(cp, dim=1); cn = torch.nn.functional.normalize(cn, dim=1)
        aff = (own * cp).sum(1) - (own * cn).sum(1); aff[npos.squeeze(1) == 0] = 0.0
        cols[f"aff_{s}"].append(aff.numpy())
    for k, v in cols.items(): feats[k] = np.concatenate(v)
    print(f"{s} space done {time.time() - t0:.0f}s", flush=True)

lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
bases = {"ctrl_xgb": lg(np.load(ROOT / "out/tabr/n1/V2/ctrl_va.npy").astype(np.float64))[q - F],
         "n1_xgb": lg(np.load(ROOT / "out/tabr/n1/V2/n1_va.npy").astype(np.float64))[q - F],
         "pool": np.load(ROOT / "out/tabr/blend_pool_v2_logit.npy")[q - F]}
yq = y[q]; res = {"univariate": {k: float(roc_auc_score(yq, v)) for k, v in feats.items()}}
print("univariate AUC:", {k: round(v, 4) for k, v in res["univariate"].items()})
sets = {"te": ["te_video_50", "te_video_200", "te_user_50", "te_user_200"], "aff": ["aff_video", "aff_user"],
        "all": list(feats)}
for b, z in bases.items():
    a0 = roc_auc_score(yq[~h1], z[~h1]); res[b] = {"base_h2": float(a0)}
    for nm, fs in sets.items():
        X = np.column_stack([z] + [feats[f] for f in fs])
        m = LogisticRegression(max_iter=1000).fit(X[h1], yq[h1]); a = roc_auc_score(yq[~h1], m.decision_function(X[~h1]))
        res[b][nm] = float(a - a0)
    print(f"{b:9s} half2 {a0:.5f}  + te {res[b]['te']:+.5f}  + aff {res[b]['aff']:+.5f}  + all {res[b]['all']:+.5f}")
(ROOT / "work/tabr/results/n2_probe.json").write_text(json.dumps(res, indent=1))
