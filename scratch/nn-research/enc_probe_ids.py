# Residual probe: which candidate encodings carry signal the NN v0 did NOT already capture?
# Read-only, local CPU. For a fold (fit rows [0,F), valid rows [F,N)), every candidate statistic is fit on rows [0,F)
# only (labels of [0,F) only). The probe = small LightGBM on [logit(p_nn), candidate cols] trained on the first half of
# the valid window, scored on the second half, and vice versa (2-way swap). Delta = probe(nn+cand) - probe(nn alone).
# A delta ~0 means the NN already has that information; a positive delta is an upper-bound-ish hint of what feeding the
# candidate to the NN could add (the NN may not absorb all of it).
# Slim copy of enc_probe.py sections 1-2 (hour, author regime, ID target statistics) for a second fold.
# Usage: python enc_probe_ids.py V1     (cache = out/sid/*.npy, nn preds = out/nn/W1/v0__<fold>_va.npy)
import sys, json, time, numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA

FOLD = sys.argv[1] if len(sys.argv) > 1 else "K3"
F = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000}[FOLD]
C = "out/sid"
M = json.load(open(f"{C}/eda_artifacts.json"))
NUM, STR, LIST = M["NUM_COLS"], M["STR_COLS"], M["LIST_COLS"]
col = {c: j for j, c in enumerate(NUM)}; sc = {c: j for j, c in enumerate(STR)}
Xn = np.load(f"{C}/tr_num.npy", mmap_mode="r"); E = np.load(f"{C}/tr_emb.npy", mmap_mode="r")
codes = np.load(f"{C}/tr_codes.npy", mmap_mode="r"); y = np.load(f"{C}/y.npy").astype(np.float64)
tms = np.load(f"{C}/tr_tms.npy"); N = len(y)
pnn = np.load(f"out/nn/W1/v0__{FOLD}_va.npy").astype(np.float64)
assert len(pnn) == N - F
yv = y[F:]; va = np.arange(F, N); half = (N - F) // 2
rng = np.random.default_rng(0)
fs = np.sort(rng.choice(F, 200_000, replace=False))       # fit-window sample for fitted transforms
t0 = time.time()
def p(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)


def rows(A, idx, cols=None, step=100_000):
    out = []
    for s in range(0, len(idx), step):
        blk = np.asarray(A[idx[s:s + step]]) if not isinstance(idx, slice) else None
        out.append(blk if cols is None else blk[:, cols])
    return np.concatenate(out)


def emb(idx, name):
    k = LIST.index(name)
    return rows(E, idx, list(range(k * 32, (k + 1) * 32))).astype(np.float64)


lg = np.log(np.clip(pnn, 1e-6, 1 - 1e-6) / np.clip(1 - pnn, 1e-6, 1))
P = dict(num_leaves=15, learning_rate=0.08, min_data_in_leaf=500, feature_fraction=1.0, bagging_fraction=0.8,
         bagging_freq=1, lambda_l2=10.0, verbose=-1, objective="binary", seed=0, num_threads=4)


def probe(extra, rounds=150):
    """2-way swap AUC of LGB on [nn logit] + extra (n_valid x k)."""
    X = lg[:, None] if extra is None else np.column_stack([lg, extra])
    aucs = []
    for a, b in [(slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))]:
        m = lgb.train(P, lgb.Dataset(X[a], yv[a]), rounds)
        aucs.append(roc_auc_score(yv[b], m.predict(X[b])))
    return np.array(aucs)


res = {}
base = probe(None); nn_auc = [roc_auc_score(yv[half:], pnn[half:]), roc_auc_score(yv[:half], pnn[:half])]
p(FOLD, "NN auc halves", np.round(nn_auc, 5), "probe(nn) ", np.round(base, 5))
res["_base"] = dict(nn=nn_auc, probe=base.tolist())


def report(name, extra):
    a = probe(extra); d = a - base
    res[name] = dict(auc=a.tolist(), delta=d.tolist(), mean_delta=float(d.mean()))
    p(f"{name:28s} delta {d.mean():+.5f}  ({d[0]:+.5f}, {d[1]:+.5f})")


# ---------- 1. hour of day (row-local)
hr = ((tms // 3_600_000) % 24).astype(np.float64)
report("hour_utc", hr[F:])

# ---------- 2. author / item / f20 / user: train-fit stats (fit window only)
def te(cname, m=100.0):
    k = np.asarray(codes[:, sc[cname]]).astype(np.int64); K = k.max() + 2
    kk = np.where(k < 0, K - 1, k)
    n = np.bincount(kk[:F], minlength=K).astype(np.float64); s = np.bincount(kk[:F], weights=y[:F], minlength=K)
    pr = y[:F].mean(); v = kk[F:]
    return (s[v] + pr * m) / (n[v] + m), np.log1p(n[v])

a_te, a_n = te("feature23"); i_te, i_n = te("feature18"); f20_te, f20_n = te("feature20"); u_te, u_n = te("feature5", 20.0)
ka = np.asarray(codes[:, sc["feature23"]]); top = np.bincount(ka[:F][ka[:F] >= 0]).argmax(); is_top = (ka[F:] == top).astype(float)
p("valid rows: top-author share", is_top.mean(), "| item seen in fit", (i_n > 0).mean(), "| user seen in fit", (u_n > 0).mean())
report("is_top_author", is_top)
report("author_te+cnt", np.column_stack([a_te, a_n]))
report("item_te+cnt", np.column_stack([i_te, i_n]))
report("f20_te+cnt", np.column_stack([f20_te, f20_n]))
report("user_te+cnt", np.column_stack([u_te, u_n]))
report("all_id_te+cnt", np.column_stack([a_te, a_n, i_te, i_n, f20_te, f20_n, is_top]))

json.dump(res, open(f"scratch/nn-research/enc_probe_ids_{FOLD}.json", "w"), indent=1, default=float)
p("done")
