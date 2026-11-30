# Residual probe, part 2: embedding-cluster target statistics (train-fit only) vs NN v0.
# Same protocol as enc_probe.py: statistics fit on train rows [0,F) (labels of [0,F) only); probe = LightGBM on
# [logit(p_nn), candidate] fit on one half of the valid window, scored on the other half, both directions.
# Candidates: KMeans clusters of the user side (feature30,31,32) and video side (feature43,44,46) fit on a fit-window
# sample; smoothed TE of user-cluster, video-cluster and the (user-cluster x video-cluster) cell. New users / new items
# still have embeddings, so these statistics exist for test rows where user/item TE would be empty.
import sys, json, time, numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.cluster import MiniBatchKMeans

FOLD = sys.argv[1] if len(sys.argv) > 1 else "K3"
F = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000}[FOLD]
C = "out/sid"
M = json.load(open(f"{C}/eda_artifacts.json")); LIST = M["LIST_COLS"]
E = np.load(f"{C}/tr_emb.npy", mmap_mode="r"); y = np.load(f"{C}/y.npy").astype(np.float64); N = len(y)
pnn = np.load(f"out/nn/W1/v0__{FOLD}_va.npy").astype(np.float64); yv = y[F:]; half = (N - F) // 2
t0 = time.time()
def p(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
lg = np.log(np.clip(pnn, 1e-6, 1 - 1e-6) / np.clip(1 - pnn, 1e-6, 1))
P = dict(num_leaves=15, learning_rate=0.08, min_data_in_leaf=500, bagging_fraction=0.8, bagging_freq=1,
         lambda_l2=10.0, verbose=-1, objective="binary", seed=0, num_threads=4)
def probe(extra, rounds=150):
    X = lg[:, None] if extra is None else np.column_stack([lg, extra]); out = []
    for a, b in [(slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))]:
        out.append(roc_auc_score(yv[b], lgb.train(P, lgb.Dataset(X[a], yv[a]), rounds).predict(X[b])))
    return np.array(out)
base = probe(None); p(FOLD, "probe(nn)", np.round(base, 5)); res = {"_base": base.tolist()}
def report(name, extra):
    d = probe(extra) - base; res[name] = d.tolist(); p(f"{name:28s} delta {d.mean():+.5f}  ({d[0]:+.5f}, {d[1]:+.5f})")

def side(names, step=200_000):
    ks = [LIST.index(n) for n in names]; cols = sum([list(range(k * 32, (k + 1) * 32)) for k in ks], [])
    return np.concatenate([np.asarray(E[s:s + step])[:, cols] for s in range(0, N, step)]).astype(np.float32)
U = side(["feature30", "feature31", "feature32"]); W = side(["feature43", "feature44", "feature46"])
rng = np.random.default_rng(0); fs = rng.choice(F, 200_000, replace=False)
def clusters(Z, k):
    mu, sd = Z[fs].mean(0), Z[fs].std(0) + 1e-6
    km = MiniBatchKMeans(k, random_state=0, batch_size=8192, n_init=3).fit((Z[fs] - mu) / sd)
    return np.concatenate([km.predict((Z[s:s + 200_000] - mu) / sd) for s in range(0, N, 200_000)])
def te(key, m):
    K = key.max() + 1; n = np.bincount(key[:F], minlength=K).astype(float); s = np.bincount(key[:F], weights=y[:F], minlength=K)
    pr = y[:F].mean(); v = key[F:]; return (s[v] + pr * m) / (n[v] + m)
for k in (64, 256):
    cu, cv = clusters(U, k), clusters(W, k)
    tu, tv, tuv = te(cu, 50.0), te(cv, 50.0), te(cu * k + cv, 50.0)
    p(f"k={k}: valid AUC  user-cluster TE {roc_auc_score(yv, tu):.4f} | video-cluster TE {roc_auc_score(yv, tv):.4f} | pair TE {roc_auc_score(yv, tuv):.4f}")
    report(f"ucl_te_k{k}", tu); report(f"vcl_te_k{k}", tv); report(f"pair_cl_te_k{k}", tuv)
    report(f"all_cl_te_k{k}", np.column_stack([tu, tv, tuv]))
json.dump(res, open(f"scratch/nn-research/enc_probe2_{FOLD}.json", "w"), indent=1)
p("done")
