# NOTE: on this PC the run ran out of RAM after section 2 (results for sections 1-2 are in enc_probe_K3.log);
# sections 3-6 were re-run with the memory-lean enc_probe_b.py.
# Residual probe: which candidate encodings carry signal the NN v0 did NOT already capture?
# Read-only, local CPU. For a fold (fit rows [0,F), valid rows [F,N)), every candidate statistic is fit on rows [0,F)
# only (labels of [0,F) only). The probe = small LightGBM on [logit(p_nn), candidate cols] trained on the first half of
# the valid window, scored on the second half, and vice versa (2-way swap). Delta = probe(nn+cand) - probe(nn alone).
# A delta ~0 means the NN already has that information; a positive delta is an upper-bound-ish hint of what feeding the
# candidate to the NN could add (the NN may not absorb all of it).
# Usage: python enc_probe.py K3     (cache = out/sid/*.npy, nn preds = out/nn/W1/v0__<fold>_va.npy)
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
P = dict(num_leaves=15, learning_rate=0.05, min_data_in_leaf=500, feature_fraction=1.0, bagging_fraction=0.8,
         bagging_freq=1, lambda_l2=10.0, verbose=-1, objective="binary", seed=0)


def probe(extra, rounds=300):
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

# ---------- 3. learned bilinear on the true pairs: LR fit on the fit-window sample, scored on valid
pairs = [("feature30", "feature46"), ("feature32", "feature43"), ("feature31", "feature44")]
def pair_feats(idx, full_outer=False):
    dots, hads = [], []
    for u, v in pairs:
        U, W = emb(idx, u), emb(idx, v)
        dots.append((U * W).sum(1)); hads.append(U * W)
    return np.column_stack(dots), np.hstack(hads)

Df, Hf = pair_feats(fs); Dv, Hv = pair_feats(va)
bias = [("feature37", "feature53"), ("feature39", "feature50"), ("feature38", "feature51")]
Bf = np.column_stack([np.asarray(Xn[fs][:, [col[a], col[b]]]) for a, b in bias]).astype(np.float64)
Bv = np.column_stack([rows(Xn, va, [col[a], col[b]]) for a, b in bias]).astype(np.float64)
Bf, Bv = np.nan_to_num(Bf), np.nan_to_num(Bv)
yf = y[fs]
def lr_score(Xf, Xv, C=1.0):
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-9
    m = LogisticRegression(C=C, max_iter=300).fit((Xf - mu) / sd, yf)
    return m.decision_function((Xv - mu) / sd)
s_dot = lr_score(np.hstack([Df, Bf]), np.hstack([Dv, Bv]))
s_had = lr_score(np.hstack([Df, Bf, Hf]), np.hstack([Dv, Bv, Hv]))
p("LR valid AUC: dots+bias", round(roc_auc_score(yv, s_dot), 5), "| + hadamard(3x32)", round(roc_auc_score(yv, s_had), 5))
res["lr_dot_vs_had"] = dict(dot=roc_auc_score(yv, s_dot), had=roc_auc_score(yv, s_had))
report("lr_dot_score", s_dot)
report("lr_had_score", s_had)
# full bilinear (outer product) for the strongest pair only, on a 120k sub-sample
U, W = emb(fs[:120_000], "feature30"), emb(fs[:120_000], "feature46")
Of = np.einsum("ni,nj->nij", U, W).reshape(len(U), -1)
Uv, Wv = emb(va, "feature30"), emb(va, "feature46")
Ov = np.einsum("ni,nj->nij", Uv, Wv).reshape(len(Uv), -1)
mu, sd = Of.mean(0), Of.std(0) + 1e-9
m = LogisticRegression(C=0.05, max_iter=300).fit((Of - mu) / sd, yf[:120_000])
s_outer = m.decision_function((Ov - mu) / sd); del Of, Ov
d1 = (Uv * Wv).sum(1)
p("pair(30,46) valid AUC: dot", round(roc_auc_score(yv, d1), 5), "| full bilinear LR", round(roc_auc_score(yv, s_outer), 5))
res["bilinear_30_46"] = dict(dot=roc_auc_score(yv, d1), outer=roc_auc_score(yv, s_outer))
report("lr_outer_30_46", s_outer)
del U, W, Uv, Wv

# ---------- 4. all 49 cross dots re-weighted: are there more pairs? (LR on 49 dots + 14 biases)
ui = [f"feature{i}" for i in range(26, 33)]; vi = [f"feature{i}" for i in range(40, 47)]
def all_dots(idx):
    Us = [emb(idx, u) for u in ui]; Vs = [emb(idx, v) for v in vi]
    return np.column_stack([(Us[a] * Vs[b]).sum(1) for a in range(7) for b in range(7)])
A49f, A49v = all_dots(fs), all_dots(va)
aucs49 = sorted([(abs(roc_auc_score(yv, A49v[:, k]) - 0.5), k) for k in range(49)], reverse=True)[:8]
p("top cross dots on valid (|AUC-.5|, u_idx*7+v_idx):", [(round(a, 3), (26 + k // 7, 40 + k % 7)) for a, k in aucs49])

# ---------- 5. PCA of the 313-622 history block (fit-window sample)
blk = [col[c] for c in NUM if 313 <= int(c[7:]) <= 622]
Zf = np.asarray(Xn[fs][:, blk]).astype(np.float64)
med = np.nanmedian(Zf, 0); Zf = np.where(np.isnan(Zf), med, Zf)
qlo, qhi = np.percentile(Zf, 1, 0), np.percentile(Zf, 99, 0)
def prep(Z):
    Z = np.where(np.isnan(Z), med, Z); Z = np.clip(Z, qlo, qhi); return Z
Zf = prep(Zf); zmu, zsd = Zf.mean(0), Zf.std(0) + 1e-9
pca = PCA(32, random_state=0).fit((Zf - zmu) / zsd)
p("PCA 313-622 explained var (cum) at 8/16/22/32:", np.round(np.cumsum(pca.explained_variance_ratio_)[[7, 15, 21, 31]], 3))
Zv = prep(rows(Xn, va, blk).astype(np.float64)); PCv = pca.transform((Zv - zmu) / zsd); del Zv
report("pca32_313_622", PCv)
# supervised linear summary of the block (LR on standardized clipped block, fit-window sample)
Zv = prep(rows(Xn, va, blk).astype(np.float64))
s_blk = lr_score(Zf, Zv, C=0.1); del Zv
p("LR(313-622 block) valid AUC", round(roc_auc_score(yv, s_blk), 5))
report("lr_block_score", s_blk)

# ---------- 6. rational-denominator recovery: which float columns are exact k/n with small n?
def denom(v, nmax=256, tol=2e-7):
    out = np.zeros(len(v), np.int32)
    for n in range(1, nmax + 1):
        r = v * n; ok = (out == 0) & (np.abs(r - np.round(r)) < tol * n)
        out[ok] = n
    return out
cand = []
smp = fs[:5_000]
for c in NUM:
    x = np.asarray(Xn[smp, col[c]]).astype(np.float64); x = x[~np.isnan(x)]
    if len(x) < 300 or np.all(x == np.round(x)): continue
    x = x[(x > 0) & (x < 1) & (x != np.round(x))]
    if len(x) < 200: continue
    d = denom(x); frac = (d > 0).mean()
    if frac > 0.8:
        cand.append((c, float(frac), float(np.median(d[d > 0]))))
p("rational columns (exact k/n, n<=256, >80% of fractional values):", len(cand), cand[:25])
res["rational_cols"] = cand
if cand:
    R = []
    for c, _, _ in cand[:12]:
        x = rows(Xn, va, [col[c]])[:, 0].astype(np.float64)
        d = denom(np.where((x > 0) & (x < 1), x, 0.5), 256).astype(float); d[~((x > 0) & (x < 1))] = 0
        R.append(d)
    report("rational_denoms", np.column_stack(R))

json.dump(res, open(f"scratch/nn-research/enc_probe_{FOLD}.json", "w"), indent=1, default=float)
p("done")
