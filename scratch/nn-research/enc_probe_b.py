# Residual probe, part B (memory-lean rewrite of sections 3-6 of enc_probe.py, which ran out of RAM on this PC).
# Same protocol: every transform/statistic is fit on train rows [0,F) only; probe = LightGBM on [logit(p_nn), cand]
# fit on one half of the valid window and scored on the other, both directions; delta vs probe(nn alone).
import sys, json, time, numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA

FOLD = sys.argv[1] if len(sys.argv) > 1 else "K3"
F = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000}[FOLD]
C = "out/sid"; M = json.load(open(f"{C}/eda_artifacts.json")); NUM, LIST = M["NUM_COLS"], M["LIST_COLS"]
col = {c: j for j, c in enumerate(NUM)}
Xn = np.load(f"{C}/tr_num.npy", mmap_mode="r"); E = np.load(f"{C}/tr_emb.npy", mmap_mode="r")
y = np.load(f"{C}/y.npy").astype(np.float64); N = len(y)
pnn = np.load(f"out/nn/W1/v0__{FOLD}_va.npy").astype(np.float64); yv = y[F:]; va = np.arange(F, N); half = (N - F) // 2
rng = np.random.default_rng(0); fs = np.sort(rng.choice(F, 200_000, replace=False)); yf = y[fs]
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

def take(A, idx, cols, step=20_000):
    return np.concatenate([np.asarray(A[idx[s:s + step]])[:, cols] for s in range(0, len(idx), step)]).astype(np.float32)
def ecols(name):
    k = LIST.index(name); return list(range(k * 32, (k + 1) * 32))

# ---------- 3. learned bilinear on the true pairs
pairs = [("feature30", "feature46"), ("feature32", "feature43"), ("feature31", "feature44")]
bias = [("feature37", "feature53"), ("feature39", "feature50"), ("feature38", "feature51")]
need = sum([ecols(u) + ecols(v) for u, v in pairs], [])
Ef, Ev = take(E, fs, need), take(E, va, need)
def split(Z):
    out = []
    for i in range(3):
        U, W = Z[:, i * 64:i * 64 + 32], Z[:, i * 64 + 32:i * 64 + 64]; out.append((U, W))
    return out
Sf, Sv = split(Ef), split(Ev)
Df = np.column_stack([(U * W).sum(1) for U, W in Sf]); Dv = np.column_stack([(U * W).sum(1) for U, W in Sv])
Hf = np.hstack([U * W for U, W in Sf]); Hv = np.hstack([U * W for U, W in Sv])
bc = sum([[col[a], col[b]] for a, b in bias], [])
Bf, Bv = np.nan_to_num(take(Xn, fs, bc)), np.nan_to_num(take(Xn, va, bc))
def lr_fit(Xf, C=1.0):
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
    return LogisticRegression(C=C, max_iter=500).fit((Xf - mu) / sd, yf[:len(Xf)]), mu, sd
def lr_score(Xf, Xv, C=1.0):
    m, mu, sd = lr_fit(Xf, C); return m.decision_function((Xv - mu) / sd)
s_dot = lr_score(np.hstack([Df, Bf]), np.hstack([Dv, Bv]))
s_had = lr_score(np.hstack([Df, Bf, Hf]), np.hstack([Dv, Bv, Hv]))
p("LR valid AUC: 3 dots+6 biases", round(roc_auc_score(yv, s_dot), 5), "| + hadamard(3x32)", round(roc_auc_score(yv, s_had), 5))
res["lr_dot_vs_had"] = [roc_auc_score(yv, s_dot), roc_auc_score(yv, s_had)]
report("lr_dot_score", s_dot)
report("lr_had_score", s_had)
report("hadamard_raw_96", Hv)
# full bilinear u^T A w for each true pair (outer-product LR on a 60k sub-sample, scored as a quadratic form)
for (U, W), (Uv, Wv), nm in zip(Sf, Sv, ["30_46", "32_43", "31_44"]):
    n = 60_000; O = np.einsum("ni,nj->nij", U[:n], W[:n]).reshape(n, -1)
    m, mu, sd = lr_fit(O, C=0.05); del O
    A = (m.coef_[0] / sd).reshape(32, 32); c0 = m.intercept_[0] - (m.coef_[0] * mu / sd).sum()
    s_out = np.einsum("ni,ij,nj->n", Uv, A, Wv) + c0
    d1 = (Uv * Wv).sum(1)
    p(f"pair {nm}: valid AUC dot {roc_auc_score(yv, d1):.5f} | full bilinear {roc_auc_score(yv, s_out):.5f} | "
      f"corr(dot, bilinear) {np.corrcoef(d1, s_out)[0,1]:.3f}")
    res[f"bilinear_{nm}"] = [roc_auc_score(yv, d1), roc_auc_score(yv, s_out)]
    report(f"lr_outer_{nm}", s_out)
del Ef, Ev, Hf, Hv

# ---------- 5. PCA of the 313-622 history block + supervised linear summary
blk = [col[c] for c in NUM if 313 <= int(c[7:]) <= 622]
Zf = take(Xn, fs, blk).astype(np.float64)
med = np.nanmedian(Zf, 0); qlo, qhi = np.nanpercentile(Zf, 1, 0), np.nanpercentile(Zf, 99, 0)
def prep(Z): return np.clip(np.where(np.isnan(Z), med, Z), qlo, qhi)
Zf = prep(Zf); zmu, zsd = Zf.mean(0), Zf.std(0) + 1e-9
pca = PCA(32, random_state=0).fit((Zf - zmu) / zsd)
ev = np.cumsum(pca.explained_variance_ratio_); p("PCA 313-622 cum. explained var at 8/16/22/32:", np.round(ev[[7, 15, 21, 31]], 3))
m_blk, bmu, bsd = lr_fit(Zf, C=0.1)
PCv, s_blk = [], []
for s in range(0, len(va), 50_000):
    Z = prep(take(Xn, va[s:s + 50_000], blk).astype(np.float64)); Zs = (Z - zmu) / zsd
    PCv.append(pca.transform(Zs)); s_blk.append(m_blk.decision_function((Z - bmu) / bsd))
PCv, s_blk = np.vstack(PCv), np.concatenate(s_blk)
p("LR(313-622 block) valid AUC", round(roc_auc_score(yv, s_blk), 5))
report("pca32_313_622", PCv[:, :32])
report("pca8_313_622", PCv[:, :8])
report("lr_block_score", s_blk)
del Zf

# ---------- 6. rational-denominator recovery
def denom(v, nmax=256, tol=2e-7):
    out = np.zeros(len(v), np.int32)
    for n in range(1, nmax + 1):
        r = v * n; ok = (out == 0) & (np.abs(r - np.round(r)) < tol * n); out[ok] = n
    return out
cand = []; smp = fs[:5_000]; S = take(Xn, smp, list(range(len(NUM)))).astype(np.float64)
for c in NUM:
    x = S[:, col[c]]; x = x[~np.isnan(x)]
    if len(x) < 300 or np.all(x == np.round(x)): continue
    x = x[(x > 0) & (x < 1) & (x != np.round(x))]
    if len(x) < 200: continue
    d = denom(x); fr = (d > 0).mean()
    if fr > 0.8: cand.append((c, round(float(fr), 3), float(np.median(d[d > 0]))))
p("rational columns (exact k/n, n<=256, >80% of fractional values):", len(cand), cand[:40])
res["rational_cols"] = cand
if cand:
    R = []
    for c, _, _ in cand[:10]:
        x = take(Xn, va, [col[c]])[:, 0].astype(np.float64); ins = (x > 0) & (x < 1)
        d = denom(np.where(ins, x, 0.5)).astype(float); d[~ins] = 0; R.append(d)
    report("rational_denoms_top10", np.column_stack(R))
json.dump(res, open(f"scratch/nn-research/enc_probe_b_{FOLD}.json", "w"), indent=1, default=float)
p("done")
