"""CPU tests for n1b_core: kernel vs brute force (NaN-aware means, null masking, bounds, min_past, age), legacy mode ==
original N1 kernel, lag / pseudo-horizon bounds, and run_core end to end (step0 -> v2 -> armC, plus resume) on
synthetic data with the real sid XGB helpers on CPU."""
import json, os, shutil, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "sid")]
import n1b_core as C

rng = np.random.default_rng(0)
# ---------- 1. kernel vs brute force (new mode) ----------
nb, nq, d, Cc = 1500, 300, 8, 3
Zb = rng.normal(size=(nb, d)).astype(np.float32); Zb /= np.linalg.norm(Zb, axis=1, keepdims=True)
Zq = rng.normal(size=(nq, d)).astype(np.float32); Zq /= np.linalg.norm(Zq, axis=1, keepdims=True)
Xb = rng.normal(size=(nb, Cc)).astype(np.float32); Xb[rng.random((nb, Cc)) < 0.2] = np.nan
null_b = rng.random(nb) < 0.05; null_q = rng.random(nq) < 0.05; Zb[null_b] = 0; Zq[null_q] = 0
tb = np.sort(rng.uniform(0, 72, nb)); tq = rng.uniform(0, 90, nq)
hi = C.hi_before(tb, tq - 4); lo = np.where(rng.random(nq) < 0.3, C.hi_before(tb, tq - 30), 0)
ks = (5, 20)
f, age = C.knn_window(Zq, lo, hi, Zb, Xb, "cpu", null_q=null_q, null_b=null_b, tq=tq, tb=tb, ks=ks, min_past=50, CH=37, log=lambda *a: None)
for i in range(nq):
    if hi[i] - lo[i] < 50 or null_q[i]:
        assert np.isnan(f[i]).all() and np.isnan(age[i]), i; continue
    ok = np.zeros(nb, bool); ok[lo[i]:hi[i]] = True; ok &= ~null_b
    s = Zb @ Zq[i]; s[~ok] = -9; o = np.argsort(-s, kind="stable")
    for j, k in enumerate(ks):
        nn = o[:k][s[o[:k]] > -8]
        ref = np.r_[np.nanmean(Xb[nn], 0), s[nn].mean()]
        assert np.allclose(ref, f[i, j * (Cc + 1):(j + 1) * (Cc + 1)], atol=1e-5, equal_nan=True), (i, k)
    nn = o[:ks[0]][s[o[:ks[0]]] > -8]
    assert np.isclose(age[i], (tq[i] - tb[nn]).mean(), atol=1e-4), i
    assert (tb[o[:ks[1]][s[o[:ks[1]]] > -8]] < tq[i] - 4).all()
print("1 kernel vs brute force OK (NaN rows:", int(np.isnan(f[:, 0]).sum()), ")")

# ---------- 2. legacy == original N1 kernel (valid-like queries: all bank rows older) ----------
import n1_modal as N1
class _V:
    def commit(self): pass
N1.vol = _V(); N1.KS = ks; N1.F = nb; N1.OUT = tempfile.mkdtemp()
Zall = np.vstack([Zb, Zq]); tall = np.r_[tb, np.sort(rng.uniform(72, 85, nq))]
Xall = np.vstack([Xb, rng.normal(size=(nq, Cc)).astype(np.float32)])
orig = N1.knn_feats("leg", Zall, Xall, tall, "cpu")[nb:]
lo2, hi2 = C.ph_bounds(tall[nb:], tb, 0)
leg, _ = C.knn_window(Zall[nb:], lo2, hi2, Zb, Xb, "cpu", legacy=True, ks=ks, min_past=1, log=lambda *a: None)
print("2 legacy vs original N1 kernel max|diff|", float(np.nanmax(np.abs(orig - leg)))); assert np.allclose(orig, leg, atol=1e-5)

# ---------- 3. bounds ----------
t = np.sort(rng.uniform(0, 72, 5000)); L = C.lag_B(t, t[0])
assert (L >= 4).all() and (L <= 72).all() and ((L <= np.maximum(4, t - t[0] - 2) + 1e-9)).all()
lo0, hi0 = C.ph_bounds(t[4000:], t[:4000], 0); assert (hi0 == C.hi_before(t[:4000], t[4000:] - 4)).all() and (lo0 == 0).all()
lo3, hi3 = C.ph_bounds(t[4000:], t[:4000], 24, 23.0); assert (hi3 <= C.hi_before(t[:4000], np.full(1000, t[3999] - 24 + 1e-6))).all() and (lo3 > 0).all()
print("3 bounds OK (B lag range", round(float(L.min()), 2), "-", round(float(L.max()), 2), ")")

# ---------- 4. run_core end to end on synthetic data ----------
import sid_xgb_modal as S
N, F = 6000, 4500
names = ["feature54", "feature418", "feature53", "feature430", "feature515", "feature416", "feature417", "feature428",
         "feature429", "latent_u6_v3"] + [f"feature{i}" for i in range(900, 930)]
X = rng.normal(size=(N, len(names))).astype(np.float32); X[rng.random(X.shape) < 0.01] = np.nan
y = (rng.random(N) < 1 / (1 + np.exp(-(np.nan_to_num(X[:, 1]) * 1.5 - 3)))).astype(np.float32)
tms = (np.sort(rng.uniform(0, 72, N)) * 3.6e6).astype(np.int64)
E = rng.normal(size=(N, 448)).astype(np.float32); E[rng.random(N) < 0.01, :224] = 0
D = dict(X=X, names=names, cats=[False] * len(names), y=y, tms=tms, fit=np.arange(F), va=np.arange(F, N), w=None, F=F,
         is_top=np.zeros(N, bool), scheme="V2")
cfg = {"seeds": [0, 1], "rounds": 60, "es": 15, "lr": 0.1, "params": {"max_depth": 3}}
params = {**S._base_params(cfg), "device": "cpu"}
gain_order = names[1:] + names[:1]
work = tempfile.mkdtemp(); pdir = os.path.join(work, "n1"); os.makedirs(pdir); odir = os.path.join(work, "n1b")
# fake shipped N1 prune arm (legacy features with N1's own +-4h rule, exactly like run_arms prune)
top = [n for n in gain_order if n in names][:C.TOP_N]; Xtop = X[:, [names.index(c) for c in top]]
t_h = tms / 3.6e6; add, add_names = [], []
for s, (a, b) in C.SPACES.items():
    Z, _ = C.keys(E, a, b, F, legacy=True)
    lo_ = np.searchsorted(t_h[:F], t_h - 4); hi_ = np.searchsorted(t_h[:F], t_h + 4, side="right")
    ar = np.arange(F); m = np.zeros((N, len(C.KS) * (len(top) + 1)), np.float32)
    import torch
    for r0 in range(0, N, 500):
        r = np.arange(r0, min(N, r0 + 500)); sim = torch.tensor(Z[r]) @ torch.tensor(Z[:F]).T
        sim.masked_fill_(torch.tensor((ar[None] >= lo_[r][:, None]) & (ar[None] < hi_[r][:, None])), -9.0)
        v, idx = torch.topk(sim, max(C.KS), dim=1); cols = []
        for k in C.KS:
            cols.append(torch.nan_to_num(torch.tensor(Xtop[:F])[idx[:, :k]], nan=0.0).mean(1)); cols.append(v[:, :k].mean(1, keepdim=True))
        m[r] = torch.cat(cols, 1).numpy()
    nm = C.col_names(s, top); keep = [n for n in nm if n in C.USED or n in C.SIMS]
    add.append(C.select(m, nm, keep)); add_names += keep
Dp = dict(D); Dp["X"] = np.hstack([X] + add); Dp["names"] = names + add_names; Dp["cats"] = [False] * len(Dp["names"])
dtr, dva = S._dmats(Dp, cfg, params); runs, preds = [], []
for sd in (0, 1):
    r, pv, b = S._fit_one(Dp, cfg, params, dtr, dva, sd); runs.append(r); preds.append(pv); b.save_model(f"{pdir}/prune_s{sd}.ubj")
json.dump({"runs": runs}, open(f"{pdir}/prune.json", "w")); np.save(f"{pdir}/prune_va.npy", np.mean(preds, 0).astype(np.float32))
q = lambda *a: None
s0 = C.run_core(D, cfg, params, S, E, gain_order, odir, "cpu", mode="step0", prune_dir=pdir, log=q)
print("4a step0:", {k: round(v, 5) for k, v in s0["step0"].items()})
assert s0["step0"]["L0_vs_saved_maxdiff"] < 1e-4, s0["step0"]
s1 = C.run_core(D, cfg, params, S, E, gain_order, odir, "cpu", mode="v2", prune_dir=pdir, log=q)
for arm in ("A_past", "B_pastH"):
    ph = s1["ph"][arm]; print("4b", arm, {k: round(v, 5) for k, v in ph.items()})
    assert ph["L0chk_maxdiff_vs_va"] < 1e-4, ph
    assert s1["arms"][arm]["n_feat"] == len(names) + 2 * 2 * (C.TOP_N if len(top) >= C.TOP_N else len(top)) + 4
print("4b shift A:", {k: round(v['shift_sd'], 3) for k, v in s1["shift_A"].items()}, "age A:", s1["age_A"])
print("   shift B:", {k: round(v['shift_sd'], 3) for k, v in s1["shift_B"].items()}, "age B:", s1["age_B"])
assert s1["age_B"]["fit_p50"] > s1["age_A"]["fit_p50"], "B must train on staler banks than A"
s2 = C.run_core(D, cfg, params, S, E, gain_order, odir, "cpu", mode="armC", c_rule="B", log=q)
print("4c armC:", {k: round(v, 5) for k, v in s2["ph"]["C_grow_B"].items()})
assert s2["ph"]["C_grow_B"]["L0chk_maxdiff_vs_va"] < 1e-4
# resume: a second call must skip everything and return the same numbers
s1b = C.run_core(D, cfg, params, S, E, gain_order, odir, "cpu", mode="v2", prune_dir=pdir, log=q)
assert s1b["ph"]["A_past"] == s1["ph"]["A_past"]
shutil.rmtree(work, ignore_errors=True); print("ALL OK")
