"""Level-2 stacker on the merge legs vs the Caruana logit blend, on honest later-time holdouts (CPU only).

Schemes (fit block -> score block; each block uses the preds of the fold model that owns those rows):
  H1: K1 [600k, 800k)                                  -> V1 [800k, N)
  H2: K3 [1.0M, 1.15M)                                 -> V2 [1.15M, N)
  H3: K1 [600k,800k) + V1 [800k,1.0M) + K3 [1.0M,1.15M) -> V2 [1.15M, N)   (deployment-like: many fold models -> newer model)
Arms:
  car   Caruana forward selection on the fit block (work/merge/caruana.py logic) -> fixed logit weights
  lr    logistic regression on the leg logits
  spl   logistic regression on per-leg cubic splines of the logits (per-leg monotone-ish transforms)
  lgb   LightGBM on the leg logits only, monotone +1 in every logit, shallow
  lgbm  lgb + row meta (hour, top-author flag, null-embedding count, feature22/25 codes, leg std, xgb-nn)
Usage: python stack.py [arm,arm,...] [legs]      e.g. python stack.py car,lr,spl,lgb xgb,cb,nn,tf
Keep rule (declared before results): vs car, H1 and H2 both up, mean(H1,H2) >= +0.0001, H3 up.
Compliance: a row's output depends only on its own leg outputs and its own features; meta stats (top author) are
fit on train rows before the fit block ends.
"""
import json, sys, time, hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
START = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000, "V2": 1_150_000}
y = np.load(ROOT / "out/sid/y.npy").astype(np.int8); N = len(y)
SPEC = json.loads((ROOT / "work/merge/legs.json").read_text())
ARMS = (sys.argv[1] if len(sys.argv) > 1 else "car,lr,spl,lgb,lgbm").split(",")
LEGS = (sys.argv[2] if len(sys.argv) > 2 else "xgb,cb,nn,tf").split(",")
SCHEMES = {"H1": ([("K1", 600_000, 800_000)], ("V1", 800_000, N)),
           "H2": ([("K3", 1_000_000, 1_150_000)], ("V2", 1_150_000, N)),
           "H3": ([("K1", 600_000, 800_000), ("V1", 800_000, 1_000_000), ("K3", 1_000_000, 1_150_000)], ("V2", 1_150_000, N))}


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def load(leg, f):
    zs, ws = [], []
    for pat, w in SPEC[leg]["fold"]:
        files = sorted(ROOT.glob(pat.format(f=f)))
        assert files, f"{leg}: no file for {pat.format(f=f)}"
        for p in files: zs.append(logit(np.load(p))); ws.append(w)
    z = sum(w * z for w, z in zip(ws, zs)) / sum(ws)
    assert len(z) == N - START[f], (leg, f, len(z))
    return z


P = {f: np.stack([load(l, f) for l in LEGS], 1) for f in START}          # (N - start, L) logits


def legs_block(blocks):
    return np.concatenate([P[f][lo - START[f]:hi - START[f]] for f, lo, hi in blocks])


# ---- row meta (train rows only; codes/num from sid's cache)
NUM = json.loads((ROOT / "out/sid/eda_artifacts.json").read_text())
num = np.load(ROOT / "out/sid/tr_num.npy", mmap_mode="r"); codes = np.load(ROOT / "out/sid/tr_codes.npy", mmap_mode="r")
embnull = np.load(ROOT / "out/sid/tr_embnull.npy", mmap_mode="r")
HOUR = np.asarray(num[:, NUM["NUM_COLS"].index("feature3")], dtype=np.float64)
SC = NUM["STR_COLS"]; AUTH = np.asarray(codes[:, SC.index("feature23")])
F22 = np.asarray(codes[:, SC.index("feature22")]); F25 = np.asarray(codes[:, SC.index("feature25")])
NNULL = np.asarray(embnull).sum(1).astype(np.float64)


def meta_block(blocks, z, fit_end):
    rows = np.concatenate([np.arange(lo, hi) for _, lo, hi in blocks])
    vals, cnt = np.unique(AUTH[:fit_end], return_counts=True); top = vals[cnt.argmax()]      # train-only statistic
    li = {l: i for i, l in enumerate(LEGS)}
    xn = z[:, li["xgb"]] - z[:, li["nn"]] if {"xgb", "nn"} <= set(LEGS) else np.zeros(len(z))
    return np.column_stack([HOUR[rows], (AUTH[rows] == top).astype(float), NNULL[rows], F22[rows], F25[rows],
                            z.std(1), xn])


def caruana(Z, yy, steps=60):
    L = Z.shape[1]; aucs = [roc_auc_score(yy, Z[:, j]) for j in range(L)]
    b = int(np.argmax(aucs)); cnt = np.zeros(L); cnt[b] = 1; cur = Z[:, b].copy(); k = 1
    best, best_cnt = aucs[b], cnt.copy()
    for _ in range(steps):
        cand = [roc_auc_score(yy, (cur * k + Z[:, j]) / (k + 1)) for j in range(L)]
        j = int(np.argmax(cand)); cur = (cur * k + Z[:, j]) / (k + 1); k += 1; cnt[j] += 1
        if cand[j] > best + 1e-7: best, best_cnt = cand[j], cnt.copy()
    return best_cnt / best_cnt.sum()


def fit_predict(arm, Zf, yf, Ze, Mf, Me):
    if arm == "car":
        w = caruana(Zf, yf); return Ze @ w, {"w": dict(zip(LEGS, w.round(4).tolist()))}
    if arm == "lr":
        m = LogisticRegression(C=1.0, max_iter=1000).fit(Zf, yf)
        return m.decision_function(Ze), {"coef": dict(zip(LEGS, m.coef_[0].round(4).tolist()))}
    if arm == "spl":
        st = SplineTransformer(n_knots=6, degree=3, knots="quantile", extrapolation="linear").fit(Zf)
        sc = StandardScaler().fit(st.transform(Zf))
        m = LogisticRegression(C=0.1, max_iter=2000).fit(sc.transform(st.transform(Zf)), yf)
        return m.decision_function(sc.transform(st.transform(Ze))), {}
    if arm in ("lgb", "lgbm", "res", "resm"):
        import lightgbm as lgb
        meta = arm in ("lgbm", "resm")
        Xf = np.column_stack([Zf, Mf]) if meta else Zf; Xe = np.column_stack([Ze, Me]) if meta else Ze
        mono = [1] * Zf.shape[1] + ([0] * Mf.shape[1] if meta else [])
        cat = [Zf.shape[1] + 3, Zf.shape[1] + 4] if meta else []
        if arm.startswith("res"):                    # residual on top of the fixed Caruana blend (init_score)
            w = caruana(Zf, yf); bf, be = Zf @ w, Ze @ w
            return _lgb_fit(lgb, Xf, yf, Xe, mono, cat, bf, be, lr=0.01, leaves=4)
        return _lgb_fit(lgb, Xf, yf, Xe, mono, cat)
    raise ValueError(arm)


def _lgb_fit(lgb, Xf, yf, Xe, mono, cat, bf=None, be=None, lr=0.03, leaves=7):
    if True:
        prm = dict(objective="binary", learning_rate=lr, num_leaves=leaves, min_data_in_leaf=2000, lambda_l2=10.0,
                   monotone_constraints=mono, monotone_constraints_method="advanced", feature_fraction=1.0,
                   bagging_fraction=1.0, num_threads=4, verbose=-1, seed=0, deterministic=True, force_row_wise=True,
                   cat_smooth=50, min_data_per_group=2000)
        cut = int(len(Xf) * 0.75)                    # inner time split for the round count: last 25% of the fit block
        ini = (lambda a, b: None) if bf is None else (lambda a, b: bf[a:b])
        dtr = lgb.Dataset(Xf[:cut], yf[:cut], categorical_feature=cat, init_score=ini(0, cut), free_raw_data=False)
        dva = lgb.Dataset(Xf[cut:], yf[cut:], categorical_feature=cat, init_score=ini(cut, len(Xf)), reference=dtr)
        m = lgb.train(prm, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
        it = max(m.best_iteration, 1 if bf is not None else 20)
        m = lgb.train(prm, lgb.Dataset(Xf, yf, categorical_feature=cat, init_score=ini(0, len(Xf))), it)
        s = m.predict(Xe, raw_score=True)
        return (s if be is None else s + be), {"rounds": it}


def quarters(ye, s, base):
    q = np.array_split(np.arange(len(ye)), 4)
    return [float(roc_auc_score(ye[i], s[i]) - roc_auc_score(ye[i], base[i])) for i in q]


out = {"legs": LEGS, "arms": ARMS, "schemes": {}}
for name, (fit_blocks, (fe, elo, ehi)) in SCHEMES.items():
    Zf = legs_block(fit_blocks); yf = np.concatenate([y[lo:hi] for _, lo, hi in fit_blocks])
    Ze = legs_block([(fe, elo, ehi)]); ye = y[elo:ehi]
    fit_end = fit_blocks[0][1]                           # meta stats from rows before the first fit block
    Mf, Me = meta_block(fit_blocks, Zf, fit_end), meta_block([(fe, elo, ehi)], Ze, fit_end)
    res = {"fit": [f"{f}[{lo},{hi})" for f, lo, hi in fit_blocks], "score": f"{fe}[{elo},{ehi})",
           "single": {l: float(roc_auc_score(ye, Ze[:, i])) for i, l in enumerate(LEGS)}, "arms": {}}
    base = None
    for arm in ARMS:
        t = time.time(); s, info = fit_predict(arm, Zf, yf, Ze, Mf, Me); a = float(roc_auc_score(ye, s))
        if arm == "car": base = s
        r = {"auc": a, **info, "sec": round(time.time() - t, 1)}
        if base is not None and arm != "car":
            r["d_car"] = a - res["arms"]["car"]["auc"]; r["d_quarters"] = quarters(ye, s, base)
        res["arms"][arm] = r
        print(f"{name} {arm:5s} auc {a:.5f}" + (f"  d_car {r['d_car']:+.5f}  q " + " ".join(f"{x:+.5f}" for x in r['d_quarters'])
                                                if "d_car" in r else "") + f"  {info}", flush=True)
    out["schemes"][name] = res

for arm in ARMS:
    if arm == "car" or "car" not in ARMS: continue
    d = {h: out["schemes"][h]["arms"][arm]["d_car"] for h in SCHEMES}
    keep = d["H1"] > 0 and d["H2"] > 0 and (d["H1"] + d["H2"]) / 2 >= 1e-4 and d["H3"] > 0
    out.setdefault("verdict", {})[arm] = {**d, "mean_H1H2": (d["H1"] + d["H2"]) / 2, "keep": keep}
    print(f"VERDICT {arm:5s} H1 {d['H1']:+.5f} H2 {d['H2']:+.5f} H3 {d['H3']:+.5f} -> {'KEEP' if keep else 'no'}")
tag = hashlib.sha1(json.dumps([ARMS, LEGS]).encode()).hexdigest()[:6]
(ROOT / "work/stack/results").mkdir(parents=True, exist_ok=True)
p = ROOT / f"work/stack/results/stack_{'-'.join(LEGS)}_{tag}.json"; p.write_text(json.dumps(out, indent=1))
print("saved", p.relative_to(ROOT), hashlib.sha256(p.read_bytes()).hexdigest()[:8])
