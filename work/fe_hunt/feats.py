"""Candidate feature arms for harness.py. make(arm) -> (fit_cols, val_cols, names, drop_names).
Every arm is row-local (computed from the row's own columns); any selection step uses fit rows + fit labels only."""
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from harness import rows, raw, COL, NUM, C

_cache = {}


def _raw(tag):
    if tag not in _cache:
        fit, val = rows(); _cache[tag] = raw(fit if tag == "fit" else val)
    return _cache[tag]


def _yfit(): return np.load(C / "y_fit.npy")


def _auc(y, x):
    m = np.isfinite(x)
    if m.sum() < 1000 or np.nanstd(x[m]) == 0: return 0.5
    a = roc_auc_score(y[m], x[m]); return max(a, 1 - a)


def both(fn):
    F = fn(*_raw("fit")); V = fn(*_raw("val")); return F, V


# ---- A1: Arsen's counter rates (7 window blocks) + trends + minute + missing count --------------------------------
RATE_SPEC = [(61, 73, 60), (74, 86, 73), (87, 99, 86), (100, 106, 99), (155, 168, 154), (168, 181, 167), (181, 189, 180)]


def arsen_fe(num, codes, emb, tms):
    f, nm = [], []
    for s, e, d in RATE_SPEC:
        for i in range(s, e):
            if f"feature{i}" in COL and f"feature{d}" in COL:
                f.append(num[:, COL[f"feature{i}"]] / (np.abs(num[:, COL[f"feature{d}"]]) + 1)); nm.append(f"rate_{i}_{d}")
    for i in range(60, 73):
        f.append(num[:, COL[f"feature{i}"]] / (np.abs(num[:, COL[f"feature{i + 13}"]]) + 1)); nm.append(f"trend_{i}_{i + 13}")
    f.append(((tms // 60000) % 60).astype(np.float32)); nm.append("minute")
    f.append(np.isnan(num).sum(1).astype(np.float32)); nm.append("missing_numeric")
    return np.column_stack(f), nm


# ---- A2: recovered denominators of stored-ratio columns -> n, k, smoothed rate -------------------------------------
def _recover(x, qmax=200):
    n = np.full(len(x), np.nan)
    for q in range(1, qmax + 1):
        hit = np.isnan(n) & np.isfinite(x) & (np.abs(x * q - np.round(x * q)) < 1e-4 * q); n[hit] = q
    return n


def denom(num, codes, emb, tms):
    import pandas as pd
    pr = pd.read_csv(C.parents[1] / "work/fe_hunt/results/probe.csv"); cols = pr[pr.lattice > 0.9].col.tolist()
    f, nm = [], []
    for c in cols:
        x = num[:, COL[c]].astype(np.float64); n = _recover(x); k = np.round(x * n)
        f += [n, k, (k + 1) / (n + 20)]; nm += [f"{c}_n", f"{c}_k", f"{c}_sm"]
    return np.column_stack(f), nm


# ---- A3: automated numerator/denominator pair discovery over count-like columns -------------------------------------
def _pairs():
    p = C / "pairs.json"
    if p.exists(): return json.loads(p.read_text())
    num = _raw("fit")[0]; y = _yfit(); s = np.random.default_rng(1).choice(len(num), 150_000, replace=False)
    X = num[s].astype(np.float64); ys = y[s]
    cnt = [j for j in range(X.shape[1]) if np.nanmin(X[:, j]) >= 0 and np.nanmean(np.abs(X[:, j] - np.round(X[:, j])) < 1e-6) > 0.99
           and np.nanstd(X[:, j]) > 0 and np.nanmax(X[:, j]) > 2]
    A = {j: _auc(ys, X[:, j]) for j in cnt}; Xc = np.nan_to_num(X[:, cnt], nan=0.0)
    cand = []
    for ai, a in enumerate(cnt):
        le = (Xc[:40_000, [ai]] <= Xc[:40_000]).mean(0)       # share of rows with a <= b, for every b
        for bi in np.where(le > 0.995)[0]:
            b = cnt[bi]
            if a == b or (Xc[:, ai] == Xc[:, bi]).mean() > 0.9 or (Xc[:, bi] > 0).mean() < 0.05: continue
            r = Xc[:, ai] / (Xc[:, bi] + 1); g = _auc(ys, r) - max(A[a], A[b])
            cand.append((g, NUM[a], NUM[b]))
    cand.sort(reverse=True); out = [(a, b, g) for g, a, b in cand[:80]]
    p.write_text(json.dumps(out)); print(f"pair discovery: {len(cnt)} count cols, {len(cand)} pairs, top {out[:5]}", flush=True)
    return out


def pair_ratio(num, codes, emb, tms):
    f, nm = [], []
    for a, b, _ in _pairs()[:60]:
        f.append(num[:, COL[a]] / (num[:, COL[b]] + 1)); nm.append(f"pr_{a}_{b}")
    return np.column_stack(f), nm


# ---- A4: velocity = top counters / age ------------------------------------------------------------------------------
def _top_counts(k=20):
    p = C / "topcnt.json"
    if p.exists(): return json.loads(p.read_text())
    num = _raw("fit")[0]; y = _yfit(); s = np.random.default_rng(2).choice(len(num), 150_000, replace=False); X = num[s].astype(np.float64)
    cnt = [j for j in range(X.shape[1]) if np.nanmin(X[:, j]) >= 0 and np.nanstd(X[:, j]) > 0 and np.nanmax(X[:, j]) > 2
           and np.nanmean(np.abs(X[:, j] - np.round(X[:, j])) < 1e-6) > 0.99 and NUM[j] not in ("feature57", "feature58", "feature59")]
    top = [NUM[j] for j in sorted(cnt, key=lambda j: -_auc(y[s], X[:, j]))[:k]]; p.write_text(json.dumps(top)); return top


def velocity(num, codes, emb, tms):
    now = tms.astype(np.float64) / 1000.0; f, nm = [], []
    for i in (57, 58, 59):
        r = num[:, COL[f"feature{i}"]].astype(np.float64); age_h = np.clip((now - np.where(r > 1e11, r / 1000, r)) / 3600, 0, None) + 1
        for c in _top_counts():
            f.append(num[:, COL[c]] / age_h); nm.append(f"vel_{c}_a{i}")
    return np.column_stack(f), nm


# =================================== deepening variants ===================================================
def _count_cols(X):
    return [j for j in range(X.shape[1]) if np.nanmin(X[:, j]) >= 0 and np.nanstd(X[:, j]) > 0 and np.nanmax(X[:, j]) > 2
            and np.nanmean(np.abs(X[:, j] - np.round(X[:, j])) < 1e-6) > 0.99 and NUM[j] not in ("feature57", "feature58", "feature59")]


def _resid():
    """In-sample residual y - p of a short base XGB on the fit rows (selection signal for 'what the model misses')."""
    p = C / "base_fit_resid.npy"
    if p.exists(): return np.load(p)
    import xgboost as xgb
    from harness import PARAMS
    Xf = np.load(C / "base_fit.npy"); y = _yfit(); d = xgb.DMatrix(Xf, label=y, missing=np.nan)
    b = xgb.train({**PARAMS, "seed": 0}, d, 80); r = (y - b.predict(d)).astype(np.float32); np.save(p, r); return r


def _rk(x):
    from scipy.stats import rankdata
    return rankdata(np.nan_to_num(x, nan=-1e9))


def _pairs_resid(le_min=0.98, k=200):
    """Pairs a <= b (share >= le_min) ranked by |rank corr with base residual| of a/(b+1), minus the best parent's."""
    p = C / f"pairs_resid_{le_min}.json"
    if p.exists(): return json.loads(p.read_text())
    num = _raw("fit")[0]; r = _resid(); s = np.random.default_rng(3).choice(len(num), 120_000, replace=False)
    X = num[s].astype(np.float64); rs = r[s]; rr = _rk(rs); cnt = _count_cols(X); Xc = np.nan_to_num(X[:, cnt], nan=0.0)
    def rc(v): return abs(np.corrcoef(_rk(v), rr)[0, 1])
    base = {j: rc(X[:, j]) for j in cnt}; cand = []
    for ai, a in enumerate(cnt):
        le = (Xc[:30_000, [ai]] <= Xc[:30_000]).mean(0)
        for bi in np.where(le >= le_min)[0]:
            b = cnt[bi]
            if a == b or (Xc[:, ai] == Xc[:, bi]).mean() > 0.9 or (Xc[:, bi] > 0).mean() < 0.05: continue
            cand.append((rc(Xc[:, ai] / (Xc[:, bi] + 1)) - max(base[a], base[b]), NUM[a], NUM[b]))
    cand.sort(reverse=True); out = [(a, b, g) for g, a, b in cand[:k]]
    p.write_text(json.dumps(out)); print(f"resid pair discovery: {len(cand)} pairs, top {out[:5]}", flush=True); return out


def _prior(pairs, num):
    return {(a, b): float(np.nanmean(num[:, COL[a]]) / (np.nanmean(num[:, COL[b]]) + 1e-9)) for a, b, _ in pairs}


def pr_family(src="uni", k=60, kind="plain", alpha=5.0):
    def fn(num, codes, emb, tms):
        pairs = (_pairs() if src == "uni" else _pairs_resid())[:k]; P = _prior(pairs, _raw("fit")[0]); f, nm = [], []
        for a, b, _ in pairs:
            x, d = num[:, COL[a]], num[:, COL[b]]
            if kind == "plain": f.append(x / (d + 1)); nm.append(f"pr_{a}_{b}")
            elif kind == "bayes": f.append((x + alpha * P[(a, b)]) / (d + alpha)); nm.append(f"prb_{a}_{b}")
            elif kind == "fail": f += [x / (d + 1), d - x]; nm += [f"pr_{a}_{b}", f"fail_{a}_{b}"]
        return np.column_stack(f), nm
    return fn


def denom_family(lat_min=0.9, qmax=200, parts=("n", "k", "sm"), alpha=20.0):
    def fn(num, codes, emb, tms):
        import pandas as pd
        pr = pd.read_csv(C.parents[1] / "work/fe_hunt/results/probe.csv"); cols = pr[pr.lattice > lat_min].col.tolist()
        f, nm = [], []
        for c in cols:
            x = num[:, COL[c]].astype(np.float64); n = _recover(x, qmax); k = np.round(x * n); p0 = float(np.nanmean(x))
            if "n" in parts: f.append(n); nm.append(f"{c}_n")
            if "k" in parts: f.append(k); nm.append(f"{c}_k")
            if "sm" in parts: f.append((k + alpha * p0) / (n + alpha)); nm.append(f"{c}_sm{alpha:g}")
            if "wl" in parts:   # Wilson lower bound (z=1): pessimistic rate for small n
                ph = k / np.maximum(n, 1); z = 1.0
                f.append((ph + z * z / (2 * n) - z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))) / (1 + z * z / n)); nm.append(f"{c}_wl")
        return np.column_stack(f), nm
    return fn


def vel_family(k=20, ages=(57, 58, 59), tf="lin"):
    def fn(num, codes, emb, tms):
        now = tms.astype(np.float64) / 1000.0; f, nm = [], []
        top = _top_counts(max(k, 20))[:k] if k <= 20 else _top_counts_k(k)
        for i in ages:
            r = num[:, COL[f"feature{i}"]].astype(np.float64); age_h = np.clip((now - np.where(r > 1e11, r / 1000, r)) / 3600, 0, None)
            den = age_h + 1 if tf == "lin" else np.log1p(age_h) + 1 if tf == "log" else np.sqrt(age_h) + 1
            for c in top: f.append(num[:, COL[c]] / den); nm.append(f"vel{tf}_{c}_a{i}")
        return np.column_stack(f), nm
    return fn


def _top_counts_k(k):
    p = C / f"topcnt_{k}.json"
    if p.exists(): return json.loads(p.read_text())
    num = _raw("fit")[0]; y = _yfit(); s = np.random.default_rng(2).choice(len(num), 150_000, replace=False); X = num[s].astype(np.float64)
    top = [NUM[j] for j in sorted(_count_cols(X), key=lambda j: -_auc(y[s], X[:, j]))[:k]]; p.write_text(json.dumps(top)); return top


ARMS = {"arsen_fe": arsen_fe, "denom": denom, "pair_ratio": pair_ratio, "velocity": velocity,
        # ratio discovery, deep
        "pr_uni30": pr_family("uni", 30), "pr_uni80": pr_family("uni", 80), "pr_bayes60": pr_family("uni", 60, "bayes"),
        "pr_fail60": pr_family("uni", 60, "fail"), "pr_res60": pr_family("res", 60), "pr_res120": pr_family("res", 120),
        "pr_res200": pr_family("res", 200), "pr_res30": pr_family("res", 30), "pr_res15": pr_family("res", 15), "pr_res45": pr_family("res", 45), "pr_res60b": pr_family("res", 60, "bayes"),
        # denominators, deep
        "dn_sm": denom_family(parts=("sm",)), "dn_nk": denom_family(parts=("n", "k")), "dn_n": denom_family(parts=("n",)),
        "dn_wide": denom_family(lat_min=0.5, qmax=500), "dn_wide_nk": denom_family(lat_min=0.5, qmax=500, parts=("n", "k")), "dn_wl": denom_family(parts=("n", "k", "wl")),
        "dn_sm5": denom_family(parts=("sm",), alpha=5.0), "dn_sm80": denom_family(parts=("sm",), alpha=80.0),
        # velocity, deep
        "vel_log": vel_family(tf="log"), "vel_sqrt": vel_family(tf="sqrt"), "vel_k10": vel_family(k=10), "vel_k40": vel_family(k=40),
        "vel_a57": vel_family(ages=(57,)), "vel_a58": vel_family(ages=(58,)), "vel_a59": vel_family(ages=(59,))}
DROPS = {"nocycle": [f"feature{i}" for i in range(255, 287)]}


def make(arm):
    if arm in DROPS: return None, None, [], DROPS[arm]
    (F, nm), (V, _) = both(ARMS[arm]); F[~np.isfinite(F)] = np.nan; V[~np.isfinite(V)] = np.nan
    return F, V, nm, []
