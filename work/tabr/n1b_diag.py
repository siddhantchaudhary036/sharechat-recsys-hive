"""N1b dataset diagnostics (CPU, free, 25 Nov): which numeric columns move WITHIN an entity over time, and do exact-entity,
past-only "growth" / "age" features carry signal on V2 beyond ctrl XGB, N1 XGB and the blend pool?

Stage A (profile, label-free except the V2 univariate AUC): for all 584 raw numeric columns (NUM_COLS; the other ~213
of the 797 ctrl-XGB features are embedding-derived blocks), on FIT rows [0, 1.15M):
  * within-entity SD / total SD for item (feature18), author (feature23), user (feature5)
  * variance decomposition on rows in (entity, clock-hour) cells with >= 3 rows:
      static = between-entity share, time = between-hour-within-entity share (noise-corrected), row = within-cell share
  * global hour share (variance of clock-hour means / total; flags global time/context columns)
  * within-item correlation with time (pooled, demeaned per item)
  * P(equal) for consecutive same-entity row pairs, dt < 15 min and dt >= 2 h (author: pairs of DIFFERENT items)
  * univariate AUC on all V2 rows
Stage B-E (features for V2 query rows from FIT-window history only, history row t_b <= t_q - 4 h, as N1b):
  item growth  d_last = own - item's most recent fit value >= 4 h earlier; d_mean = own - mean of those fit values;
               rate = d_last / gap_h; lr = log1p(own) - log1p(last) for non-negative columns
  author growth (same, keyed by author, for author-level time-varying columns)
  age          item / author: hours since first fit row, since last fit row (>= 4 h rule and any), log1p(n history)
  Each evaluated: univariate AUC (V2), logistic increment over base logit (fit V2 half 1, AUC half 2; as n3_probe.py,
  but inputs winsorised at the half-1 0.5/99.5 % quantiles), an XGB residual check (base logit as base_margin, depth 3),
  per-hour-bucket increments by 2-fold half cross-fit, and train/serve skew vs the same features on late FIT rows.
Output: work/tabr/results/n1b_diag.json (+ cache out/tabr/n1b_diag_profile.json for stage A).
Usage: python n1b_diag.py [A|all]
"""
import json, sys, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
F, CUT, EXCL = 1_150_000, 1_343_819, 4.0
OUTJ = ROOT / "work/tabr/results/n1b_diag.json"
CACHE = ROOT / "out/tabr/n1b_diag_profile.json"
T0 = time.time()


def P(*a):
    print(f"[{(time.time() - T0) / 60:5.1f}m]", *a, flush=True)


ART = json.load(open(ROOT / "out/sid/eda_artifacts.json")); NUM, STR, MED = ART["NUM_COLS"], ART["STR_COLS"], ART["num_medians"]
y = np.load(ROOT / "out/sid/y.npy").astype(np.float64); N = len(y); yv = y[F:]
t = np.load(ROOT / "out/sid/tr_tms.npy").astype(np.float64) / 3.6e6; t -= t[0]; tF = t[F - 1]
if len(sys.argv) > 1 and sys.argv[1] == "null":
    # Null calibration of the logistic-increment protocol: k pure N(0,1) columns, several seeds. Positives are 4.9 %,
    # so each extra LR coefficient adds ranking noise; family increments must be read against this size-matched floor.
    h1 = np.arange(F, N) < CUT
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    bz = {"ctrl_xgb": lg(np.load(ROOT / "out/tabr/n1/V2/ctrl_va.npy").astype(np.float64)),
          "pool": np.load(ROOT / "out/tabr/blend_pool_v2_logit.npy").astype(np.float64)}
    null = {}
    for b, z in bz.items():
        null[b] = {}
        for k, ns in ((1, 8), (3, 8), (5, 8), (7, 8), (13, 6), (31, 6), (61, 4), (121, 3)):
            d12, d21 = [], []
            for s in range(ns):
                Z = np.column_stack([z, np.random.default_rng(5000 + 100 * k + s).standard_normal((N - F, k))])
                for tr, te, acc in ((h1, ~h1, d12), (~h1, h1, d21)):
                    mu, sd = Z[tr].mean(0), Z[tr].std(0); Zs = (Z - mu) / sd
                    sc = LogisticRegression(max_iter=3000).fit(Zs[tr], yv[tr]).decision_function(Zs[te])
                    acc.append(roc_auc_score(yv[te], sc) - roc_auc_score(yv[te], z[te]))
            null[b][str(k)] = dict(n_seeds=ns, h1_to_h2_mean=float(np.mean(d12)), h1_to_h2_sd=float(np.std(d12)),
                                   h1_to_h2_min=float(np.min(d12)), h1_to_h2_max=float(np.max(d12)),
                                   h2_to_h1_mean=float(np.mean(d21)), h2_to_h1_sd=float(np.std(d21)))
            P("null", b, k, null[b][str(k)])
    R0 = json.loads(OUTJ.read_text()); R0["null_calibration"] = null; OUTJ.write_text(json.dumps(R0, indent=1)); P("null written")
    sys.exit(0)
Cd = np.load(ROOT / "out/sid/tr_codes.npy", mmap_mode="r")
ENT = {nm: np.asarray(Cd[:, STR.index(c)]).astype(np.int64) for nm, c in (("item", "feature18"), ("author", "feature23"), ("user", "feature5"))}
P("loading tr_num"); X = np.load(ROOT / "out/sid/tr_num.npy"); P("loaded", X.shape)


# ---------------------------------------------------------------- stage A: profile
def key_setup(k, other=None):
    """Precompute grouping structures for entity key k on fit rows."""
    kf = k[:F]; tf = t[:F]; K = kf.max() + 1
    n_e = np.bincount(kf, minlength=K); multi = n_e[kf] >= 2
    hb = np.floor(tf).astype(np.int64); _, cid = np.unique(kf * 128 + hb, return_inverse=True); n_c = np.bincount(cid)
    q = n_c[cid] >= 3                                                    # rows in (entity, hour) cells with >= 3 rows
    _, eq = np.unique(kf[q], return_inverse=True); _, cq = np.unique(cid[q], return_inverse=True)
    order = np.argsort(kf, kind="stable"); ks = kf[order]; same = ks[1:] == ks[:-1]
    a, b = order[:-1][same], order[1:][same]
    if other is not None:                                                # author: only pairs of different items
        d = other[:F][a] != other[:F][b]; a, b = a[d], b[d]
    dt = t[b] - t[a]
    tm = np.bincount(kf, weights=tf, minlength=K) / np.maximum(n_e, 1); rt = (tf - tm[kf])[multi]
    return dict(kf=kf, n_e=n_e, multi=multi, q=q, eq=eq, cq=cq, n_cq=np.bincount(cq), rt=rt,
                close=(a[dt < 0.25], b[dt < 0.25]), far=(a[dt >= 2], b[dt >= 2]),
                cov=dict(frac_multi=float(multi.mean()), frac_cells3=float(q.mean()), n_close=int((dt < 0.25).sum()), n_far=int((dt >= 2).sum())))


def col_stats(v, raw, S, with_corr):
    kf, multi = S["kf"], S["multi"]
    n_e = S["n_e"]; mu = np.bincount(kf, weights=v, minlength=len(n_e)) / np.maximum(n_e, 1)
    r = (v - mu[kf])[multi]; vm = v[multi]; tot = ((vm - vm.mean()) ** 2).sum()
    o = dict(sd_ratio=float(np.sqrt((r ** 2).sum() / tot)) if tot > 0 else 0.0)
    if with_corr:
        o["corr_t"] = float((r * S["rt"]).sum() / np.sqrt((r ** 2).sum() * (S["rt"] ** 2).sum() + 1e-30))
    vq = v[S["q"]]; eq, cq, n_cq = S["eq"], S["cq"], S["n_cq"]
    me = np.bincount(eq, weights=vq) / np.bincount(eq); mc = np.bincount(cq, weights=vq) / n_cq
    totq = ((vq - vq.mean()) ** 2).sum()
    if totq > 0:
        s_time = ((mc[cq] - me[eq]) ** 2).sum(); wc = (vq - mc[cq]) ** 2; s_row = wc.sum()
        noise = (np.bincount(cq, weights=wc) / (n_cq - 1)).sum()
        o.update(static=float(1 - (s_time + s_row) / totq), time=float(max(s_time - noise, 0) / totq), row=float(s_row / totq))
    else:
        o.update(static=1.0, time=0.0, row=0.0)
    for nm, (a, b) in (("peq_close", S["close"]), ("peq_far", S["far"])):
        xa, xb = raw[a], raw[b]; o[nm] = float(((xa == xb) | (np.isnan(xa) & np.isnan(xb))).mean()) if len(a) else None
    return o


def stage_a():
    P("stage A: key setup")
    SK = {"item": key_setup(ENT["item"]), "author": key_setup(ENT["author"], other=ENT["item"]), "user": key_setup(ENT["user"])}
    hb = np.floor(t[:F]).astype(np.int64); n_h = np.bincount(hb)
    prof = {"coverage": {k: s["cov"] for k, s in SK.items()}, "cols": {}}
    for j, c in enumerate(NUM):
        raw = np.asarray(X[:F, j], dtype=np.float64); nanf = float(np.isnan(raw).mean())
        v = np.where(np.isnan(raw), MED[j], raw)
        d = dict(nan_frac=nanf)
        tot = v.var()
        hm = np.bincount(hb, weights=v) / n_h; d["global_hour_share"] = float(((hm[hb] - v.mean()) ** 2).mean() / tot) if tot > 0 else 0.0
        for k, S in SK.items():
            d[k] = col_stats(v, raw, S, with_corr=(k != "user"))
        rv = np.asarray(X[F:, j], dtype=np.float64); rv = np.where(np.isnan(rv), np.nanmin(rv) - 1 if np.isfinite(rv).any() else 0, rv)
        d["auc_v2"] = float(roc_auc_score(yv, rv))
        prof["cols"][c] = d
        if j % 50 == 0: P("col", j, c, json.dumps(d)[:220])
    CACHE.write_text(json.dumps(prof)); P("stage A cached ->", CACHE)
    return prof


def decomp(v, S):
    """Absolute variance pieces on rows in (entity, hour) cells with >= 3 rows: between-entity, noise-corrected
    between-hour-within-entity, within-cell; plus the total."""
    vq = v[S["q"]]; eq, cq, n_cq = S["eq"], S["cq"], S["n_cq"]
    me = np.bincount(eq, weights=vq) / np.bincount(eq); mc = np.bincount(cq, weights=vq) / n_cq
    tot = ((vq - vq.mean()) ** 2).sum(); s_time = ((mc[cq] - me[eq]) ** 2).sum(); wc = (vq - mc[cq]) ** 2; s_row = wc.sum()
    noise = (np.bincount(cq, weights=wc) / (n_cq - 1)).sum()
    return tot, tot - s_time - s_row, max(s_time - noise, 0.0), s_row


def stage_a2(prof):
    """Robust (rank-transformed) profile: outliers / zero-inflation dominate raw variance shares. Adds per column:
    r_<key> = shares on fit-row ranks; time_resid = within-entity time share left after removing the global clock-hour
    mean of the rank (item-SPECIFIC change, not uniform drift / clock); peq_base = P(equal) for time-consecutive rows."""
    from scipy.stats import rankdata
    P("stage A2: key setup")
    SK = {"item": key_setup(ENT["item"]), "author": key_setup(ENT["author"], other=ENT["item"])}
    hb = np.floor(t[:F]).astype(np.int64); n_h = np.bincount(hb)
    for j, c in enumerate(NUM):
        raw = np.asarray(X[:F, j], dtype=np.float64); v = np.where(np.isnan(raw), MED[j], raw)
        r = rankdata(v) / len(v); rr = r - (np.bincount(hb, weights=r) / n_h)[hb]
        d = prof["cols"][c]
        d["peq_base"] = float(((raw[1:] == raw[:-1]) | (np.isnan(raw[1:]) & np.isnan(raw[:-1]))).mean())
        for k, S in SK.items():
            tot, st, tm, rw = decomp(r, S); _, _, tm2, _ = decomp(rr, S)
            d[f"r_{k}"] = dict(static=float(st / tot), time=float(tm / tot), row=float(rw / tot), time_resid=float(tm2 / tot)) if tot > 0 else \
                dict(static=1.0, time=0.0, row=0.0, time_resid=0.0)
        if j % 50 == 0: P("A2 col", j, c, d["r_item"], d["peq_base"])
    CACHE.write_text(json.dumps(prof)); P("stage A2 cached ->", CACHE)
    return prof


prof = json.loads(CACHE.read_text()) if CACHE.exists() else stage_a()
if "r_item" not in prof["cols"][NUM[0]]:
    prof = stage_a2(prof)
if len(sys.argv) > 1 and sys.argv[1] == "A":
    sys.exit(0)


# ---------------------------------------------------------------- stage A summary + candidate selection
cols = prof["cols"]
# fit-row univariate AUC (300k random fit rows): used for the predictive-weighted selection, so V2 labels never pick columns
_fs = np.sort(np.random.default_rng(3).choice(F, 300_000, replace=False))
for j, c in enumerate(NUM):
    v = np.asarray(X[_fs, j], np.float64); cols[c]["auc_fit"] = float(roc_auc_score(y[_fs], np.where(np.isnan(v), MED[j], v)))
P("fit-row AUCs done")
RI = lambda c: cols[c]["r_item"]; RA = lambda c: cols[c]["r_author"]
item_rank = sorted(NUM, key=lambda c: -RI(c)["time_resid"])
GROW = item_rank[:30]                                  # top-30 item-SPECIFIC time-varying columns (robust, rank-based)
GROWP = sorted(NUM, key=lambda c: -abs(cols[c]["auc_fit"] - .5) * np.sqrt(RI(c)["time_resid"]))[:30]   # predictive AND moving
CUR4 = ["feature418", "feature53", "feature430", "feature515"]       # N1b's current GROW list
# author-level time-varying columns: equal across DIFFERENT items of the same author within 15 min far above the base
# equality rate of time-consecutive rows, and moving over hours within the author (after removing the global clock)
alift = lambda c: (cols[c]["author"]["peq_close"] or 0) - cols[c]["peq_base"]
AGROW = sorted((c for c in NUM if alift(c) >= 0.3 and RA(c)["time_resid"] >= 0.01), key=lambda c: -RA(c)["time_resid"])[:15]


def row(c):
    d = cols[c]
    return dict(col=c, r_time_resid=RI(c)["time_resid"], r_time=RI(c)["time"], r_static=RI(c)["static"], r_row=RI(c)["row"],
                raw_sd_ratio=d["item"]["sd_ratio"], raw_time=d["item"]["time"], corr_t=d["item"]["corr_t"],
                peq_close=d["item"]["peq_close"], peq_far=d["item"]["peq_far"], peq_base=d["peq_base"],
                global_hour=d["global_hour_share"], auc_v2=d["auc_v2"], auc_fit=d["auc_fit"], nan=d["nan_frac"],
                user_static=d["user"]["static"], rank_time_resid=item_rank.index(c))


summary = dict(
    n_cols=len(NUM), coverage=prof["coverage"],
    class_counts={k: int(sum(1 for c in NUM if f(c))) for k, f in {
        "item_static(r_static>=.95)": lambda c: RI(c)["static"] >= 0.95,
        "item_specific_time_varying(r_time_resid>=.05)": lambda c: RI(c)["time_resid"] >= 0.05,
        "item_time_varying_incl_clock(r_time>=.05)": lambda c: RI(c)["time"] >= 0.05,
        "row_level(r_row>=.5)": lambda c: RI(c)["row"] >= 0.5,
        "clock_like(global_hour_share>=.5)": lambda c: cols[c]["global_hour_share"] >= 0.5,
        "author_level(peq lift>=.3)": lambda c: alift(c) >= 0.3,
        "user_static(raw user static>=.95)": lambda c: cols[c]["user"]["static"] >= 0.95}.items()},
    top30_time_varying=[row(c) for c in GROW], top30_predictive_moving=[row(c) for c in GROWP], cur4=[row(c) for c in CUR4],
    top30_by_raw_sd_ratio=[row(c) for c in sorted(NUM, key=lambda c: -cols[c]["item"]["sd_ratio"])[:30]],
    top20_auc_v2=[row(c) for c in sorted(NUM, key=lambda c: -abs(cols[c]["auc_v2"] - .5))[:20]],
    author_time_varying=[dict(col=c, r_author_time_resid=RA(c)["time_resid"], r_author_static=RA(c)["static"], r_author_row=RA(c)["row"],
                              peq_close_diff_item=cols[c]["author"]["peq_close"], peq_base=cols[c]["peq_base"],
                              r_item_static=RI(c)["static"], auc_v2=cols[c]["auc_v2"]) for c in AGROW])
P("GROW:", GROW); P("GROWP:", GROWP); P("AGROW:", AGROW)
RES = {"profile_summary": summary}

# ---------------------------------------------------------------- stage B-D: past-only entity features
LATE = np.where(t[:F] >= tF - (t[N - 1] - tF))[0]                     # last 13.2 h of the fit window (same span as V2)
LATE = np.sort(np.random.default_rng(0).choice(LATE, min(150_000, len(LATE)), replace=False))
QS = {"v2": np.arange(F, N), "late_fit": LATE}


def hist_index(key, q):
    """History = FIT rows of the same entity with t_b <= t_q - 4 h (pos); 'any' = strictly earlier fit rows (pa)."""
    kf = key[:F]; order = np.argsort(kf, kind="stable"); ks = kf[order]; ts = t[:F][order]; kb = ks * 1000.0 + ts
    kq, tq = key[q], t[q]
    start = np.searchsorted(ks, kq, side="left")
    pos = np.searchsorted(kb, kq * 1000.0 + tq - EXCL, side="right") - 1; ok = (pos >= start) & (pos >= 0)
    pa = np.searchsorted(kb, kq * 1000.0 + tq, side="left") - 1; oka = (pa >= start) & (pa >= 0)
    return dict(order=order, ts=ts, start=start, pos=np.where(ok, pos, 0), ok=ok, pa=np.where(oka, pa, 0), oka=oka, tq=tq)


def growth(H, q, clist, prefix):
    out = {}
    for c in clist:
        j = NUM.index(c); xs = np.asarray(X[:F, j], np.float64)[H["order"]]; own = np.asarray(X[q, j], np.float64)
        fin = np.isfinite(xs); cs = np.concatenate([[0.0], np.cumsum(np.where(fin, xs, 0.0))]); cn = np.concatenate([[0], np.cumsum(fin)])
        last = np.where(H["ok"], xs[H["pos"]], np.nan)
        s = cs[H["pos"] + 1] - cs[H["start"]]; n = cn[H["pos"] + 1] - cn[H["start"]]
        mean = np.where(H["ok"] & (n > 0), s / np.maximum(n, 1), np.nan)
        gap = H["tq"] - H["ts"][H["pos"]]
        out[f"{prefix}_dlast_{c}"] = own - last; out[f"{prefix}_dmean_{c}"] = own - mean
        out[f"{prefix}_rate_{c}"] = (own - last) / np.where(H["ok"], gap, np.nan)
        if np.nanmin(xs) >= 0: out[f"{prefix}_lr_{c}"] = np.log1p(np.maximum(own, 0)) - np.log1p(np.maximum(last, 0))
    return out


def age(H, prefix):
    tq = H["tq"]; ok, oka = H["ok"], H["oka"]; st = np.minimum(H["start"], F - 1)     # start == F for never-seen keys
    return {f"{prefix}_hashist": ok.astype(np.float64),
            f"{prefix}_age_first_h": np.where(ok, tq - H["ts"][st], np.nan),
            f"{prefix}_since_last4_h": np.where(ok, tq - H["ts"][H["pos"]], np.nan),
            f"{prefix}_logn4": np.where(ok, np.log1p(H["pos"] - H["start"] + 1), 0.0),
            f"{prefix}_since_last_any_h": np.where(oka, tq - H["ts"][H["pa"]], np.nan),
            f"{prefix}_logn_any": np.where(oka, np.log1p(H["pa"] - H["start"] + 1), 0.0)}


FEAT = {}
for qn, q in QS.items():
    Hi, Ha = hist_index(ENT["item"], q), hist_index(ENT["author"], q)
    f = {}; f.update(age(Hi, "item")); f.update(age(Ha, "author"))
    f.update(growth(Hi, q, sorted(set(GROW) | set(GROWP) | set(CUR4)), "ig")); f.update(growth(Ha, q, AGROW, "ag"))
    FEAT[qn] = f; P("features", qn, len(f))
    g = (Hi["tq"] - Hi["ts"][Hi["pos"]])[Hi["ok"]]
    RES.setdefault("coverage", {})[qn] = dict(item_hashist=float(Hi["ok"].mean()), item_any=float(Hi["oka"].mean()),
                                              author_hashist=float(Ha["ok"].mean()), author_any=float(Ha["oka"].mean()),
                                              item_gap_h_median=float(np.median(g)), item_gap_h_p90=float(np.quantile(g, 0.9)))
FV, FL = FEAT["v2"], FEAT["late_fit"]
# N1 neighbour-mean growth for comparison (video-space k10/k100 kNN means; V2 rows' neighbours are fit rows = past)
TOP = list(json.load(open(Path(r"~/AppData/Local/Temp/claude/a8e85003227cc401/1a756e8c-b74e-4690-b838-fb5e6747b6a7/scratchpad/1771ead8__V2.json")))["top_gain"])[:30]
VID = np.load(ROOT / "out/tabr/n1/V2/video.npy", mmap_mode="r")
for c in CUR4:
    own = np.asarray(X[F:, NUM.index(c)], np.float64)
    FV[f"nbr_dk10_{c}"] = own - np.asarray(VID[F:, TOP.index(c)], np.float64)
    FV[f"nbr_dk100_{c}"] = own - np.asarray(VID[F:, 31 + TOP.index(c)], np.float64)

# ---------------------------------------------------------------- evaluation helpers
h1 = np.arange(F, N) < CUT; tv = t[F:] - tF
lgt = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
BASES = {"ctrl_xgb": lgt(np.load(ROOT / "out/tabr/n1/V2/ctrl_va.npy").astype(np.float64)),
         "n1_xgb": lgt(np.load(ROOT / "out/tabr/n1/V2/n1_va.npy").astype(np.float64)),
         "pool": np.load(ROOT / "out/tabr/blend_pool_v2_logit.npy").astype(np.float64)}
NOISE = {f"noise{i}": np.random.default_rng(100 + i).standard_normal(N - F) for i in range(30)}


def mat(names, fit_mask):
    M = np.column_stack([FV[n] if n in FV else NOISE[n] for n in names]).astype(np.float64)
    M = np.where(np.isfinite(M), M, np.nan)
    lo = np.nanquantile(M[fit_mask], 0.005, axis=0); hi = np.nanquantile(M[fit_mask], 0.995, axis=0)
    M = np.clip(M, lo, hi); return np.where(np.isnan(M), 0.0, M)


def lr_incr(z, names, tr, te):
    Z = np.column_stack([z, mat(names, tr)]); mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-9; Z = (Z - mu) / sd
    m = LogisticRegression(max_iter=3000).fit(Z[tr], yv[tr]); s = m.decision_function(Z)
    return float(roc_auc_score(yv[te], s[te]) - roc_auc_score(yv[te], z[te])), s


def xgb_incr(z, names):
    import xgboost as xgb
    M = np.column_stack([FV[n] if n in FV else NOISE[n] for n in names]).astype(np.float32)
    idx = np.where(h1)[0]; k = int(len(idx) * 0.8); tr, es = idx[:k], idx[k:]; te = np.where(~h1)[0]
    d = {nm: xgb.DMatrix(M[r], label=yv[r], base_margin=z[r]) for nm, r in (("tr", tr), ("es", es), ("te", te))}
    p = dict(objective="binary:logistic", eval_metric="auc", max_depth=3, eta=0.05, subsample=0.8, colsample_bytree=0.8,
             min_child_weight=50, reg_lambda=10, tree_method="hist", nthread=8, seed=0)
    b = xgb.train(p, d["tr"], 600, evals=[(d["es"], "es")], early_stopping_rounds=60, verbose_eval=False)
    s = b.predict(d["te"], output_margin=True, iteration_range=(0, b.best_iteration + 1))
    return float(roc_auc_score(yv[te], s) - roc_auc_score(yv[te], z[te])), int(b.best_iteration)


def ug(v, yy):
    return float(roc_auc_score(yy, np.where(np.isfinite(v), v, np.nanmedian(v) if np.isfinite(v).any() else 0.0)))


AGE_I = [k for k in FV if k.startswith("item_")]; AGE_A = [k for k in FV if k.startswith("author_")]
FAM = {"noise30": list(NOISE), "item_age": AGE_I, "author_age": AGE_A,
       "cur4_dlast": [f"ig_dlast_{c}" for c in CUR4] + ["item_hashist"],
       "cur4_dmean": [f"ig_dmean_{c}" for c in CUR4] + ["item_hashist"],
       "cur4_nbr_k10": [f"nbr_dk10_{c}" for c in CUR4], "cur4_nbr_k100": [f"nbr_dk100_{c}" for c in CUR4],
       "grow30_dlast": [f"ig_dlast_{c}" for c in GROW] + ["item_hashist"],
       "grow30_dmean": [f"ig_dmean_{c}" for c in GROW] + ["item_hashist"],
       "grow30_rate": [f"ig_rate_{c}" for c in GROW] + ["item_hashist"],
       "grow30_lr": [f"ig_lr_{c}" for c in GROW if f"ig_lr_{c}" in FV] + ["item_hashist"],
       "growP_dlast": [f"ig_dlast_{c}" for c in GROWP] + ["item_hashist"],
       "growP_dmean": [f"ig_dmean_{c}" for c in GROWP] + ["item_hashist"],
       "growP_rate": [f"ig_rate_{c}" for c in GROWP] + ["item_hashist"],
       "growP_lr": [f"ig_lr_{c}" for c in GROWP if f"ig_lr_{c}" in FV] + ["item_hashist"],
       "author_grow": [k for k in FV if k.startswith("ag_dlast_") or k.startswith("ag_dmean_")] + ["author_hashist"]}
FAM["grow30_all"] = sorted(set(FAM["grow30_dlast"] + FAM["grow30_dmean"] + FAM["grow30_rate"] + FAM["grow30_lr"]))
FAM["growP_all"] = sorted(set(FAM["growP_dlast"] + FAM["growP_dmean"] + FAM["growP_rate"] + FAM["growP_lr"]))
FAM["all_entity"] = sorted(set(FAM["grow30_all"] + FAM["growP_all"] + FAM["item_age"] + FAM["author_age"] + FAM["author_grow"]
                               + FAM["cur4_dlast"] + FAM["cur4_dmean"]))
RES["families"] = {k: len(v) for k, v in FAM.items()}

# univariate AUC on V2 (+ late-fit rows = train/serve skew) and distribution shift
uni = {}
for n, v in FV.items():
    d = dict(auc_v2=ug(v, yv), cov_v2=float(np.isfinite(v).mean()))
    if n in FL:
        vl = FL[n]; d["auc_late_fit"] = ug(vl, y[LATE]); d["cov_late_fit"] = float(np.isfinite(vl).mean())
        sd = np.nanstd(v) + 1e-12; d["mean_shift_sd(v2-late)"] = float((np.nanmean(v) - np.nanmean(vl)) / sd)
        d["sd_ratio(v2/late)"] = float(np.nanstd(v) / (np.nanstd(vl) + 1e-12))
    uni[n] = d
RES["univariate"] = uni; P("univariate done")
# max |Spearman| of each entity feature with any raw column (is it already in the row?) on a 40k V2 sample
from scipy.stats import rankdata
sm = np.sort(np.random.default_rng(2).choice(N - F, 40_000, replace=False))
R = np.column_stack([rankdata(np.nan_to_num(np.asarray(X[F + sm, j], np.float64), nan=-1e30)) for j in range(len(NUM))])
R = (R - R.mean(0)) / (R.std(0) + 1e-9)
red = {}
for n in sorted(set(AGE_I + AGE_A + FAM["cur4_dlast"] + FAM["cur4_dmean"] + [f"ig_dlast_{c}" for c in GROW[:10] + GROWP[:10]])):
    v = FV[n][sm]; r = rankdata(np.where(np.isfinite(v), v, (np.nanmin(v) - 1) if np.isfinite(v).any() else 0.0))
    r = (r - r.mean()) / (r.std() + 1e-9); cc = np.abs(R.T @ r) / len(r); j = int(np.argmax(cc))
    red[n] = dict(max_abs_spearman=float(cc[j]), col=NUM[j])
RES["redundancy_with_raw"] = red; del R; P("redundancy done")
OUTJ.write_text(json.dumps(RES, indent=1))

# logistic increments (n3 protocol, both directions) + XGB residual check (base logit as base_margin)
inc = {}
for b, z in BASES.items():
    inc[b] = {"base_h2": float(roc_auc_score(yv[~h1], z[~h1])), "base_h1": float(roc_auc_score(yv[h1], z[h1]))}
    for fam, names in FAM.items():
        inc[b][fam] = dict(lr_h1_to_h2=lr_incr(z, names, h1, ~h1)[0], lr_h2_to_h1=lr_incr(z, names, ~h1, h1)[0])
    P(b, {k: round(v["lr_h1_to_h2"], 6) for k, v in inc[b].items() if isinstance(v, dict)})
for b in ("ctrl_xgb", "pool"):
    for fam in ("noise30", "item_age", "cur4_dlast", "grow30_all", "growP_all", "author_grow", "all_entity"):
        inc[b][fam]["xgb_h1_to_h2"], inc[b][fam]["xgb_iters"] = xgb_incr(BASES[b], FAM[fam])
    P(b, "xgb", {k: round(v["xgb_h1_to_h2"], 6) for k, v in inc[b].items() if isinstance(v, dict) and "xgb_h1_to_h2" in v})
RES["increments"] = inc; OUTJ.write_text(json.dumps(RES, indent=1))

# per-column increments (top-30 + cur4): [base, dlast, dmean, hashist]
pc = {}
for c in list(dict.fromkeys(GROW + GROWP + CUR4)):
    names = [f"ig_dlast_{c}", f"ig_dmean_{c}", "item_hashist"]
    pc[c] = {b: lr_incr(z, names, h1, ~h1)[0] for b, z in BASES.items()}
    pc[c].update(auc_dlast=uni[f"ig_dlast_{c}"]["auc_v2"], auc_dmean=uni[f"ig_dmean_{c}"]["auc_v2"], auc_own=cols[c]["auc_v2"])
RES["per_column"] = pc; P("per-column done"); OUTJ.write_text(json.dumps(RES, indent=1))

# decay by hour after fit end: 2-fold half cross-fit, increment per bucket; univariate AUC + coverage per bucket
BK = [(0, 2), (2, 5), (5, 9), (9, 14)]
dec = {}
for b in ("ctrl_xgb", "pool"):
    z = BASES[b]; dec[b] = {}
    for fam in ("noise30", "item_age", "cur4_dlast", "cur4_dmean", "grow30_dlast", "grow30_all", "growP_dlast", "growP_all",
                "author_grow", "all_entity"):
        s = np.empty(N - F)
        for tr, te in ((h1, ~h1), (~h1, h1)):
            s[te] = lr_incr(z, FAM[fam], tr, te)[1][te]
        dec[b][fam] = {f"h{lo}-{hi}": float(roc_auc_score(yv[m], s[m]) - roc_auc_score(yv[m], z[m]))
                       for lo, hi in BK for m in [(tv >= lo) & (tv < hi)]}
    P("decay", b, {k: {kk: round(vv, 5) for kk, vv in v.items()} for k, v in dec[b].items()})
dec["bucket_n"] = {f"h{lo}-{hi}": int(((tv >= lo) & (tv < hi)).sum()) for lo, hi in BK}
dec["univariate_by_bucket"] = {n: {f"h{lo}-{hi}": ug(FV[n][m], yv[m]) for lo, hi in BK for m in [(tv >= lo) & (tv < hi)]}
                               for n in dict.fromkeys(["item_hashist", "item_age_first_h", "item_since_last4_h", "item_since_last_any_h",
                                                       "item_logn_any", "author_since_last_any_h"]
                                                      + [f"ig_dlast_{c}" for c in CUR4] + [f"ig_dlast_{c}" for c in GROW[:5] + GROWP[:5]])}
dec["coverage_by_bucket"] = {f"h{lo}-{hi}": dict(item_hashist=float(FV["item_hashist"][m].mean()),
                                                 gap_median_h=float(np.nanmedian(FV["item_since_last4_h"][m])))
                             for lo, hi in BK for m in [(tv >= lo) & (tv < hi)]}
RES["decay"] = dec
OUTJ.write_text(json.dumps(RES, indent=1)); P("wrote", OUTJ)
