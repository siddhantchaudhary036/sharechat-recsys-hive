"""N1b core (pure functions, no Modal) - every change from work/tabr/reports/N1b neighbour feature improvements.md.

Same 124 N1 columns (top-30 1771ead8 gain columns averaged over k=10/100 neighbours in user / video emb PCA-32 cosine
space + 4 mean-sim columns, names n1_{space}_k{k}_{col}), so any delta comes from the bank rule alone.
Bank = fit rows [0, F) (time-sorted). Valid / test rows ALWAYS use the serving rule: bank rows older than t - 4 h.
  rule A ("past"):    fit rows also use t - 4 h.
  rule B ("past-H"):  fit rows use t - L, L = 4 + u * (min(72, t - t_start - 2) - 4), u ~ U(0, 1) fixed seed per row
                      (72 h = train span; no test rows or test statistics are read).
Fixes in every arm: NaN-aware neighbour means (old N1 used nan_to_num(0).mean); null embeddings (all-zero vectors,
0.54% user / 0.02% video) are masked out of the bank and their own space's features are NaN.
No neighbour-age / growth columns in A or B (age is saved for diagnostics only). Arm C = a rule + own - video k10
neighbour mean for GROW6 (NaN-aware).
Pseudo-horizon fold: fixed boosters, V2 rows' features rebuilt with the bank cut at fit_end - L (L = 12/24/36 h, plus a
fixed-width 23 h bank at L = 36); L = 0 equals the arm's own valid features. Step 0 does the same for the shipped
N1 via its saved prune boosters in LEGACY mode (old keys, old nan_to_num mean, no null masking) to reproduce N1.
Compliance: train rows only in every bank; a row's cut comes from its own timestamp; request_id never read.
"""
import json, os, time
import numpy as np

KS = (10, 100); TOP_N = 30; EXCL_H = 4.0; MIN_PAST = 200; L_MAX = 72.0; PH_LS = (12, 24, 36); PH_W = 23.0
GROW6 = ["feature416", "feature417", "feature428", "feature429", "feature430", "feature418"]
SHIFT_COLS = ["feature418", "feature53", "feature430", "feature515"]
USED = ["n1_video_k10_feature54", "n1_video_k100_feature54", "n1_video_k10_feature418", "n1_video_k10_feature53",
        "n1_user_k100_latent_u6_v3", "n1_video_k10_feature515", "n1_video_k10_feature430", "n1_video_k100_feature515"]
SIMS = [f"n1_{s}_k{k}_sim" for s in ("user", "video") for k in KS]
SPACES = {"user": (0, 224), "video": (224, 448)}


def keys(E, lo, hi, F, legacy=False):
    """PCA-32 cosine keys of one embedding side. legacy = exactly N1's pca_keys (sample may include null rows, null
    rows keep their (identical) key). New mode: PCA fit on non-null sample rows, null rows -> zero key + masked."""
    A = np.nan_to_num(np.asarray(E[:, lo:hi], dtype=np.float32))
    null = ~(A != 0).any(1)
    smp = np.random.default_rng(0).choice(F, min(200_000, F), replace=False)
    if not legacy:
        smp = smp[~null[smp]]
    mu = A[smp].mean(0); _, _, vt = np.linalg.svd(A[smp] - mu, full_matrices=False)
    Z = (A - mu) @ vt[:32].T; Z = (Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)).astype(np.float32)
    if not legacy:
        Z[null] = 0.0
    return Z, null


def hi_before(tb, tcut):
    """number of bank rows strictly older than tcut (tb sorted ascending)."""
    return np.searchsorted(tb, tcut, side="left").astype(np.int64)


def lag_B(t, t0, seed=20261125):
    u = np.random.default_rng(seed).random(len(t))
    span = np.minimum(L_MAX, t - t0 - 2.0)
    return np.maximum(EXCL_H, EXCL_H + u * (span - EXCL_H))


def rule_bounds(rule, t, F):
    """lo / hi bank-index bounds for every train row (fit rows by rule, valid rows by the serving rule)."""
    tfit = t[:F]; hi = hi_before(tfit, t - EXCL_H)
    if rule == "B":
        L = lag_B(t[:F], tfit[0]); hi[:F] = hi_before(tfit, t[:F] - L)
    elif rule != "A":
        raise ValueError(rule)
    return np.zeros(len(t), np.int64), hi


def ph_bounds(tq, tfit, L, width=None):
    """valid queries, bank cut at fit_end - L (L = 0 reproduces the serving rule)."""
    cut = tfit[-1] + 1e-6 - L
    hi = np.minimum(hi_before(tfit, tq - EXCL_H), hi_before(tfit, np.full(len(tq), cut)))
    lo = np.zeros(len(tq), np.int64) if width is None else hi_before(tfit, np.full(len(tq), cut - width))
    return lo, hi


def knn_window(Zq, lo, hi, Zb, Xb, dev, null_q=None, null_b=None, legacy=False, tq=None, tb=None, ks=KS,
               min_past=MIN_PAST, CH=1024, f64=False, log=print):
    """Per query: top-k bank rows by cosine among bank indices [lo, hi) (null bank rows masked unless legacy).
    Returns (feats (nq, len(ks)*(C+1)) float32: per k the C neighbour means then the mean sim; age_k10 (nq,) or None).
    Queries with hi - lo < min_past, or a null key (new mode), get NaN."""
    import torch
    nq, C, kmax = len(Zq), Xb.shape[1], max(ks)
    out = np.full((nq, len(ks) * (C + 1)), np.nan, np.float32)
    age = np.full(nq, np.nan, np.float32) if tq is not None else None
    dt = torch.float64 if f64 else torch.float32
    Zbt = torch.as_tensor(np.ascontiguousarray(Zb), device=dev, dtype=dt); Xbt = torch.as_tensor(np.ascontiguousarray(Xb), device=dev)
    tbt = torch.as_tensor(tb, device=dev, dtype=torch.float64) if tq is not None else None
    ar = torch.arange(len(Zb), device=dev)
    nullb = torch.as_tensor(null_b, device=dev) if (null_b is not None and not legacy) else None
    ok = (np.asarray(hi) - np.asarray(lo)) >= min_past
    if null_q is not None and not legacy:
        ok &= ~np.asarray(null_q)
    rows = np.flatnonzero(ok); t0 = time.time()
    for s in range(0, len(rows), CH):
        r = rows[s:s + CH]
        q = torch.as_tensor(Zq[r], device=dev, dtype=dt)
        lt = torch.as_tensor(lo[r], device=dev); ht = torch.as_tensor(hi[r], device=dev)
        sim = q @ Zbt.T
        bad = (ar[None, :] < lt[:, None]) | (ar[None, :] >= ht[:, None])
        if nullb is not None:
            bad |= nullb[None, :]
        sim.masked_fill_(bad, -9.0); del bad
        v, idx = torch.topk(sim, kmax, dim=1); del sim
        valid = v > -8.0; vf = v.float(); cols = []
        for k in ks:
            g = Xbt[idx[:, :k]]
            if legacy:                                                   # N1 exactly (bug kept on purpose)
                cols.append(torch.nan_to_num(g, nan=0.0).mean(1)); cols.append(vf[:, :k].mean(1, keepdim=True))
            else:
                g = torch.where(valid[:, :k, None], g, torch.full_like(g, float("nan")))
                cols.append(torch.nanmean(g, 1))
                cols.append(torch.nanmean(torch.where(valid[:, :k], vf[:, :k], torch.full_like(vf[:, :k], float("nan"))), 1, keepdim=True))
        out[r] = torch.cat(cols, 1).float().cpu().numpy()
        if age is not None:
            tqq = torch.as_tensor(tq[r], device=dev, dtype=torch.float64)
            a = tqq[:, None] - tbt[idx[:, :ks[0]]]
            a = torch.where(valid[:, :ks[0]], a, torch.full_like(a, float("nan")))
            age[r] = torch.nanmean(a, 1).float().cpu().numpy()
        if s % (CH * 200) == 0:
            log(f"  knn {s}/{len(rows)} {(time.time() - t0) / 60:.1f} min")
    return out, age


def col_names(space, cols, ks=KS):
    nm = []
    for k in ks:
        nm += [f"n1_{space}_k{k}_{c}" for c in cols] + [f"n1_{space}_k{k}_sim"]
    return nm


def select(mat, names, keep):
    idx = [names.index(n) for n in keep]
    return mat[:, idx]


def _cached(path, fn):
    if os.path.exists(path):
        return np.load(path)
    a = fn(); np.save(path + ".tmp.npy", a); os.replace(path + ".tmp.npy", path); return a


def shift_stats(mat_video, names_video, X, names, F, va, cols=SHIFT_COLS, n_fit=300_000):
    """fit-vs-valid standardised mean of (video k10 neighbour mean - own) per column (report pass check <= 0.01 SD)."""
    rng = np.random.default_rng(0); fs = np.sort(rng.choice(F, min(n_fit, F), replace=False)); res = {}
    for c in cols:
        if c not in names or f"n1_video_k10_{c}" not in names_video:
            continue
        own = X[:, names.index(c)].astype(np.float64); nb = mat_video[:, names_video.index(f"n1_video_k10_{c}")].astype(np.float64)
        d = nb - own; sd = np.nanstd(own[fs]) or 1.0
        res[c] = dict(fit=float(np.nanmean(d[fs]) / sd), valid=float(np.nanmean(d[va]) / sd))
        res[c]["shift_sd"] = res[c]["valid"] - res[c]["fit"]
    return res


def _predict(boosters, X, names, cats, iters):
    import xgboost as xgb
    ft = ["c" if c else "q" for c in cats]
    dm = xgb.DMatrix(X, feature_names=names, feature_types=ft, enable_categorical=any(cats))
    return np.mean([b.predict(dm, iteration_range=(0, it)) for b, it in zip(boosters, iters)], 0)


def run_core(D, cfg, params, S, E, gain_order, out_dir, dev, mode="v2", prune_dir=None, c_rule="B", log=print):
    """mode: 'step0' (prune pseudo-horizon only) | 'v2' (arms A, B + pseudo-horizon + step0 if prune_dir) | 'armC'.
    D = sid _prepare dict (X, names, cats, y, tms ms, fit, va, F, w, ...). Writes everything under out_dir."""
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score
    os.makedirs(out_dir, exist_ok=True)
    F, va = D["F"], D["va"]; t = D["tms"].astype(np.float64) / 3.6e6; tfit = t[:F]; tq = t[va]; yv = D["y"][va]
    assert (np.diff(tfit) >= 0).all(), "fit rows must be time-sorted"
    top = [n for n in gain_order if n in D["names"]][:TOP_N]
    cols_all = top + [g for g in GROW6 if g in D["names"] and g not in top]
    ci = [D["names"].index(c) for c in cols_all]
    Xc = np.ascontiguousarray(D["X"][:, ci]); Xc_fit = Xc[:F]
    std_names = {s: col_names(s, top) for s in SPACES}; all_names = {s: col_names(s, cols_all) for s in SPACES}
    summary_p = f"{out_dir}/summary_{mode}.json"
    summary = json.load(open(summary_p)) if os.path.exists(summary_p) else {}

    def save_summary():
        json.dump(summary, open(summary_p, "w"), indent=1, default=float)

    ph_keys = [f"L{L}" for L in PH_LS] + [f"L{PH_LS[-1]}w{int(PH_W)}"]

    def ph_list():
        out = []
        for L in PH_LS:
            out.append((f"L{L}", L, None))
        out.append((f"L{PH_LS[-1]}w{int(PH_W)}", PH_LS[-1], PH_W))
        return out

    # ---- step 0: shipped N1 (prune boosters) under the pseudo-horizon, legacy features ----
    if prune_dir and mode in ("step0", "v2"):
        pj = json.load(open(f"{prune_dir}/prune.json"))
        bst = [xgb.Booster(model_file=f"{prune_dir}/prune_s{s}.ubj") for s in (0, 1)]
        iters = [r["best_iter"] for r in pj["runs"]]
        lnames = {s: col_names(s, top) for s in SPACES}
        keep = {s: [n for n in lnames[s] if n in USED or n in SIMS] for s in SPACES}
        names_p = D["names"] + keep["user"] + keep["video"]; cats_p = list(D["cats"]) + [False] * (len(keep["user"]) + len(keep["video"]))
        Xtop_fit = np.ascontiguousarray(D["X"][:F][:, [D["names"].index(c) for c in top]])
        res0 = summary.get("step0", {}); KL = {}
        for key, L, w in [("L0", 0, None)] + ph_list():
            if key in res0:
                continue
            add = []
            for s, (lo_e, hi_e) in SPACES.items():
                def comp(s=s, lo_e=lo_e, hi_e=hi_e, L=L, w=w):
                    if s not in KL:
                        KL[s] = keys(E, lo_e, hi_e, F, legacy=True)[0]
                    Z = KL[s]; lo, hi = ph_bounds(tq, tfit, L, w)
                    return knn_window(Z[va], lo, hi, Z[:F], Xtop_fit, dev, legacy=True, log=log)[0]
                m = _cached(f"{out_dir}/step0_{key}_{s}.npy", comp)
                add.append(select(m, lnames[s], keep[s]))
            p = _predict(bst, np.hstack([D["X"][va]] + add), names_p, cats_p, iters)
            np.save(f"{out_dir}/step0_prune_{key}.npy", p.astype(np.float32))
            res0[key] = float(roc_auc_score(yv, p)); log("step0 prune", key, res0[key])
            if key == "L0" and os.path.exists(f"{prune_dir}/prune_va.npy"):
                ref = np.load(f"{prune_dir}/prune_va.npy")
                res0["L0_vs_saved_maxdiff"] = float(np.abs(p - ref).max()); res0["L0_saved_auc"] = float(roc_auc_score(yv, ref))
                log("step0 sanity: |L0 - saved prune preds| max", res0["L0_vs_saved_maxdiff"])
            summary["step0"] = res0; save_summary()
        if mode == "step0":
            return summary

    # ---- shared keys (new mode) ----
    KZ = {s: keys(E, lo_e, hi_e, F, legacy=False) for s, (lo_e, hi_e) in SPACES.items()}

    def rule_mats(rule):
        mats, ages = {}, {}
        for s in SPACES:
            Z, null = KZ[s]
            def comp(s=s, Z=Z, null=null):
                lo, hi = rule_bounds(rule, t, F)
                f, a = knn_window(Z, lo, hi, Z[:F], Xc_fit, dev, null_q=null, null_b=null[:F], tq=t, tb=tfit, log=log)
                np.save(f"{out_dir}/rule{rule}_{s}_age.npy", a); return f
            mats[s] = _cached(f"{out_dir}/rule{rule}_{s}.npy", comp)
        return mats

    def ph_mats(key, L, w):                     # serving-rule valid features with a stale bank (shared by all arms)
        mats = {}
        for s in SPACES:
            Z, null = KZ[s]
            def comp(s=s, Z=Z, null=null):
                lo, hi = ph_bounds(tq, tfit, L, w)
                return knn_window(Z[va], lo, hi, Z[:F], Xc_fit, dev, null_q=null[va], null_b=null[:F], log=log)[0]
            mats[s] = _cached(f"{out_dir}/ph_{key}_{s}.npy", comp)
        return mats

    def arm_add(arm_kind, mats, Xo):
        """mats rows must align with Xo rows (all train rows for training, valid rows for pseudo-horizon scoring)."""
        add = [select(mats[s], all_names[s], std_names[s]) for s in SPACES]
        names = std_names["user"] + std_names["video"]
        if arm_kind == "C":
            for g in GROW6:
                if g in D["names"]:
                    own = Xo[:, D["names"].index(g)]; nb = mats["video"][:, all_names["video"].index(f"n1_video_k10_{g}")]
                    add.append((own - nb)[:, None].astype(np.float32)); names = names + [f"n1b_grow_{g}"]
        return add, names

    def train(arm, add, add_names):
        rp = f"{out_dir}/{arm}.json"
        if os.path.exists(rp):
            r = json.load(open(rp)); log("skip", arm, r["auc"]); return r
        Da = dict(D); Da["X"] = np.hstack([D["X"]] + add); Da["names"] = D["names"] + add_names
        Da["cats"] = list(D["cats"]) + [False] * len(add_names)
        dtr, dva = S._dmats(Da, cfg, params); runs, preds = [], []
        for sd in cfg.get("seeds", [0, 1]):
            r, pv, b = S._fit_one(Da, cfg, params, dtr, dva, sd); runs.append(r); preds.append(pv); log(arm, r)
            b.save_model(f"{out_dir}/{arm}_s{sd}.ubj")
        pm = np.mean(preds, 0); g = b.get_score(importance_type="total_gain"); tot = sum(g.values()) or 1
        r = dict(arm=arm, auc=float(roc_auc_score(yv, pm)), runs=runs, n_feat=len(Da["names"]), names=Da["names"],
                 cats=[bool(c) for c in Da["cats"]], n1_gain_share=float(sum(v for k, v in g.items() if k.startswith("n1")) / tot))
        np.save(f"{out_dir}/{arm}_va.npy", pm.astype(np.float32)); json.dump(r, open(rp, "w")); return r

    def ph_score(arm, kind):
        r = json.load(open(f"{out_dir}/{arm}.json")); res = summary.setdefault("ph", {}).setdefault(arm, {"L0": r["auc"]})
        bst = [xgb.Booster(model_file=f"{out_dir}/{arm}_s{sd}.ubj") for sd in cfg.get("seeds", [0, 1])]
        iters = [x["best_iter"] for x in r["runs"]]
        for key, L, w in [("L0chk", 0, None)] + ph_list():
            if key in res:
                continue
            mats = ph_mats("L0" if key == "L0chk" else key, L, w)
            add, names = arm_add(kind, mats, D["X"][va])
            p = _predict(bst, np.hstack([D["X"][va]] + add), D["names"] + names, r["cats"], iters)
            np.save(f"{out_dir}/ph_{arm}_{key}.npy", p.astype(np.float32))
            res[key] = float(roc_auc_score(yv, p)); log("ph", arm, key, res[key])
            if key == "L0chk":
                res["L0chk_maxdiff_vs_va"] = float(np.abs(p - np.load(f"{out_dir}/{arm}_va.npy")).max())
            save_summary()

    arms = {"v2": [("A_past", "A", "std"), ("B_pastH", "B", "std")], "armC": [(f"C_grow_{c_rule}", c_rule, "C")]}[mode]
    for arm, rule, kind in arms:
        mats = rule_mats(rule)
        if mode == "v2" and f"shift_{rule}" not in summary:
            summary[f"shift_{rule}"] = shift_stats(mats["video"], all_names["video"], D["X"], D["names"], F, va)
            a = np.load(f"{out_dir}/rule{rule}_video_age.npy")
            summary[f"age_{rule}"] = dict(fit_p50=float(np.nanmedian(a[:F])), fit_p90=float(np.nanpercentile(a[:F], 90)),
                                          valid_p50=float(np.nanmedian(a[va])), nan_fit=float(np.isnan(a[:F]).mean()))
            save_summary()
        add, names = arm_add("C" if kind == "C" else "std", mats, D["X"])
        summary.setdefault("arms", {})[arm] = {k: v for k, v in train(arm, add, names).items() if k not in ("names", "cats")}
        save_summary(); del add
        ph_score(arm, "C" if kind == "C" else "std")
    vs = rule_mats("A")["video"][va] if mode == "v2" else None
    if vs is not None:
        np.save(f"{out_dir}/v2_video_k10_sim.npy", vs[:, all_names["video"].index("n1_video_k10_sim")].astype(np.float32))
    save_summary(); return summary


# ---------------- FULL fit (test predictions) ----------------
def keys_tr_te(Etr, Ete, lo, hi, n_fit_sample=200_000):
    """New-mode keys for a full fit: PCA on a non-null sample of ALL train rows, applied to train and test."""
    A = np.nan_to_num(np.asarray(Etr[:, lo:hi], dtype=np.float32)); ntr = ~(A != 0).any(1)
    smp = np.random.default_rng(0).choice(len(A), min(n_fit_sample, len(A)), replace=False); smp = smp[~ntr[smp]]
    mu = A[smp].mean(0); _, _, vt = np.linalg.svd(A[smp] - mu, full_matrices=False); P = vt[:32].T

    def proj(M, null):
        Z = (M - mu) @ P; Z = (Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)).astype(np.float32); Z[null] = 0.0; return Z
    Ztr = proj(A, ntr); del A
    B = np.nan_to_num(np.asarray(Ete[:, lo:hi], dtype=np.float32)); nte = ~(B != 0).any(1); Zte = proj(B, nte)
    return Ztr, ntr, Zte, nte


def run_full_core(Xtr, Xte, names, cats, y, ttr_h, tte_h, Etr, Ete, ids, gain_order, cfg, params, rule, rounds,
                  out_dir, dev, kind="std", log=print):
    """Bank = ALL train rows (time-sorted). Train rows: rule A / B (as on V2, over the whole train span). Test rows:
    serving rule (train rows older than t - 4 h), float64 search + a batch-independence assert. XGB at fixed rounds,
    seeds from cfg; boosters + per-seed test preds + n1b.csv (id, watched) + n1b_full.json under out_dir."""
    import xgboost as xgb
    os.makedirs(out_dir, exist_ok=True); N = len(y); t0 = time.time()
    assert (np.diff(ttr_h) >= 0).all()
    top = [n for n in gain_order if n in names][:TOP_N]
    cols_all = top + ([g for g in GROW6 if g in names and g not in top] if kind == "C" else [])
    ci = [names.index(c) for c in cols_all]; Xc = np.ascontiguousarray(Xtr[:, ci])
    std = {s: col_names(s, top) for s in SPACES}; alln = {s: col_names(s, cols_all) for s in SPACES}
    add_tr, add_te, add_names, chk = [], [], [], {}
    for s, (lo_e, hi_e) in SPACES.items():
        Ztr, ntr, Zte, nte = keys_tr_te(Etr, Ete, lo_e, hi_e)
        mtr = _cached(f"{out_dir}/tr_{rule}_{kind}_{s}.npy", lambda: knn_window(
            Ztr, *rule_bounds(rule, ttr_h, N), Ztr, Xc, dev, null_q=ntr, null_b=ntr, log=log)[0])
        lo_t = np.zeros(len(Zte), np.int64); hi_t = hi_before(ttr_h, tte_h - EXCL_H)
        mte = _cached(f"{out_dir}/te_{kind}_{s}.npy", lambda: knn_window(
            Zte, lo_t, hi_t, Ztr, Xc, dev, null_q=nte, null_b=ntr, f64=True, CH=512, log=log)[0])
        sub = np.arange(0, len(Zte), max(1, len(Zte) // 512))[:512][::-1].copy()
        c, _ = knn_window(Zte[sub], lo_t[sub], hi_t[sub], Ztr, Xc, dev, null_q=nte[sub], null_b=ntr, f64=True, CH=97, log=log)
        chk[s] = float(np.nanmax(np.abs(c - mte[sub]))) if np.isfinite(c).any() else 0.0
        assert np.array_equal(np.isnan(c), np.isnan(mte[sub])) and chk[s] < 1e-4, (s, chk[s])
        log(s, "test batch-independence max|diff|", chk[s])
        add_tr.append(select(mtr, alln[s], std[s])); add_te.append(select(mte, alln[s], std[s])); add_names += std[s]
        del Ztr, Zte
    if kind == "C":
        for g in GROW6:
            if g in names:
                j = alln["video"].index(f"n1_video_k10_{g}")
                add_tr.append((Xtr[:, names.index(g)] - _cached(f"{out_dir}/tr_{rule}_{kind}_video.npy", None)[:, j])[:, None])
                add_te.append((Xte[:, names.index(g)] - _cached(f"{out_dir}/te_{kind}_video.npy", None)[:, j])[:, None])
                add_names.append(f"n1b_grow_{g}")
    names2 = list(names) + add_names; ft = ["c" if c else "q" for c in list(cats) + [False] * len(add_names)]
    dtr = xgb.QuantileDMatrix(np.hstack([Xtr] + add_tr), label=y, feature_names=names2, feature_types=ft,
                              enable_categorical=True, max_bin=params["max_bin"])
    dte = xgb.QuantileDMatrix(np.hstack([Xte] + add_te), ref=dtr, feature_names=names2, feature_types=ft, enable_categorical=True)
    preds = []
    for sd in cfg.get("seeds", [0, 1]):
        done = f"{out_dir}/n1b_s{sd}_test.npy"
        if os.path.exists(done):
            preds.append(np.load(done)); log("seed", sd, "already done"); continue
        b = xgb.train({**params, "seed": sd}, dtr, rounds); p = b.predict(dte)
        b.save_model(f"{out_dir}/n1b_s{sd}.ubj"); np.save(done, p.astype(np.float32)); preds.append(p)
        log("seed", sd, "done", f"{(time.time() - t0) / 60:.1f} min")
    pm = np.mean(preds, 0).astype(np.float64)
    assert len(ids) == len(pm) and np.isfinite(pm).all() and ((pm >= 0) & (pm <= 1)).all()
    import pandas as pd
    pd.DataFrame({"id": ids, "watched": pm}).to_csv(f"{out_dir}/n1b.csv", index=False)
    res = dict(status="ok", rule=rule, kind=kind, rows=int(len(pm)), mean=float(pm.mean()), rounds=int(rounds),
               seed_corr=float(np.corrcoef(preds)[0, 1]) if len(preds) > 1 else None, batch_indep=chk,
               minutes=(time.time() - t0) / 60, n_feat=len(names2))
    json.dump(res, open(f"{out_dir}/n1b_full.json", "w")); return res
