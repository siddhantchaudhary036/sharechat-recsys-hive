# Modal-free RealMLP training core (used by realmlp_modal on the GPU and by smoke_local.py on CPU).
import os, io, re, sys, json, time, pickle, contextlib

# RealMLP-TD classification defaults (pytabkit DefaultParams.RealMLP_TD_CLASS) are kept; only the training length is
# adapted to 1.15M rows: the defaults (256 epochs, batch 256) are sized for <=100k-row datasets.
BASE = dict(n_epochs=8, batch_size=1024, predict_batch_size=8192, val_metric_name="1-auc_ovr")   # best epoch restored by default


def _frame(X, C, cat_names, cat_levels, num_names):
    import pandas as pd, numpy as np
    df = pd.DataFrame(X, columns=num_names, copy=False)
    for j, c in enumerate(cat_names):
        df[c] = pd.Categorical(C[:, j], categories=np.arange(cat_levels[c]))
    return df


def load(root: str, fit_n: int = 0, va_n: int = 0, cats: bool = True, seed: int = 0, raw: bool = False, idenc: bool = False):
    """V2 fold: fit rows [0, F), valid rows [F, N); optional random row subsets (smoke / screen)."""
    import numpy as np
    t0 = time.time()
    meta = json.load(open(f"{root}/v2/meta.json")); N, F = meta["N"], meta["F"]
    X = np.load(f"{root}/v2/X.npy", mmap_mode="r"); C = np.load(f"{root}/v2/C.npy"); y = np.load(f"{root}/v2/y.npy")
    rng = np.random.default_rng(seed)
    fit = np.arange(F) if not fit_n else np.sort(rng.choice(F, fit_n, replace=False))
    va = np.arange(F, N) if not va_n else np.sort(rng.choice(np.arange(F, N), va_n, replace=False))
    cn = meta["cat_names"] if cats else []
    Cu = C[:, [meta["cat_names"].index(c) for c in cn]]
    Xf = np.array(X[:F]) if not fit_n else np.asarray(X[fit])           # np.array: a writable copy (a memmap slice is read-only)
    Xv = np.array(X[F:N]) if not va_n else np.asarray(X[va])
    names = list(meta["num_names"])
    if raw:   # the 448 raw user/video embedding dims (14 vectors x 32), as TabM c5 sees them; columns "raw_*"
        E = np.load(f"{root}/v2/E.npy", mmap_mode="r")
        Xf = np.hstack([Xf, np.asarray(E[:F]) if not fit_n else np.asarray(E[fit])])
        Xv = np.hstack([Xv, np.asarray(E[F:N]) if not va_n else np.asarray(E[va])])
        names += json.load(open(f"{root}/v2/emb_names.json"))
    if idenc:  # 39 out-of-block ID encodings (counts of item/author/f20 + 18 ID cols, smoothed TE of 9 IDs + 9 crosses); cols "id_*"
        Z = np.load(f"{root}/v2/XID.npy", mmap_mode="r")
        Xf = np.hstack([Xf, np.asarray(Z[:F]) if not fit_n else np.asarray(Z[fit])])
        Xv = np.hstack([Xv, np.asarray(Z[F:N]) if not va_n else np.asarray(Z[va])])
        names += json.load(open(f"{root}/v2/id_names.json"))
    # RealMLP's tfms do not impute: fill NaN (0.14% of cells) with the fit-row median per column (fit rows only)
    samp = Xf[np.random.default_rng(1).choice(len(Xf), min(len(Xf), 200_000), replace=False)]
    with np.errstate(all="ignore"):
        med = np.nan_to_num(np.nanmedian(samp, axis=0), nan=0.0).astype(np.float32)
    for A in (Xf, Xv):
        r, c = np.where(np.isnan(A)); A[r, c] = med[c]
    assert np.isfinite(Xf).all() and np.isfinite(Xv).all()
    D = dict(dfit=_frame(Xf, Cu[fit], cn, meta["cat_levels"], names),
             dva=_frame(Xv, Cu[va], cn, meta["cat_levels"], names),
             yf=y[fit].astype(np.int64), yv=y[va].astype(np.int64), n_num=len(meta["num_names"]), n_cat=len(cn),
             load_s=time.time() - t0)
    print(f"loaded fit {D['dfit'].shape} valid {D['dva'].shape} cats {len(cn)} in {D['load_s']:.0f}s", flush=True)
    return D


class _Tee(io.TextIOBase):
    def __init__(self, a): self.a, self.buf = a, io.StringIO()
    def write(self, s): self.a.write(s); self.buf.write(s); return len(s)
    def flush(self): self.a.flush()


def fit_eval(D: dict, cfg: dict, root: str, device: str, save: bool = True):
    import numpy as np, torch
    from sklearn.metrics import roc_auc_score
    from pytabkit import RealMLP_TD_Classifier
    t0 = time.time(); name = cfg["name"]; out = f"{root}/runs/{name}"; os.makedirs(out, exist_ok=True)
    params = {**BASE, **cfg.get("params", {})}
    dfit, dva = D["dfit"], D["dva"]
    if not cfg.get("raw_emb") and any(c.startswith("raw_") for c in dfit.columns):
        cols = [c for c in dfit.columns if not c.startswith("raw_")]; dfit, dva = dfit[cols], dva[cols]
    if not cfg.get("id_enc") and any(c.startswith("id_") for c in dfit.columns):
        cols = [c for c in dfit.columns if not c.startswith("id_")]; dfit, dva = dfit[cols], dva[cols]
    if cfg.get("keep_top"):     # input selection: top-k numerics by the XGB champion's V2 gain (trees fit on fit rows)
        order = json.load(open(f"{root}/v2/xgb_gain.json"))["order"]; top = set(order[:cfg["keep_top"]])
        cols = [c for c in dfit.columns if c in top or str(dfit[c].dtype) == "category"
                or (cfg.get("keep_pca", True) and c.startswith("pca_")) or c.startswith("raw_")]      # emb_pca is not in that XGB model
        dfit, dva = dfit[cols], dva[cols]
    if cfg.get("no_cats"):
        cols = [c for c in dfit.columns if str(dfit[c].dtype) != "category"]; dfit, dva = dfit[cols], dva[cols]
    m = RealMLP_TD_Classifier(device=device, random_state=cfg.get("seed", 0), verbosity=2, **params)
    tee = _Tee(sys.stdout)
    with contextlib.redirect_stdout(tee):
        m.fit(dfit, D["yf"], X_val=dva, y_val=D["yv"])
    t_fit = time.time() - t0
    curve = [1 - float(v) for v in re.findall(r"val 1-auc_ovr = ([0-9.]+)", tee.buf.getvalue())]
    pv = m.predict_proba(dva)[:, 1]
    res = dict(status="ok", name=name, auc=float(roc_auc_score(D["yv"], pv)), val_auc_by_epoch=curve,
               n_fit=len(D["yf"]), n_va=len(D["yv"]), n_cols=int(dfit.shape[1]), params=params, cfg=cfg,
               load_s=D["load_s"], fit_s=t_fit, s_per_epoch=t_fit / params["n_epochs"],
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    try:   # best epoch chosen by pytabkit (stored in fit_params after training)
        res["fit_params"] = json.loads(json.dumps(m.alg_interface_.fit_params, default=str))
    except Exception as e:
        res["fit_params"] = f"n/a ({type(e).__name__})"
    np.save(f"{out}/va_pred.npy", pv.astype(np.float32))
    if save:
        try:
            with open(f"{out}/model.pkl", "wb") as f: pickle.dump(m, f)
            res["model_saved"] = True
        except Exception as e:
            res["model_saved"] = f"failed: {e}"
    json.dump(res, open(f"{out}/result.json", "w"), indent=1, default=str)
    print(json.dumps({k: res.get(k) for k in ("name", "auc", "val_auc_by_epoch", "fit_s", "gpu", "fit_params")}, default=str), flush=True)
    del m; torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return res


def run(cfg: dict, root: str, device: str):
    """One model: smoke slice if cfg['smoke'] (fit = smoke rows, valid = smoke/2), else the full V2 fold."""
    s = cfg.get("smoke", 0)
    return fit_eval(load(root, s, s // 2, cfg.get("cats", True), raw=bool(cfg.get("raw_emb")), idenc=bool(cfg.get("id_enc"))),
                    cfg, root, device)


def run_many(cfgs: list, root: str, device: str, fit_n: int, va_n: int, done=None):
    """Screen: load one row subset once, train each config on it back to back; `done(res)` checkpoints each result."""
    D = load(root, fit_n, va_n, raw=any(c.get("raw_emb") for c in cfgs), idenc=any(c.get("id_enc") for c in cfgs)); out = []
    for c in cfgs:
        if os.path.exists(f"{root}/runs/{c['name']}/result.json"):
            r = json.load(open(f"{root}/runs/{c['name']}/result.json"))
            if r.get("status") == "ok": print(f"skip {c['name']} (done)"); out.append(r); continue
        r = fit_eval(D, c, root, device, save=False); out.append(r)
        if done: done(r)
    return out


def refit(cfg: dict, root: str, device: str, smoke: int = 0):
    """Full-train refit: fit on ALL train rows (full/X_tr.npy, FULL-scheme features), run the cfg's lr schedule
    (params.n_epochs) but stop at cfg['stop_epoch'] (no validation-based selection), predict every test row.
    X_val is a 20k slice of TRAIN rows, used only for epoch logging. Writes full/<name>/{te_pred.npy,result.json,model.pkl}."""
    import numpy as np, torch
    from pytabkit import RealMLP_TD_Classifier
    t0 = time.time(); name = cfg["name"]; out = f"{root}/full/{name}"; os.makedirs(out, exist_ok=True)
    meta = json.load(open(f"{root}/full/meta.json"))
    Xtr = np.load(f"{root}/full/X_tr.npy", mmap_mode="r"); Xte = np.load(f"{root}/full/X_te.npy", mmap_mode="r")
    Ctr = np.load(f"{root}/full/C_tr.npy"); Cte = np.load(f"{root}/full/C_te.npy"); y = np.load(f"{root}/full/y.npy")
    rows = np.arange(len(y)) if not smoke else np.sort(np.random.default_rng(0).choice(len(y), smoke, replace=False))
    te_rows = np.arange(len(Xte)) if not smoke else np.arange(min(len(Xte), smoke // 2))
    Xf = np.array(Xtr[rows[0]:rows[-1] + 1]) if not smoke else np.asarray(Xtr[rows])
    Xt = np.array(Xte[te_rows[0]:te_rows[-1] + 1])
    samp = Xf[np.random.default_rng(1).choice(len(Xf), min(len(Xf), 200_000), replace=False)]
    with np.errstate(all="ignore"):
        med = np.nan_to_num(np.nanmedian(samp, axis=0), nan=0.0).astype(np.float32)
    for A in (Xf, Xt):
        r, c = np.where(np.isnan(A)); A[r, c] = med[c]
    assert np.isfinite(Xf).all() and np.isfinite(Xt).all()
    dtr = _frame(Xf, Ctr[rows], meta["cat_names"], meta["cat_levels"], meta["num_names"])
    dte = _frame(Xt, Cte[te_rows], meta["cat_names"], meta["cat_levels"], meta["num_names"])
    yf = y[rows].astype(np.int64); mon = np.arange(len(yf) - min(20_000, len(yf) // 5), len(yf))
    params = {**BASE, **cfg.get("params", {}), "stop_epoch": cfg["stop_epoch"]}
    print(f"refit {name}: train {dtr.shape} test {dte.shape} params {params} (loaded {time.time() - t0:.0f}s)", flush=True)
    m = RealMLP_TD_Classifier(device=device, random_state=cfg.get("seed", 0), verbosity=2, **params)
    tee = _Tee(sys.stdout)
    with contextlib.redirect_stdout(tee):
        m.fit(dtr, yf, X_val=dtr.iloc[mon], y_val=yf[mon])
    n_ep = len(re.findall(r"Epoch \d+/", tee.buf.getvalue()))
    pt = m.predict_proba(dte)[:, 1].astype(np.float32)
    np.save(f"{out}/te_pred.npy", pt)
    res = dict(status="ok", name=name, n_train=len(yf), n_test=len(pt), epochs_logged=n_ep, params=params, cfg=cfg,
               fit_min=(time.time() - t0) / 60, pred_mean=float(pt.mean()), train_rate=float(yf.mean()),
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    try:
        with open(f"{out}/model.pkl", "wb") as f: pickle.dump(m, f)
        res["model_saved"] = True
    except Exception as e:
        res["model_saved"] = f"failed: {e}"
    json.dump(res, open(f"{out}/result.json", "w"), indent=1, default=str)
    print(json.dumps(res, default=str), flush=True)
    return res
