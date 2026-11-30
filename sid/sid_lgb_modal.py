# Three LightGBM models next to the sid/ XGBoost champion, each with its own ID-column encoding + hyperparameters.
# CPU only (LightGBM hist on 16 cores). Reuses sid_xgb_modal's cached feature blocks, folds and loader (no fork).
#   train_lgb(folds, names, smoke)   ONE CPU container: folds one after another, configs back-to-back on one loaded matrix;
#                                    every (config, fold) is checkpointed to the volume and skipped on re-run.
# Shared features = the XGB+pca champion's (1771ead8): base + emb_cross + latent + emb_pca, raw embedding dims dropped.
# Compliance: same as sid_xgb_modal (fit-window-only statistics, out-of-block encodings for fit rows, request_id unused).
import os, json, time, gc, traceback
import modal
import sid_xgb_modal as X   # _load_matrix, _meta, SCHEMES, V (feature blocks already on the volume)

APP_NAME = "sid-lgb"
app = modal.App(APP_NAME)
vol = modal.Volume.from_name("sid-sharechat")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("lightgbm==4.6.0", "numpy==2.2.6", "pandas==2.2.3", "pyarrow==19.0.1", "scikit-learn==1.6.1",
                      "scipy==1.15.2", "xgboost==3.0.3", "catboost==1.2.8", "optuna==4.2.1")
         .add_local_python_source("sid_xgb_modal"))
V = X.V
CPU = 16

XGB_BLOCKS = ["base", "emb_cross", "latent", "emb_pca"]
EMB_DIMS = [f"feature{i}_d{d}" for i in list(range(26, 33)) + list(range(40, 47)) for d in range(32)]
XGB_REF = "1771ead8"           # XGB+pca fold valid preds: results/CV/<ref>__<fold>_va.npy
CB_REF = "092d9e81"            # CatBoost ID-cats lr .015 (current XGB partner)

COMMON = dict(objective="binary", metric="auc", boosting_type="gbdt", max_bin=255, bagging_freq=1,
              verbose=-1, num_threads=CPU, force_col_wise=True, deterministic=False)
CONFIGS = {
    # A: the 20 raw ID columns as LightGBM native categoricals. Rare levels (< min_count fit rows) and test-unseen levels
    #    share one bucket; strong categorical smoothing (the hive's old LGB+native-ID runs stopped at 38-69 trees).
    "A_native": dict(id_block="cat_codes_usable", native=True, cat_min_count=100, cat_max_levels=2000, lr=0.03,
                     params=dict(num_leaves=127, min_data_in_leaf=200, feature_fraction=0.5, bagging_fraction=0.8,
                                 lambda_l2=10.0, cat_smooth=50.0, cat_l2=10.0, min_data_per_group=200,
                                 max_cat_threshold=64, max_cat_to_onehot=4)),
    # B: out-of-block COUNT (popularity) encodings of item/author/f20 + 18 other ID columns. Bigger, shallower-capped
    #    trees, heavier column subsampling.
    "B_count": dict(id_block=["cnt_core", "cnt_all"], lr=0.03,
                    params=dict(num_leaves=255, max_depth=12, min_data_in_leaf=500, feature_fraction=0.35,
                                bagging_fraction=0.7, lambda_l1=1.0, lambda_l2=20.0)),
    # C: out-of-block smoothed TARGET encodings (9 mid/high-card IDs) + author/item x hour / author x low-card crosses.
    #    Smaller trees, path smoothing.
    "C_te": dict(id_block=["te", "cross_te"], lr=0.03,
                 params=dict(num_leaves=63, min_data_in_leaf=300, feature_fraction=0.6, bagging_fraction=0.85,
                             lambda_l2=5.0, path_smooth=20.0)),
}
ID_BLOCKS = ["cat_codes_usable", "cnt_core", "cnt_all", "te", "cross_te"]


def _blocks(cfg):
    ib = cfg["id_block"]
    return XGB_BLOCKS + (ib if isinstance(ib, list) else [ib])


def _cat_remap(col, F, min_count, max_levels):
    """ID keys (null 0, code k>0, test-unseen -1) -> dense category ids by fit-window frequency rank (1..L);
    rare / unseen -> 0. Counts only (no labels), fit window only."""
    import numpy as np
    v = np.nan_to_num(col, nan=-1).astype(np.int64)
    vf = v[:F]; vals, cnt = np.unique(vf[vf >= 0], return_counts=True)
    ok = cnt >= min_count; vals, cnt = vals[ok], cnt[ok]
    top = vals[np.argsort(-cnt, kind="stable")][:max_levels]
    if len(top) == 0:
        return np.zeros(len(v), np.float32), 0
    srt = np.sort(top); rank = np.empty(len(srt), np.int64)
    rank[np.searchsorted(srt, top)] = np.arange(1, len(top) + 1)
    pos = np.clip(np.searchsorted(srt, v), 0, len(srt) - 1)
    return np.where(srt[pos] == v, rank[pos], 0).astype(np.float32), int(len(top))


def _done(path):
    return os.path.exists(path) and json.load(open(path)).get("status") == "ok"


@app.function(image=image, volumes={V: vol}, cpu=CPU, memory=65536, timeout=10 * 3600, max_containers=3)   # <= 3 CPU (Siddhant)
def train_lgb(folds: list, names: list, smoke: int = 0):
    import numpy as np, lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    vol.reload()
    wave = "LGB_smoke" if smoke else "LGB"
    rdir, mdir = f"{V}/results/{wave}", f"{V}/models/{wave}"
    os.makedirs(rdir, exist_ok=True); os.makedirs(mdir, exist_ok=True)
    M = X._meta(); N = M["n_tr"]; y_all = np.load(f"{V}/cache/y.npy").astype(np.float32)
    union = XGB_BLOCKS + [b for b in ID_BLOCKS if any(b in _blocks(CONFIGS[n]) for n in names)]
    summary, t_all = [], time.time()
    for f in folds:
        todo = [n for n in names if not _done(f"{rdir}/{n}__{f}.json")]
        if not todo:
            X._p(f"{f}: all done, skip"); continue
        t0 = time.time()
        Xa, fn, cats = X._load_matrix(f, union, EMB_DIMS, "tr")
        F = X.SCHEMES[f]; blk = {}
        for b in union:   # column names per block (after the drop), for per-config column subsets
            if b == "base":
                blk[b] = [n for n in M["NUM"] + ["hour"] + M["EMB"] + ["u_emb_null", "v_emb_null"] if n not in EMB_DIMS]
            else:
                blk[b] = json.load(open(f"{V}/feat/{f}/{b}.json"))["names"]
        clean = lambda s: s.replace("[", "(").replace("]", ")").replace("<", "lt")
        pos = {n: i for i, n in enumerate(fn)}
        fit, va = np.arange(F), np.arange(F, N)
        if smoke:
            rng = np.random.default_rng(0)
            fit = np.sort(rng.choice(fit, smoke, replace=False)); va = np.sort(rng.choice(va, smoke // 2, replace=False))
        yf, yv = y_all[fit], y_all[va]
        ref = np.load(f"{V}/results/CV/{XGB_REF}__{f}_va.npy") if not smoke else None
        X._p(f"{f}: matrix {Xa.shape} in {(time.time()-t0)/60:.1f} min; configs {todo}")
        for n in todo:
            cfg = CONFIGS[n]; t1 = time.time(); res_path = f"{rdir}/{n}__{f}.json"
            try:
                cols = [pos[clean(c)] for b in _blocks(cfg) for c in blk[b] if clean(c) in pos]
                Xc = np.ascontiguousarray(Xa[:, cols]); names_c = [fn[i] for i in cols]
                cat_idx, info = [], {}
                if cfg.get("native"):
                    idn = set(clean(c) for c in blk[cfg["id_block"]])
                    for j, nm in enumerate(names_c):
                        if nm in idn:
                            Xc[:, j], L = _cat_remap(Xc[:, j], F, cfg["cat_min_count"], cfg["cat_max_levels"])
                            cat_idx.append(j); info[nm] = L
                p = {**COMMON, "learning_rate": cfg["lr"], "seed": 0, **cfg["params"]}
                dtr = lgb.Dataset(Xc[fit], yf, feature_name=names_c, categorical_feature=cat_idx or "auto",
                                  free_raw_data=True)
                dva = lgb.Dataset(Xc[va], yv, reference=dtr)
                ev = {}
                bst = lgb.train(p, dtr, num_boost_round=cfg.get("rounds", 8000), valid_sets=[dva], valid_names=["va"],
                                callbacks=[lgb.early_stopping(cfg.get("es", 200), verbose=False),
                                           lgb.log_evaluation(500), lgb.record_evaluation(ev)])
                bi = bst.best_iteration
                if bi <= 2:
                    raise RuntimeError(f"best_iter={bi}: wiring bug (valid labels?)")
                pv = bst.predict(Xc[va], num_iteration=bi)
                gain = bst.feature_importance("gain"); tot = gain.sum() or 1
                res = dict(status="ok", name=n, fold=f, smoke=smoke, n_feat=len(cols), n_cat=len(cat_idx), cat_levels=info,
                           auc=float(roc_auc_score(yv, pv)), best_iter=int(bi), minutes=(time.time() - t1) / 60,
                           sec_per_iter=(time.time() - t1) / max(bst.current_iteration(), 1), params=p, cfg=cfg,
                           top_gain={names_c[i]: float(gain[i] / tot) for i in np.argsort(-gain)[:40]})
                if ref is not None:
                    res["blend_xgb"] = X._blend_stats(yv, pv, ref)
                np.save(f"{rdir}/{n}__{f}_va.npy", pv.astype(np.float32))
                if not smoke:
                    bst.save_model(f"{mdir}/{n}__{f}.txt", num_iteration=bi)
                del dtr, dva, bst, Xc; gc.collect()
            except Exception:
                res = dict(status="error", name=n, fold=f, error=traceback.format_exc(), minutes=(time.time() - t1) / 60)
                X._p(res["error"])
            X._save_json(res_path, res); vol.commit()
            X._p(f"{f} {n}: auc {res.get('auc', 'ERR')} iter {res.get('best_iter')} ({res['minutes']:.1f} min)")
            summary.append({k: res.get(k) for k in ("name", "fold", "status", "auc", "best_iter", "minutes", "sec_per_iter")})
        del Xa; gc.collect()
    return {"total_min": (time.time() - t_all) / 60, "runs": summary}
