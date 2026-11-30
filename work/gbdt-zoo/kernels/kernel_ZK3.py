
FEATURE_SETS = {
    "F1": ["base_numeric", "ids_categorical", "emb_geometry"],
    "F2": ["base_numeric", "ids_categorical", "emb_geometry", "emb_raw"],
    "F3": ["base_numeric", "ids_categorical", "emb_geometry", "emb_raw",
           "te_ids", "freq_ids"],
}

RUNS = {
    # ---- LightGBM ----
    "lgb_f1_a": {"lib": "lgb", "fset": "F1", "max_rounds": 4000,
                 "params": dict(learning_rate=0.05, num_leaves=63,
                                min_data_in_leaf=100, feature_fraction=0.8,
                                bagging_fraction=0.8, bagging_freq=1,
                                lambda_l2=1.0, seed=42)},
    "lgb_f2_a": {"lib": "lgb", "fset": "F2", "max_rounds": 4000,
                 "params": dict(learning_rate=0.05, num_leaves=63,
                                min_data_in_leaf=100, feature_fraction=0.8,
                                bagging_fraction=0.8, bagging_freq=1,
                                lambda_l2=1.0, seed=42)},
    "lgb_f2_b": {"lib": "lgb", "fset": "F2", "max_rounds": 4000,
                 "params": dict(learning_rate=0.03, num_leaves=127,
                                min_data_in_leaf=100, feature_fraction=0.8,
                                bagging_fraction=0.8, bagging_freq=1,
                                lambda_l2=1.0, seed=42)},
    "lgb_f3_a": {"lib": "lgb", "fset": "F3", "max_rounds": 4000,
                 "params": dict(learning_rate=0.03, num_leaves=127,
                                min_data_in_leaf=100, feature_fraction=0.8,
                                bagging_fraction=0.8, bagging_freq=1,
                                lambda_l2=1.0, seed=42)},
    "lgb_f3_b": {"lib": "lgb", "fset": "F3", "max_rounds": 4000,
                 "params": dict(learning_rate=0.03, num_leaves=255,
                                min_data_in_leaf=100, feature_fraction=0.7,
                                bagging_fraction=0.8, bagging_freq=1,
                                lambda_l2=1.0, seed=42)},
    "lgb_f3_c": {"lib": "lgb", "fset": "F3", "max_rounds": 4000,
                 "params": dict(learning_rate=0.05, num_leaves=63,
                                min_data_in_leaf=100, feature_fraction=0.8,
                                bagging_fraction=0.8, bagging_freq=1,
                                lambda_l2=1.0, seed=42)},
    # ---- XGBoost (hist) ----
    "xgb_f2_a": {"lib": "xgb", "fset": "F2", "max_rounds": 3000,
                 "params": dict(learning_rate=0.05, max_depth=6,
                                subsample=0.8, colsample_bytree=0.8,
                                reg_lambda=1.0, seed=42)},
    "xgb_f3_a": {"lib": "xgb", "fset": "F3", "max_rounds": 3000,
                 "params": dict(learning_rate=0.05, max_depth=6,
                                subsample=0.8, colsample_bytree=0.8,
                                reg_lambda=1.0, seed=42)},
    "xgb_f3_b": {"lib": "xgb", "fset": "F3", "max_rounds": 3000,
                 "params": dict(learning_rate=0.03, max_depth=8,
                                subsample=0.8, colsample_bytree=0.6,
                                reg_lambda=1.0, seed=42)},
    # ---- CatBoost (native categorical handling on id codes) ----
    "cat_f2_a": {"lib": "cat", "fset": "F2", "max_rounds": 2500,
                 "params": dict(learning_rate=0.05, depth=6, seed=42)},
    "cat_f3_a": {"lib": "cat", "fset": "F3", "max_rounds": 2500,
                 "params": dict(learning_rate=0.05, depth=6, seed=42)},
    "cat_f3_b": {"lib": "cat", "fset": "F3", "max_rounds": 2500,
                 "params": dict(learning_rate=0.03, depth=8, seed=42)},
}

# Kernel groupings (each kernel runs its tags sequentially, most important first)
KERNELS = {
    "ZK1": ["lgb_f1_a", "lgb_f2_a", "lgb_f2_b"],
    "ZK2": ["lgb_f3_a", "lgb_f3_c", "lgb_f3_b"],
    "ZK3": ["xgb_f3_a", "xgb_f2_a", "xgb_f3_b"],
    "ZK4": ["cat_f3_a", "cat_f2_a"],
    "ZK5": ["cat_f3_b"],
}


"""GBDT zoo runner — ShareChat RecSys.

Trains LightGBM / XGBoost / CatBoost configs crossed with feature sets
F1/F2/F3 (see zoo_configs.py) on the cv_harness validation scheme:
5 contiguous time-block folds (rows stable-sorted by feature1) + a tail-OOT
fit (last 16.67%) + a full-train fit for test predictions.

Semantics deliberately mirror work/cv/cv_harness.py (same loader pattern,
same TE smoothing=30 with inner 5-block OOF encodings for train rows, same
fold bounds) so zoo CV/OOT numbers are directly comparable to harness runs.

Per run tag, writes to OUT:
  zoo_<tag>.json   fold AUCs, CV mean±std, OOF AUC, tail AUC, best iters
  oof_<tag>.npy    OOF predictions, time-sorted train order (float32)
  tail_<tag>.npy   tail-fit predictions (NaN outside the tail), same order
  test_<tag>.npy   full-train-fit test predictions, sample_submission order
Once per process: meta.npz (y in sorted order, perm, test ids).

Compliance: no request_id in any form; features are row-local or train-part
statistics only; TE never touches validation/test labels; no rank transforms.

Usage: zoo_runner.py <tag,tag,...>   (tags from zoo_configs.RUNS)
On Kaggle, make_kernel.py bakes the tag list into DEFAULT_TAGS.
"""
import os, gc, json, sys, time
import numpy as np
import pyarrow.parquet as pq
import pandas as pd
from sklearn.metrics import roc_auc_score


DEFAULT_TAGS = "xgb_f3_a,xgb_f2_a,xgb_f3_b"  # make_kernel.py rewrites this line per Kaggle run
N_FOLDS = 5
TAIL_FRAC = 0.1667
TE_SMOOTH = 30.0
EARLY_STOPPING = 200

BASE = "/kaggle/input/competitions/sharechat"
if not os.path.exists(f"{BASE}/train.parquet"):
    BASE = "/home/hatch/workspace/sharechat-dayone/data/raw"
BASE = os.environ.get("ZOO_BASE", BASE)
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/tmp/zoo_out"
OUT = os.environ.get("ZOO_OUT", OUT)
os.makedirs(OUT, exist_ok=True)

DROP = {"request_id", "watched", "feature15", "id"}
U_COLS = [f"feature{i}" for i in range(26, 33)]
V_COLS = [f"feature{i}" for i in range(40, 47)]
TE_CANDIDATES = ["feature5", "feature18", "feature24", "feature23",
                 "feature6", "feature20", "feature9", "feature12"]


# ---------------- loading (mirrors cv_harness.load_raw) ----------------
def emb_matrix(arr_col):
    arr = arr_col.combine_chunks()
    flat = np.asarray(arr.values, dtype=np.float32)
    n = len(arr)
    nulls = arr.is_null().to_numpy(zero_copy_only=False)
    n_valid = int((~nulls).sum())
    mat = np.zeros((n, flat.size // max(n_valid, 1)), dtype=np.float32)
    if n_valid:
        mat[~nulls] = flat.reshape(n_valid, -1)
    return mat


def _schema_cols(path):
    schema = pq.read_schema(path)
    names = schema.names
    list_cols = [n for n in names if str(schema.field(n).type).startswith(("list", "large_list", "fixed_size_list"))]
    str_cols = [n for n in names if str(schema.field(n).type) in ("string", "large_string") and n not in DROP]
    num_cols = [n for n in names if n not in DROP and n not in list_cols and n not in str_cols]
    return num_cols, str_cols, list_cols


def load_train(path):
    num_cols, str_cols, list_cols = _schema_cols(path)
    keep = list(dict.fromkeys(num_cols + str_cols + list_cols + ["watched", "feature1"]))
    t = pq.read_table(path, columns=keep)
    n = t.num_rows
    P = {"num_cols": num_cols, "str_cols": str_cols, "n": n}
    blocks = []
    for c in num_cols:
        col = t.column(c)
        if c == "feature1":
            arr = (col.cast("int64").to_numpy(zero_copy_only=False) // 1000).astype(np.float32)
        else:
            raw = col.to_numpy(zero_copy_only=False)
            if raw.dtype == object:
                raw = pd.Series(raw).to_numpy(dtype=np.float32, na_value=np.nan)
            arr = raw.astype(np.float32, copy=False)
        blocks.append(np.asarray(arr).reshape(n, 1))
    P["Xn"] = np.concatenate(blocks, axis=1)
    P["f1_sec"] = t.column("feature1").cast("int64").to_numpy(zero_copy_only=False) // 1000
    codes = np.empty((n, len(str_cols)), dtype=np.int32)
    P["uniques"] = []
    P["cat_sizes"] = []
    for j, c in enumerate(str_cols):
        vals = t.column(c).to_pandas()
        cd, uniques = pd.factorize(vals, sort=True)
        codes[:, j] = cd.astype(np.int32)
        P["uniques"].append(uniques)
        P["cat_sizes"].append(len(uniques))
    P["codes"] = codes
    P["emb"] = {c: emb_matrix(t.column(c)) for c in U_COLS + V_COLS}
    P["y"] = t.column("watched").to_numpy(zero_copy_only=False).astype(np.int8)
    del t
    gc.collect()
    return P


def load_test(path, P):
    """Test pieces aligned to train: same col order, codes via train uniques."""
    num_cols, str_cols = P["num_cols"], P["str_cols"]
    keep = list(dict.fromkeys(num_cols + str_cols + U_COLS + V_COLS + ["feature1"]))
    t = pq.read_table(path, columns=keep)
    n = t.num_rows
    T = {"n": n, "num_cols": num_cols, "str_cols": str_cols,
         "cat_sizes": P["cat_sizes"]}
    blocks = []
    for c in num_cols:
        col = t.column(c)
        if c == "feature1":
            arr = (col.cast("int64").to_numpy(zero_copy_only=False) // 1000).astype(np.float32)
        else:
            raw = col.to_numpy(zero_copy_only=False)
            if raw.dtype == object:
                raw = pd.Series(raw).to_numpy(dtype=np.float32, na_value=np.nan)
            arr = raw.astype(np.float32, copy=False)
        blocks.append(np.asarray(arr).reshape(n, 1))
    T["Xn"] = np.concatenate(blocks, axis=1)
    codes = np.empty((n, len(str_cols)), dtype=np.int32)
    for j, c in enumerate(str_cols):
        vals = t.column(c).to_pandas()
        codes[:, j] = pd.Categorical(vals, categories=P["uniques"][j]).codes.astype(np.int32)
    T["codes"] = codes
    T["emb"] = {c: emb_matrix(t.column(c)) for c in U_COLS + V_COLS}
    del t
    gc.collect()
    return T


# ---------------- feature groups (mirror cv_harness) ----------------
def static_block(P, group):
    cache = P.setdefault("_cache", {})
    if group in cache:
        return cache[group]
    out = _static_block(P, group)
    cache[group] = out
    return out


def _static_block(P, group):
    if group == "base_numeric":
        return P["Xn"], list(P["num_cols"])
    if group == "ids_categorical":
        return P["codes"].astype(np.float32) + 1, list(P["str_cols"])
    if group == "emb_geometry":
        blocks, names = [], []
        for u, v in zip(U_COLS, V_COLS):
            um, vm = P["emb"][u], P["emb"][v]
            dot = np.einsum("ij,ij->i", um, vm)
            nu = np.linalg.norm(um, axis=1); nv = np.linalg.norm(vm, axis=1)
            k = u[-2:]
            geo = [dot, dot / (nu * nv + 1e-6), np.sqrt(np.maximum(((um - vm) ** 2).sum(axis=1), 0)), nu, nv]
            for gname, g in zip(["dot", "cos", "l2", "nu", "nv"], geo):
                blocks.append(g.astype(np.float32).reshape(-1, 1)); names.append(f"{gname}{k}")
        return np.concatenate(blocks, axis=1), names
    if group == "emb_raw":
        blocks, names = [], []
        for c in U_COLS + V_COLS:
            blocks.append(P["emb"][c])
            names += [f"{c}_d{d}" for d in range(P["emb"][c].shape[1])]
        return np.concatenate(blocks, axis=1), names
    raise ValueError(group)


def te_cols_idx(P):
    return [P["str_cols"].index(c) for c in TE_CANDIDATES if c in P["str_cols"]]


def _te_map(codes_col, y, rows, K, gm):
    c = codes_col[rows]
    c = np.where(c < 0, K, c)
    sums = np.bincount(c, weights=y[rows].astype(np.float64), minlength=K + 1)
    cnts = np.bincount(c, minlength=K + 1).astype(np.float64)
    return (sums + TE_SMOOTH * gm) / (cnts + TE_SMOOTH)


def dynamic_block(P, group, tr_pos, other_codes_list):
    """TE/freq block for train rows (inner OOF) + one block per 'other' set
    (validation rows or test rows) using the full train-part map.
    tr_pos: positions into P (sorted order). other_codes_list: list of codes
    matrices (same column layout) for the other sets."""
    y = P["y"]
    gm = float(y[tr_pos].mean())
    outs_tr, outs_other = [], [[] for _ in other_codes_list]
    names = []
    for j in te_cols_idx(P):
        col = P["str_cols"][j]
        codes_col = P["codes"][:, j]
        K = P["cat_sizes"][j]
        if group == "freq_ids":
            c = np.where(codes_col[tr_pos] < 0, K, codes_col[tr_pos])
            freq = np.bincount(c, minlength=K + 1).astype(np.float64) / len(tr_pos)
            outs_tr.append(freq[c].astype(np.float32))
            for oi, oc in enumerate(other_codes_list):
                outs_other[oi].append(freq[np.where(oc[:, j] < 0, K, oc[:, j])].astype(np.float32))
        else:
            full_map = _te_map(codes_col, y, tr_pos, K, gm)
            enc_tr = np.full(len(tr_pos), gm, dtype=np.float64)
            for chunk in np.array_split(np.arange(len(tr_pos)), 5):
                rest = np.setdiff1d(np.arange(len(tr_pos)), chunk, assume_unique=True)
                m = _te_map(codes_col, y, tr_pos[rest], K, gm)
                rows = tr_pos[chunk]
                enc_tr[chunk] = m[np.where(codes_col[rows] < 0, K, codes_col[rows])]
            outs_tr.append(enc_tr.astype(np.float32))
            for oi, oc in enumerate(other_codes_list):
                outs_other[oi].append(full_map[np.where(oc[:, j] < 0, K, oc[:, j])].astype(np.float32))
        names.append(f"{group[:-4]}_{col}")
    return (np.stack(outs_tr, axis=1),
            [np.stack(o, axis=1) for o in outs_other], names)


def build_matrices(P, groups, tr_pos, va_pos):
    """Return Xtr, Xva, feat_names, cat_idx for one split (train only —
    the test matrix is built once, in build_full, to keep peak RAM sane)."""
    btr, bva, names = [], [], []
    cat_idx = []
    for g in groups:
        if g in ("te_ids", "freq_ids"):
            mt, mo, gn = dynamic_block(P, g, tr_pos, [P["codes"][va_pos]])
            btr.append(mt); bva.append(mo[0])
            names += gn
        else:
            mat, gn = static_block(P, g)
            btr.append(mat[tr_pos]); bva.append(mat[va_pos])
            if g == "ids_categorical":
                cat_idx += list(range(len(names), len(names) + len(gn)))
            names += gn
    return (np.concatenate(btr, axis=1), np.concatenate(bva, axis=1),
            names, cat_idx)


def build_full(P, T, groups):
    """Full-train matrix + test matrix (TE: inner OOF for train, full map test)."""
    n = P["n"]
    all_pos = np.arange(n)
    btr, bte, names = [], [], []
    cat_idx = []
    for g in groups:
        if g in ("te_ids", "freq_ids"):
            mt, mo, gn = dynamic_block(P, g, all_pos, [T["codes"]])
            btr.append(mt); bte.append(mo[0])
            names += gn
        else:
            mat, gn = static_block(P, g)
            btr.append(mat)
            matt, _ = static_block(T, g)
            bte.append(matt)
            if g == "ids_categorical":
                cat_idx += list(range(len(names), len(names) + len(gn)))
            names += gn
    T.pop("emb", None)  # test statics are cached by now; free the sources
    gc.collect()
    return np.concatenate(btr, axis=1), np.concatenate(bte, axis=1), names, cat_idx


# ---------------- model fitting ----------------
def fit_predict(lib, params, max_rounds, Xtr, ytr, Xva, yva, names, cat_idx, seed_rounds=None):
    """Fit with early stopping on (Xva, yva) when given; else fit seed_rounds.
    Returns (predict_fn, best_iter)."""
    if lib == "lgb":
        import lightgbm as lgb
        p = dict(objective="binary", metric="auc", num_threads=4, verbose=-1)
        p.update(params)
        dtr = lgb.Dataset(Xtr, label=ytr, categorical_feature=cat_idx, feature_name=names)
        if Xva is not None:
            dva = lgb.Dataset(Xva, label=yva, reference=dtr)
            m = lgb.train(p, dtr, num_boost_round=max_rounds, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(EARLY_STOPPING), lgb.log_evaluation(500)])
            best = m.best_iteration
        else:
            m = lgb.train(p, dtr, num_boost_round=seed_rounds)
            best = seed_rounds
        return (lambda X: m.predict(X, num_iteration=best)), best
    if lib == "xgb":
        import xgboost as xgb
        p = dict(tree_method="hist", eval_metric="auc", n_jobs=4,
                 early_stopping_rounds=EARLY_STOPPING if Xva is not None else None)
        p.update(params)
        m = xgb.XGBClassifier(n_estimators=max_rounds if Xva is not None else seed_rounds, **p)
        if Xva is not None:
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=500)
            best = int(m.best_iteration) + 1
        else:
            m.fit(Xtr, ytr, verbose=False)
            best = seed_rounds
        return (lambda X: m.predict_proba(X)[:, 1]), best
    if lib == "cat":
        from catboost import CatBoostClassifier
        p = dict(loss_function="Logloss", eval_metric="AUC", thread_count=4,
                 od_type="Iter", od_wait=EARLY_STOPPING, verbose=500)
        p.update(params)
        m = CatBoostClassifier(iterations=max_rounds if Xva is not None else seed_rounds, **p)
        if Xva is not None:
            m.fit(Xtr, ytr, cat_features=cat_idx, eval_set=(Xva, yva), use_best_model=True)
            best = int(m.get_best_iteration()) + 1
        else:
            m.fit(Xtr, ytr, cat_features=cat_idx)
            best = seed_rounds
        return (lambda X: m.predict_proba(X)[:, 1]), best
    raise ValueError(lib)


# ---------------- one zoo run ----------------
def run_one(tag, P, T):
    cfg = RUNS[tag]
    groups = FEATURE_SETS[cfg["fset"]]
    y = P["y"]
    n = P["n"]
    t0 = time.time()
    print(f"=== {tag}: lib={cfg['lib']} fset={cfg['fset']} groups={groups}", flush=True)
    # materialize train static blocks once, then free the raw emb sources
    for g in groups:
        if g not in ("te_ids", "freq_ids"):
            static_block(P, g)
    P.pop("emb", None)
    gc.collect()
    oof = np.full(n, np.nan, dtype=np.float32)
    folds = []
    bounds = np.linspace(0, n, N_FOLDS + 1).astype(int)
    for f in range(N_FOLDS):
        va_pos = np.arange(bounds[f], bounds[f + 1])
        tr_pos = np.concatenate([np.arange(0, bounds[f]), np.arange(bounds[f + 1], n)])
        Xtr, Xva, names, cat_idx = build_matrices(P, groups, tr_pos, va_pos)
        pred_fn, best = fit_predict(cfg["lib"], cfg["params"], cfg["max_rounds"],
                                    Xtr, y[tr_pos], Xva, y[va_pos], names, cat_idx)
        pred = pred_fn(Xva).astype(np.float32)
        auc = roc_auc_score(y[va_pos], pred)
        oof[va_pos] = pred
        folds.append({"fold": f, "auc": float(auc), "best_iter": int(best)})
        print(f"[{tag} fold{f}] AUC={auc:.5f} best_iter={best} nfeat={Xtr.shape[1]} "
              f"{time.time()-t0:.0f}s", flush=True)
        del Xtr, Xva
        gc.collect()
    aucs = [r["auc"] for r in folds]
    cv_mean, cv_std = float(np.mean(aucs)), float(np.std(aucs))
    oof_auc = float(roc_auc_score(y, oof))

    # tail-OOT fit
    cut = int(n * (1 - TAIL_FRAC))
    tr_pos, va_pos = np.arange(0, cut), np.arange(cut, n)
    Xtr, Xva, names, cat_idx = build_matrices(P, groups, tr_pos, va_pos)
    pred_fn, best_t = fit_predict(cfg["lib"], cfg["params"], cfg["max_rounds"],
                                  Xtr, y[tr_pos], Xva, y[va_pos], names, cat_idx)
    tail_pred = np.full(n, np.nan, dtype=np.float32)
    tail_pred[va_pos] = pred_fn(Xva).astype(np.float32)
    tail_auc = float(roc_auc_score(y[va_pos], tail_pred[va_pos]))
    print(f"[{tag} tail] AUC={tail_auc:.5f} best_iter={best_t}", flush=True)
    del Xtr, Xva
    gc.collect()

    # full-train fit -> test predictions
    rounds = int(np.median([r["best_iter"] for r in folds] + [best_t]) * 1.15)
    Xall, Xte, names, cat_idx = build_full(P, T, groups)
    pred_fn, _ = fit_predict(cfg["lib"], cfg["params"], cfg["max_rounds"],
                             Xall, y, None, None, names, cat_idx, seed_rounds=rounds)
    test_pred = pred_fn(Xte).astype(np.float32)
    del Xall, Xte
    gc.collect()

    res = {"tag": tag, "lib": cfg["lib"], "fset": cfg["fset"], "groups": groups,
           "params": {k: v for k, v in cfg["params"].items()},
           "folds": folds, "cv_mean": cv_mean, "cv_std": cv_std,
           "oof_auc": oof_auc, "tail_oot_auc": tail_auc,
           "full_rounds": rounds, "n_features": int(len(names)),
           "elapsed_s": round(time.time() - t0)}
    with open(f"{OUT}/zoo_{tag}.json", "w") as f:
        json.dump(res, f, indent=2)
    np.save(f"{OUT}/oof_{tag}.npy", oof)
    np.save(f"{OUT}/tail_{tag}.npy", tail_pred)
    np.save(f"{OUT}/test_{tag}.npy", test_pred)
    print(f"DONE {tag}: CV={cv_mean:.5f}±{cv_std:.5f} OOF={oof_auc:.5f} "
          f"tail={tail_auc:.5f} test_mean={test_pred.mean():.4f} {res['elapsed_s']}s", flush=True)
    return res


def main():
    tags = sys.argv[1].split(",") if len(sys.argv) > 1 else DEFAULT_TAGS.split(",")
    tags = [t for t in tags if t]
    print("tags:", tags, flush=True)
    t0 = time.time()
    P = load_train(f"{BASE}/train.parquet")
    print(f"train loaded n={P['n']} {time.time()-t0:.0f}s", flush=True)
    # time-sort once (stable) — all folds/OOF are in this order
    perm = np.argsort(P["f1_sec"], kind="stable")
    for key in ["Xn", "codes"]:
        P[key] = P[key][perm]
    for c in P["emb"]:
        P["emb"][c] = P["emb"][c][perm]
    P["y"] = P["y"][perm]
    P["f1_sec"] = P["f1_sec"][perm]
    T = load_test(f"{BASE}/test.parquet", P)
    print(f"test loaded n={T['n']} {time.time()-t0:.0f}s", flush=True)
    sub = pd.read_csv(f"{BASE}/sample_submission.csv")
    np.savez_compressed(f"{OUT}/meta.npz", y=P["y"], perm=perm, test_ids=sub["id"].to_numpy())
    for tag in tags:
        try:
            run_one(tag, P, T)
        except Exception as e:
            import traceback
            traceback.print_exc()
            with open(f"{OUT}/zoo_{tag}.error.txt", "w") as f:
                f.write(repr(e))
            print(f"RUN {tag} FAILED: {e}", flush=True)
    print(f"ALL DONE elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
