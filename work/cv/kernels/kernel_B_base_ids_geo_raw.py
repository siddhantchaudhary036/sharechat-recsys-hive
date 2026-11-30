# ShareChat CV harness — K-fold time-block CV + tail-OOT, feature-group ablation.
#
# Why two validation views (read before changing):
# - 5 contiguous time-block folds over train (rows sorted by feature1): every row
#   gets an out-of-fold prediction, fold AUCs give mean±std, so feature/model
#   A/Bs are judged on a stable estimate instead of one lucky/unlucky split.
#   This is the steering metric for feature engineering and tuning.
# - Tail-OOT (train on first 83.33%, validate on the last 16.67%): a single
#   forward-in-time split that abuts the test window. Research (v3 plan §4)
#   found negligible train/test shift on the top features, so tail-OOT is the
#   closest proxy for the private LB and the number we sanity-check CV against.
#
# Feature groups (named, assembled in RUN_CONFIG order):
#   base_numeric    all numeric cols (incl. feature1 as epoch seconds, float32)
#   ids_categorical string cols factorized (codes+1, 0 = missing), LightGBM cats
#   emb_geometry    per embedding pair: dot/cos/L2/user-norm/video-norm (35)
#   emb_raw         the 14 embedding lists flattened (448 float dims)
#   te_ids          target encoding for TE_COLS, computed from the split's
#                   TRAIN part only; train rows get inner 5-block OOF encodings,
#                   valid rows get the full train-part map (smoothed)
#   freq_ids        train-part frequency of each TE_COLS category
#   time_feats      elapsed hours since window start, continuous hour-of-day
#   missing_flags   is-null indicator for every col with 0.1%..99.9% nulls
#
# Compliance: no request_id in any form; all features row-local or train-part
# statistics; TE never touches valid-fold labels; no rank transforms anywhere.
#
# Runs as a Kaggle kernel script (RUN_CONFIG below picks the feature set) and
# is importable as a module. Outputs to OUT: cv_results_<tag>.json,
# oof_<tag>.npz (OOF + tail preds in time-sorted row order, with perm + y).
import os, gc, json, time
import numpy as np
import pyarrow.parquet as pq
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

# ---------------- run configs (select via argv[1] or $CV_TAG) ----------------
CONFIGS = {
    "A_base_ids_geo": {"tag": "A_base_ids_geo",
                       "groups": ["base_numeric", "ids_categorical", "emb_geometry"]},
    "B_base_ids_geo_raw": {"tag": "B_base_ids_geo_raw",
                           "groups": ["base_numeric", "ids_categorical", "emb_geometry", "emb_raw"]},
}
DEFAULT_TAG = "B_base_ids_geo_raw"  # make_kernel.py rewrites this line per Kaggle run
import sys
_TAG = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CV_TAG", DEFAULT_TAG)
RUN_CONFIG = CONFIGS[_TAG]
N_FOLDS = 5
TAIL_FRAC = 0.1667
TE_SMOOTH = 30.0
PARAMS = dict(objective="binary", metric="auc", learning_rate=0.05,
              num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              num_threads=4, seed=42, verbose=-1)
NUM_BOOST_ROUND = 4000
EARLY_STOPPING = 200

BASE = "/kaggle/input/competitions/sharechat"
if not os.path.exists(f"{BASE}/train.parquet"):
    BASE = "/home/hatch/workspace/sharechat-dayone/data/raw"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/tmp/cv_out"
os.makedirs(OUT, exist_ok=True)

DROP = {"request_id", "watched", "feature15", "id"}
U_COLS = [f"feature{i}" for i in range(26, 33)]
V_COLS = [f"feature{i}" for i in range(40, 47)]
TE_CANDIDATES = ["feature5", "feature18", "feature24", "feature23",
                 "feature6", "feature20", "feature9", "feature12"]


# ---------------- loading (v1d-proven numpy-first pattern) ----------------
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


def load_raw(path):
    """Load train once into reusable pieces (unsorted, original row order)."""
    schema = pq.read_schema(path)
    names = schema.names
    list_cols = [n for n in names if str(schema.field(n).type).startswith(("list", "large_list", "fixed_size_list"))]
    str_cols = [n for n in names if str(schema.field(n).type) in ("string", "large_string") and n not in DROP]
    num_cols = [n for n in names if n not in DROP and n not in list_cols and n not in str_cols]
    keep = list(dict.fromkeys(num_cols + str_cols + list_cols + ["watched", "feature1"]))
    t = pq.read_table(path, columns=keep)
    n = t.num_rows
    pieces = {"num_cols": num_cols, "str_cols": str_cols, "n": n}

    # missing flags first (from arrow null bitmaps, before any conversion);
    # list cols included: embedding nulls (user side ~0.6%) are real signal
    flag_blocks, flag_names = [], []
    for c in num_cols + str_cols + list_cols:
        col = t.column(c)
        nf = col.null_count / n
        if 0.001 < nf < 0.999:
            flag_blocks.append(col.is_null().to_numpy(zero_copy_only=False).astype(np.float32).reshape(n, 1))
            flag_names.append(f"null_{c}")
    pieces["missing"] = (np.concatenate(flag_blocks, axis=1) if flag_blocks else np.zeros((n, 0), np.float32), flag_names)

    # numeric block (feature1 -> epoch seconds)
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
    pieces["Xn"] = np.concatenate(blocks, axis=1)
    pieces["f1_sec"] = t.column("feature1").cast("int64").to_numpy(zero_copy_only=False) // 1000

    # string codes, 0-based, -1 = missing (category identity only, no labels)
    codes = np.empty((n, len(str_cols)), dtype=np.int32)
    cat_sizes = []
    for j, c in enumerate(str_cols):
        vals = t.column(c).to_pandas()
        cd, uniques = pd.factorize(vals, sort=True)
        codes[:, j] = cd.astype(np.int32)
        cat_sizes.append(len(uniques))
    pieces["codes"] = codes
    pieces["cat_sizes"] = cat_sizes

    # embeddings: keep the 14 matrices; geometry/raw derived per config
    pieces["emb"] = {c: emb_matrix(t.column(c)) for c in U_COLS + V_COLS}
    pieces["y"] = t.column("watched").to_numpy(zero_copy_only=False).astype(np.int8)
    del t
    gc.collect()
    return pieces


# ---------------- static feature groups ----------------
def group_base_numeric(P):
    return P["Xn"], list(P["num_cols"]), [False] * len(P["num_cols"])


def group_ids_categorical(P):
    return (P["codes"].astype(np.float32) + 1), list(P["str_cols"]), [True] * len(P["str_cols"])


def group_emb_geometry(P):
    blocks, names = [], []
    for u, v in zip(U_COLS, V_COLS):
        um, vm = P["emb"][u], P["emb"][v]
        dot = np.einsum("ij,ij->i", um, vm)
        nu = np.linalg.norm(um, axis=1); nv = np.linalg.norm(vm, axis=1)
        k = u[-2:]
        geo = [dot, dot / (nu * nv + 1e-6), np.sqrt(np.maximum(((um - vm) ** 2).sum(axis=1), 0)), nu, nv]
        for gname, g in zip(["dot", "cos", "l2", "nu", "nv"], geo):
            blocks.append(g.astype(np.float32).reshape(-1, 1)); names.append(f"{gname}{k}")
    return np.concatenate(blocks, axis=1), names, [False] * len(names)


def group_emb_raw(P):
    names = []
    blocks = []
    for c in U_COLS + V_COLS:
        blocks.append(P["emb"][c])
        names += [f"{c}_d{d}" for d in range(P["emb"][c].shape[1])]
    return np.concatenate(blocks, axis=1), names, [False] * len(names)


def group_time_feats(P):
    f1 = P["f1_sec"].astype(np.float64)
    elapsed_h = ((f1 - f1.min()) / 3600.0).astype(np.float32).reshape(-1, 1)
    hour_cont = ((f1 % 86400) / 3600.0).astype(np.float32).reshape(-1, 1)
    return np.concatenate([elapsed_h, hour_cont], axis=1), ["elapsed_h", "hour_cont"], [False, False]


def group_missing_flags(P):
    mat, names = P["missing"]
    return mat, list(names), [False] * len(names)


STATIC_BUILDERS = {
    "base_numeric": group_base_numeric,
    "ids_categorical": group_ids_categorical,
    "emb_geometry": group_emb_geometry,
    "emb_raw": group_emb_raw,
    "time_feats": group_time_feats,
    "missing_flags": group_missing_flags,
}


# ---------------- dynamic groups (per split, train-part statistics only) --
def te_cols_idx(P):
    return [P["str_cols"].index(c) for c in TE_CANDIDATES if c in P["str_cols"]]


def _te_map(codes_col, y, rows, K, gm):
    """Smoothed target-encoding map from the given rows only."""
    c = codes_col[rows]
    c = np.where(c < 0, K, c)  # missing -> extra bin
    sums = np.bincount(c, weights=y[rows].astype(np.float64), minlength=K + 1)
    cnts = np.bincount(c, minlength=K + 1).astype(np.float64)
    return (sums + TE_SMOOTH * gm) / (cnts + TE_SMOOTH)


def build_dynamic(P, group, tr_idx, va_idx):
    """Return (block_tr, block_va, names) for te_ids / freq_ids."""
    y = P["y"]
    gm = float(y[tr_idx].mean())
    cols, names = [], []
    btr, bva = [], []
    for j in te_cols_idx(P):
        col = P["str_cols"][j]
        codes_col = P["codes"][:, j]
        K = P["cat_sizes"][j]
        if group == "freq_ids":
            c = codes_col[tr_idx]
            c = np.where(c < 0, K, c)
            freq = np.bincount(c, minlength=K + 1).astype(np.float64) / len(tr_idx)
            btr.append(freq[np.where(codes_col[tr_idx] < 0, K, codes_col[tr_idx])].astype(np.float32))
            bva.append(freq[np.where(codes_col[va_idx] < 0, K, codes_col[va_idx])].astype(np.float32))
        else:  # te_ids
            full_map = _te_map(codes_col, y, tr_idx, K, gm)
            bva.append(full_map[np.where(codes_col[va_idx] < 0, K, codes_col[va_idx])].astype(np.float32))
            # train rows: inner 5 time-block OOF so a row never sees its own label
            enc_tr = np.full(len(tr_idx), gm, dtype=np.float64)
            for chunk in np.array_split(np.arange(len(tr_idx)), 5):
                rest = np.setdiff1d(np.arange(len(tr_idx)), chunk, assume_unique=True)
                m = _te_map(codes_col, y, tr_idx[rest], K, gm)
                rows = tr_idx[chunk]
                enc_tr[chunk] = m[np.where(codes_col[rows] < 0, K, codes_col[rows])]
            btr.append(enc_tr.astype(np.float32))
        names.append(f"{group[:-4] if group.endswith('_ids') else group}_{col}")
    return (np.stack(btr, axis=1), np.stack(bva, axis=1), names)


# ---------------- training ----------------
def assemble(P, static, groups, tr_idx, va_idx):
    """Assemble (Xtr, Xva, feat_names, cat_idx) for one split."""
    btr, bva, names, cats = [], [], [], []
    for g in groups:
        if g in static:
            mat, gn, gc_ = static[g]
            btr.append(mat[tr_idx]); bva.append(mat[va_idx])
        else:
            mt, mv, gn = build_dynamic(P, g, tr_idx, va_idx)
            btr.append(mt); bva.append(mv); gc_ = [False] * len(gn)
        for nm, is_cat in zip(gn, gc_):
            if is_cat:
                cats.append(len(names))
            names.append(nm)
    return (np.concatenate(btr, axis=1), np.concatenate(bva, axis=1), names, cats)


def run_split_ds(dfull, Xfull, y, tr_idx, va_idx, label):
    """Static-only fast path: fold Datasets are subsets of one binned parent
    Dataset (shared bins, no per-fold matrix copies — the B-config OOM fix)."""
    dtr = dfull.subset(tr_idx)
    dva = dfull.subset(va_idx)
    model = lgb.train(PARAMS, dtr, num_boost_round=NUM_BOOST_ROUND, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(EARLY_STOPPING), lgb.log_evaluation(200)])
    pred = model.predict(Xfull[va_idx], num_iteration=model.best_iteration)
    auc = roc_auc_score(y[va_idx], pred)
    print(f"[{label}] AUC={auc:.5f} best_iter={model.best_iteration} nfeat={Xfull.shape[1]}", flush=True)
    del dtr, dva
    gc.collect()
    return auc, model.best_iteration, pred


def run_split(P, static, groups, tr_idx, va_idx, label):
    Xtr, Xva, names, cats = assemble(P, static, groups, tr_idx, va_idx)
    y = P["y"]
    dtr = lgb.Dataset(Xtr, label=y[tr_idx], categorical_feature=cats, feature_name=names,
                      free_raw_data=True)
    dva = lgb.Dataset(Xva, label=y[va_idx], reference=dtr, free_raw_data=True)
    del Xtr  # binned inside the Datasets; raw copy freed before training (OOM guard)
    gc.collect()
    model = lgb.train(PARAMS, dtr, num_boost_round=NUM_BOOST_ROUND, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(EARLY_STOPPING), lgb.log_evaluation(200)])
    pred = model.predict(Xva, num_iteration=model.best_iteration)
    auc = roc_auc_score(y[va_idx], pred)
    print(f"[{label}] AUC={auc:.5f} best_iter={model.best_iteration} nfeat={Xtr.shape[1]}", flush=True)
    del Xva, dtr, dva
    gc.collect()
    return auc, model.best_iteration, pred


def main():
    t0 = time.time()
    cfg = RUN_CONFIG
    print("config:", json.dumps(cfg), flush=True)
    P = load_raw(f"{BASE}/train.parquet")
    n = P["n"]
    print(f"loaded n={n} numeric={len(P['num_cols'])} str={len(P['str_cols'])} "
          f"missing_flags={len(P['missing'][1])} te_cols={[P['str_cols'][j] for j in te_cols_idx(P)]} "
          f"pos_rate={P['y'].mean():.4f} {time.time()-t0:.0f}s", flush=True)

    # time-sort once; folds are contiguous blocks in this order
    perm = np.argsort(P["f1_sec"], kind="stable")
    for key in ["Xn", "codes"]:
        P[key] = P[key][perm]
    P["missing"] = (P["missing"][0][perm], P["missing"][1])
    for c in P["emb"]:
        P["emb"][c] = P["emb"][c][perm]
    P["y"] = P["y"][perm]
    P["f1_sec"] = P["f1_sec"][perm]

    # build embedding groups FIRST, then free the 14 raw matrices before the
    # big numeric block is touched again (peak-memory guard: B run OOM'd here)
    static = {}
    for g in [g for g in cfg["groups"] if g in ("emb_geometry", "emb_raw")]:
        static[g] = STATIC_BUILDERS[g](P)
        print(f"static group {g}: {static[g][0].shape}", flush=True)
    if "emb" in P:
        del P["emb"]
        gc.collect()
    for g in cfg["groups"]:
        if g in STATIC_BUILDERS and g not in static:
            static[g] = STATIC_BUILDERS[g](P)
            print(f"static group {g}: {static[g][0].shape}", flush=True)
    if "missing_flags" not in cfg["groups"]:
        P["missing"] = (np.zeros((n, 0), np.float32), [])
        gc.collect()

    # static-only configs: one shared binned Dataset + subset folds (low memory);
    # configs with dynamic groups (te_ids/freq_ids) use the per-split assemble path
    all_static = all(g in static for g in cfg["groups"])
    dfull = Xfull = None
    if all_static:
        blocks, names_all, cats_all = [], [], []
        for g in cfg["groups"]:
            mat, gn, gc_ = static[g]
            blocks.append(mat)
            for nm, is_cat in zip(gn, gc_):
                if is_cat:
                    cats_all.append(len(names_all))
                names_all.append(nm)
        Xfull = np.concatenate(blocks, axis=1)
        del blocks, static
        gc.collect()
        dfull = lgb.Dataset(Xfull, label=P["y"], categorical_feature=cats_all,
                            feature_name=names_all)
        # Xfull now owns the data; drop the loader's duplicate blocks
        for key in ("Xn", "codes"):
            P[key] = None
        P["missing"] = (np.zeros((n, 0), np.float32), [])
        gc.collect()
        print(f"full Dataset built: {Xfull.shape}", flush=True)

    def _split(tr_idx, va_idx, label):
        if all_static:
            return run_split_ds(dfull, Xfull, P["y"], tr_idx, va_idx, label)
        return run_split(P, static, cfg["groups"], tr_idx, va_idx, label)

    results = {"tag": cfg["tag"], "groups": cfg["groups"], "params": PARAMS,
               "n_folds": N_FOLDS, "folds": []}
    oof = np.full(n, np.nan, dtype=np.float32)
    fold_id = np.full(n, -1, dtype=np.int8)
    bounds = np.linspace(0, n, N_FOLDS + 1).astype(int)
    for f in range(N_FOLDS):
        va_idx = np.arange(bounds[f], bounds[f + 1])
        tr_idx = np.concatenate([np.arange(0, bounds[f]), np.arange(bounds[f + 1], n)])
        auc, iters, pred = _split(tr_idx, va_idx, f"fold{f}")
        oof[va_idx] = pred
        fold_id[va_idx] = f
        results["folds"].append({"fold": f, "auc": auc, "best_iter": iters, "n_valid": int(len(va_idx))})
    aucs = [r["auc"] for r in results["folds"]]
    results["cv_mean"] = float(np.mean(aucs))
    results["cv_std"] = float(np.std(aucs))
    results["oof_auc"] = float(roc_auc_score(P["y"], oof))
    print(f"CV {cfg['tag']}: mean={results['cv_mean']:.5f} ± {results['cv_std']:.5f} "
          f"OOF={results['oof_auc']:.5f}", flush=True)

    # tail-OOT: last (1-TAIL_FRAC) as validation, the private-LB proxy
    cut = int(n * (1 - TAIL_FRAC))
    auc_t, iters_t, pred_t = _split(np.arange(0, cut), np.arange(cut, n), "tail-OOT")
    results["tail_oot_auc"] = float(auc_t)
    results["tail_best_iter"] = iters_t
    tail_pred = np.full(n, np.nan, dtype=np.float32)
    tail_pred[cut:] = pred_t

    with open(f"{OUT}/cv_results_{cfg['tag']}.json", "w") as f:
        json.dump(results, f, indent=2)
    np.savez_compressed(f"{OUT}/oof_{cfg['tag']}.npz", oof=oof, tail_pred=tail_pred,
                        y=P["y"], perm=perm, fold_id=fold_id)
    print(f"DONE {cfg['tag']} cv={results['cv_mean']:.5f}±{results['cv_std']:.5f} "
          f"tail={auc_t:.5f} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
