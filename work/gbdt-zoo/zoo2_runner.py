"""GBDT zoo-2 runner (ensemble spam) — ShareChat RecSys.

Trains the zoo2_configs.LEGS grid: LightGBM / XGBoost / CatBoost / linear
crossed with feature views, losses and seeds. Every leg is a full OOF
producer on the SHARED harness's frozen validation scheme:

  - folds: 5 contiguous time blocks over rows stable-sorted by feature1
    (identical bounds to work/cv/cv_harness.py — imported, never forked)
  - plus a tail-OOT fit (last 16.67%) as a metric only
  - test predictions = mean of the 5 fold models' test probabilities
    (the reference CIBMTR notebook's pattern; no full-train refit)

All feature assembly goes through cv_harness.assemble / STATIC_BUILDERS /
build_dynamic, so dynamic groups (te_past, author_regime, block_stats) are
computed per split from train-part rows only. For test rows, dynamic blocks
are built by the same harness builders on a concatenated pieces object
(train rows = the fold's train part, valid rows = test rows), so a test
row's encoding uses exactly the fold model's train-part statistics.

Outputs per leg (to $ZOO2_OUT):
  zoo2_<tag>.json  folds, CV mean+-std, OOF AUC, tail AUC, iters, hashes
  oof_<tag>.npy    OOF probabilities, time-sorted train order (float32)
  test_<tag>.npy   test probabilities, test.parquet row order (float32)
Once per process: meta.npz (y in sorted order, perm) + test_ids.csv.

Compliance: no request_id as a feature (test ids are saved only to align
the final submission file); row-local / train-part statistics only; no
rank transforms anywhere — outputs are raw probabilities.

Usage: zoo2_runner.py <tag,tag,...>
Env: ZOO2_BASE (data dir, default: cv_harness BASE), ZOO2_OUT, ZOO2_THREADS.
"""
import os, gc, json, sys, time, hashlib, traceback

# cv_harness reads sys.argv[1] as its config tag at import time — sanitize.
_TAGS_ARG = sys.argv[1] if len(sys.argv) > 1 else ""
sys.argv = [sys.argv[0]]

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.environ.get("ZOO2_HARNESS_DIR", "/root"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv_harness as H
from zoo2_configs import VIEWS, LEGS

BASE = os.environ.get("ZOO2_BASE") or H.BASE
OUT = os.environ.get("ZOO2_OUT", "/tmp/zoo2_out")
THREADS = int(os.environ.get("ZOO2_THREADS", "16"))
os.makedirs(OUT, exist_ok=True)
N_FOLDS = H.N_FOLDS
TAIL_FRAC = H.TAIL_FRAC
ES = 150  # early-stopping rounds (harness uses 200; zoo trades a little for speed)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------- test pieces (train-aligned) ----------------
def load_test_pieces(path, P, uniques):
    """Test pieces with the same layout as cv_harness.load_raw output, but
    string codes factorized on the TRAIN uniques (unseen -> -1 -> the
    harness's missing code after +1) and missing flags on train's flag list."""
    num_cols, str_cols = P["num_cols"], P["str_cols"]
    keep = list(dict.fromkeys(num_cols + str_cols + H.U_COLS + H.V_COLS + ["feature1"]))
    t = pq.read_table(path, columns=keep)
    n = t.num_rows
    T = {"num_cols": num_cols, "str_cols": str_cols, "n": n,
         "cat_sizes": P["cat_sizes"]}

    flag_blocks, flag_names = [], []
    for name in P["missing"][1]:
        col = t.column(name[5:])  # strip "null_"
        flag_blocks.append(col.is_null().to_numpy(zero_copy_only=False)
                           .astype(np.float32).reshape(n, 1))
        flag_names.append(name)
    T["missing"] = (np.concatenate(flag_blocks, axis=1) if flag_blocks
                    else np.zeros((n, 0), np.float32), flag_names)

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
    T["f1_sec"] = t.column("feature1").cast("int64").to_numpy(zero_copy_only=False) // 1000

    codes = np.empty((n, len(str_cols)), dtype=np.int32)
    for j, c in enumerate(str_cols):
        vals = t.column(c).to_pandas()
        codes[:, j] = pd.Categorical(vals, categories=uniques[j]).codes.astype(np.int32)
    T["codes"] = codes
    T["emb"] = {c: H.emb_matrix(t.column(c)) for c in H.U_COLS + H.V_COLS}
    del t
    gc.collect()
    return T


def train_uniques(path, str_cols):
    """Factorize uniques of the train string columns (load_raw does not
    return them; needed to align test codes)."""
    t = pq.read_table(path, columns=str_cols)
    uniques = []
    for c in str_cols:
        _, un = pd.factorize(t.column(c).to_pandas(), sort=True)
        uniques.append(un)
    del t
    gc.collect()
    return uniques


# ---------------- view assembly (harness builders, per group) ----------------
def _mask_base_numeric(view, group, Xtr, Xva, names):
    """Apply the view's numeric drop/keep-range mask to the base_numeric
    block (positions only; base_numeric carries no categorical indices)."""
    if group != "base_numeric":
        return Xtr, Xva, names
    drop = set(view.get("drop_num", []))
    rng = view.get("keep_num_range")
    if not drop and not rng:
        return Xtr, Xva, names
    keep = []
    for i, nm in enumerate(names):
        if nm in drop:
            continue
        if rng and nm.startswith("feature") and nm[7:].isdigit():
            if not (rng[0] <= int(nm[7:]) <= rng[1]):
                continue
        keep.append(i)
    return Xtr[:, keep], Xva[:, keep], [names[i] for i in keep]


def assemble_view(P, static, view, tr_idx, va_idx):
    """(Xtr, Xva, names, cats) for one split, via harness.assemble per group
    (composition, not a fork: fold/feature semantics stay the harness's)."""
    btr, bva, names, cats = [], [], [], []
    for g in view["groups"]:
        Xt, Xv, gn, gc_ = H.assemble(P, static, [g], tr_idx, va_idx)
        Xt, Xv, gn = _mask_base_numeric(view, g, Xt, Xv, gn)
        off = len(names)
        cats += [off + c for c in gc_]
        btr.append(Xt); bva.append(Xv); names += gn
    return np.concatenate(btr, axis=1), np.concatenate(bva, axis=1), names, cats


def test_matrix(Pc, static_te, view, tr_idx, n_tr, n_te):
    """Test matrix for one fold model: static blocks from the test pieces,
    dynamic blocks from harness.build_dynamic on the concatenated pieces
    (train part = this fold's train rows, valid rows = all test rows)."""
    te_idx = np.arange(n_tr, n_tr + n_te)
    blocks, names, cats = [], [], []
    for g in view["groups"]:
        if g in H.STATIC_BUILDERS:
            mat, gn, gc_ = static_te[g]
            blk = mat
        else:
            _, blk, gn = H.build_dynamic(Pc, g, tr_idx, te_idx)
            gc_ = [False] * len(gn)
        if g == "base_numeric":
            blk, _, gn = _mask_base_numeric(view, g, blk, blk, gn)
        off = len(names)
        cats += [off + i for i, f in enumerate(gc_) if f]
        blocks.append(blk); names += gn
    return np.concatenate(blocks, axis=1), names, cats


# ---------------- trainers (uniform: fit on tr, predict va + test) ----------------
def train_lgb(leg, Xtr, ytr, Xva, yva, cats, Xte):
    import lightgbm as lgb
    params = dict(objective=leg.get("objective", "binary"), metric="auc",
                  num_threads=THREADS, seed=leg["seed"], verbose=-1,
                  **leg["params"])
    w = None
    if leg.get("pos_weight"):
        w = np.where(ytr == 1, leg["pos_weight"], 1.0).astype(np.float32)
    dtr = lgb.Dataset(Xtr, label=ytr, weight=w, categorical_feature=cats,
                      free_raw_data=True)
    dva = lgb.Dataset(Xva, label=yva, reference=dtr, free_raw_data=True)
    model = lgb.train(params, dtr, num_boost_round=leg["max_rounds"],
                      valid_sets=[dva],
                      callbacks=[lgb.early_stopping(ES), lgb.log_evaluation(0)])
    bi = model.best_iteration
    p_va = model.predict(Xva, num_iteration=bi)
    p_te = model.predict(Xte, num_iteration=bi) if Xte is not None else None
    del dtr, dva, model
    gc.collect()
    return p_va, p_te, bi


def train_xgb(leg, Xtr, ytr, Xva, yva, Xte):
    import xgboost as xgb
    params = dict(objective=leg.get("objective", "binary:logistic"),
                  eval_metric="auc", tree_method="hist",
                  nthread=THREADS, seed=leg["seed"], **leg["params"])
    if leg.get("scale_pos_weight"):
        params["scale_pos_weight"] = leg["scale_pos_weight"]
    dtr = xgb.DMatrix(Xtr, label=ytr)
    dva = xgb.DMatrix(Xva, label=yva)
    model = xgb.train(params, dtr, num_boost_round=leg["max_rounds"],
                      evals=[(dva, "va")], early_stopping_rounds=ES,
                      verbose_eval=False)
    bi = model.best_iteration
    p_va = model.predict(dva, iteration_range=(0, bi + 1))
    p_te = None
    if Xte is not None:
        p_te = model.predict(xgb.DMatrix(Xte), iteration_range=(0, bi + 1))
    del dtr, dva, model
    gc.collect()
    return p_va, p_te, bi


def _cat_frame(X, names, cats):
    df = pd.DataFrame(X, columns=names)
    # NOTE (2026-11-23): iloc assignment does NOT change the column dtype
    # in current pandas, so CatBoost received float columns and died with
    # "bad object for id: 2.0". astype with a dict actually converts.
    # This fix is UNVERIFIED — committed under the human's stop order
    # without a relaunch; verify on the next cat leg before trusting it.
    if cats:
        df = df.astype({names[c]: np.int32 for c in cats})
    return df


def train_cat(leg, Xtr, ytr, Xva, yva, names, cats, Xte):
    from catboost import CatBoostClassifier
    kw = dict(iterations=leg["max_rounds"], loss_function="Logloss",
              eval_metric="AUC", random_seed=leg["seed"], od_type="Iter",
              od_wait=ES, task_type="CPU", thread_count=THREADS, verbose=0,
              allow_writing_files=False, **leg["params"])
    if leg.get("auto_class_weights"):
        kw["auto_class_weights"] = leg["auto_class_weights"]
    model = CatBoostClassifier(**kw)
    dtr = _cat_frame(Xtr, names, cats)
    dva = _cat_frame(Xva, names, cats)
    model.fit(dtr, ytr, cat_features=cats, eval_set=(dva, yva),
              use_best_model=True)
    bi = model.get_best_iteration()
    p_va = model.predict_proba(dva)[:, 1]
    p_te = None
    if Xte is not None:
        p_te = model.predict_proba(_cat_frame(Xte, names, cats))[:, 1]
    del dtr, dva, model
    gc.collect()
    return p_va, p_te, bi


def train_lin(leg, Xtr, ytr, Xva, Xte):
    from sklearn.linear_model import SGDClassifier
    mu = np.nanmean(Xtr, axis=0)
    sd = np.nanstd(Xtr, axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)

    def prep(X):
        return np.nan_to_num((X - mu) / sd, nan=0.0).astype(np.float32)

    clf = SGDClassifier(loss="log_loss", alpha=leg["params"].get("alpha", 1e-5),
                        max_iter=leg["max_rounds"], tol=1e-4, average=True,
                        random_state=leg["seed"], n_jobs=THREADS)
    clf.fit(prep(Xtr), ytr)
    p_va = clf.predict_proba(prep(Xva))[:, 1]
    p_te = clf.predict_proba(prep(Xte))[:, 1] if Xte is not None else None
    del clf
    gc.collect()
    return p_va, p_te, leg["max_rounds"]


# ---------------- one leg ----------------
def run_leg(tag, P, static, T, static_te, Pc, bounds, cut):
    leg = LEGS[tag]
    view = VIEWS[leg["view"]]
    y = P["y"]
    n, n_te = P["n"], T["n"]
    has_dynamic = any(g not in H.STATIC_BUILDERS for g in view["groups"])
    t0 = time.time()

    # memory pre-flight (rule: log the estimate before launching work)
    nfeat_est = sum(static[g][0].shape[1] if g in static else 8
                    for g in view["groups"])
    peak_gb = (n + n_te) * nfeat_est * 4 * 3.5 / 1e9
    log(f"{tag}: lib={leg['lib']} view={leg['view']} nfeat~{nfeat_est} "
        f"peak_est~{peak_gb:.0f}GB of 64GB budget")

    Xte_fixed = None
    if not has_dynamic:
        Xte_fixed, _, _ = test_matrix(Pc, static_te, view,
                                      np.arange(0, cut), n, n_te)
    oof = np.full(n, np.nan, dtype=np.float32)
    test_pred = np.zeros(n_te, dtype=np.float64)
    folds, iters = [], []

    splits = [(np.concatenate([np.arange(0, bounds[f]),
                                np.arange(bounds[f + 1], n)]),
               np.arange(bounds[f], bounds[f + 1]), f"fold{f}")
              for f in range(N_FOLDS)]
    splits.append((np.arange(0, cut), np.arange(cut, n), "tail"))

    for tr_idx, va_idx, label in splits:
        Xtr, Xva, names, cats = assemble_view(P, static, view, tr_idx, va_idx)
        Xte = Xte_fixed
        if has_dynamic and label != "tail":
            Xte, _, _ = test_matrix(Pc, static_te, view, tr_idx, n, n_te)
        lib = leg["lib"]
        if lib == "lgb":
            p_va, p_te, bi = train_lgb(leg, Xtr, y[tr_idx], Xva, y[va_idx],
                                       cats, Xte)
        elif lib == "xgb":
            p_va, p_te, bi = train_xgb(leg, Xtr, y[tr_idx], Xva, y[va_idx], Xte)
        elif lib == "cat":
            p_va, p_te, bi = train_cat(leg, Xtr, y[tr_idx], Xva, y[va_idx],
                                       names, cats, Xte)
        elif lib == "lin":
            p_va, p_te, bi = train_lin(leg, Xtr, y[tr_idx], Xva, Xte)
        else:
            raise ValueError(lib)
        if lib in ("lgb", "xgb", "cat") and bi <= 2:
            raise RuntimeError(
                f"suspicious best_iter={bi} on {label} — eval wiring bug "
                f"suspected (cf. the 2026-11-23 lgb dva-label bug); "
                f"refusing to log a garbage leg")
        auc = float(roc_auc_score(y[va_idx], p_va))
        del Xtr, Xva
        gc.collect()
        if label == "tail":
            tail_auc = auc
            log(f"{tag} tail-OOT AUC={auc:.5f} iters={bi}")
        else:
            oof[va_idx] = p_va
            test_pred += np.asarray(p_te, dtype=np.float64) / N_FOLDS
            folds.append({"fold": int(label[4:]), "auc": auc,
                          "best_iter": int(bi), "n_valid": int(len(va_idx))})
            iters.append(int(bi))
            log(f"{tag} {label} AUC={auc:.5f} iters={bi}")

    aucs = [f["auc"] for f in folds]
    res = {"tag": tag, "lib": leg["lib"], "view": leg["view"],
           "groups": view["groups"], "params": leg["params"],
           "seed": leg["seed"], "objective": leg.get("objective", "binary"),
           "pos_weight": leg.get("pos_weight"),
           "scale_pos_weight": leg.get("scale_pos_weight"),
           "n_folds": N_FOLDS, "folds": folds,
           "cv_mean": float(np.mean(aucs)), "cv_std": float(np.std(aucs)),
           "oof_auc": float(roc_auc_score(y, oof)),
           "tail_oot_auc": tail_auc, "nfeat": int(nfeat_est),
           "elapsed_s": round(time.time() - t0)}
    oof_path = f"{OUT}/oof_{tag}.npy"
    test_path = f"{OUT}/test_{tag}.npy"
    np.save(oof_path, oof)
    np.save(test_path, test_pred.astype(np.float32))
    res["oof_sha256"] = sha256_file(oof_path)
    res["test_sha256"] = sha256_file(test_path)
    with open(f"{OUT}/zoo2_{tag}.json", "w") as f:
        json.dump(res, f, indent=2)
    log(f"{tag} DONE cv={res['cv_mean']:.5f}+-{res['cv_std']:.5f} "
        f"oof={res['oof_auc']:.5f} tail={tail_auc:.5f} "
        f"elapsed={res['elapsed_s']}s")
    return res


def main():
    tags = [t for t in _TAGS_ARG.split(",") if t]
    log(f"zoo2 tags={tags} BASE={BASE} OUT={OUT}")
    P = H.load_raw(f"{BASE}/train.parquet")
    n = P["n"]
    log(f"train loaded n={n} numeric={len(P['num_cols'])} str={len(P['str_cols'])}")

    # time-sort exactly as cv_harness.main
    perm = np.argsort(P["f1_sec"], kind="stable")
    for key in ["Xn", "codes"]:
        P[key] = P[key][perm]
    P["missing"] = (P["missing"][0][perm], P["missing"][1])
    for c in P["emb"]:
        P["emb"][c] = P["emb"][c][perm]
    P["y"] = P["y"][perm]
    P["f1_sec"] = P["f1_sec"][perm]

    uniques = train_uniques(f"{BASE}/train.parquet", P["str_cols"])
    T = load_test_pieces(f"{BASE}/test.parquet", P, uniques)
    log(f"test loaded n={T['n']}")

    # static groups for train + test (emb-derived first, then free emb)
    need = set()
    for t in tags:
        need |= set(VIEWS[LEGS[t]["view"]]["groups"])
    static, static_te = {}, {}
    for g in [g for g in need if g in ("emb_geometry", "emb_raw", "prod_stats", "geo_nv")]:
        static[g] = H.STATIC_BUILDERS[g](P)
        static_te[g] = H.STATIC_BUILDERS[g](T)
        log(f"static {g}: train {static[g][0].shape} test {static_te[g][0].shape}")
    del P["emb"], T["emb"]
    gc.collect()
    for g in [g for g in need if g in H.STATIC_BUILDERS and g not in static]:
        static[g] = H.STATIC_BUILDERS[g](P)
        static_te[g] = H.STATIC_BUILDERS[g](T)
        log(f"static {g}: train {static[g][0].shape} test {static_te[g][0].shape}")

    # concatenated pieces for dynamic test blocks (y for test rows is a
    # dummy that harness builders never read — they index y at tr rows only)
    Pc = {"Xn": np.concatenate([P["Xn"], T["Xn"]]),
          "codes": np.concatenate([P["codes"], T["codes"]]),
          "y": np.concatenate([P["y"], np.zeros(T["n"], dtype=np.int8)]),
          "str_cols": P["str_cols"], "cat_sizes": P["cat_sizes"],
          "num_cols": P["num_cols"]}

    np.savez_compressed(f"{OUT}/meta.npz", y=P["y"], perm=perm)
    ids = pq.read_table(f"{BASE}/test.parquet", columns=["request_id"]) \
        .column("request_id").to_pandas()
    ids.to_csv(f"{OUT}/test_ids.csv", index=False)

    bounds = np.linspace(0, n, N_FOLDS + 1).astype(int)
    cut = int(n * (1 - TAIL_FRAC))
    done, failed = [], []
    for tag in tags:
        try:
            run_leg(tag, P, static, T, static_te, Pc, bounds, cut)
            done.append(tag)
        except Exception:
            tb = traceback.format_exc()
            log(f"{tag} FAILED\n{tb}")
            with open(f"{OUT}/zoo2_{tag}.json", "w") as f:
                json.dump({"tag": tag, "status": "error", "error": tb[-3000:]}, f, indent=2)
            failed.append(tag)
        gc.collect()
    log(f"zoo2 batch finished: done={done} failed={failed}")


if __name__ == "__main__":
    main()
