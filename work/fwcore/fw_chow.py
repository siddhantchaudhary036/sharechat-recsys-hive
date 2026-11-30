"""fwcore (Siddhant ~22:55): stable-core XGB + feature_weights on feature54 (copy of work/timescreen/chow_xgb.py,
own app name so timescreen's app is untouched; adds `fw` = {column position: weight} via dtrain.set_info(feature_weights)).
Original doc: Pruned-recipe XGB family on Modal modal-acct-c (Siddhant 2026-11-25 17:30: run on chow, <= 3 GPUs at a time, keep >= $10).
Same model code as pruned_modal.py, but reads prebuilt matrices from volume ts-sharechat (uploaded from local
out/fe_hunt/full/X_*.npy minus the 137 drift-flagged columns = 630 cols; keep630_of767.json maps them back).
Fit [0, 1.15M), early stop on V2, V2 + test preds from the same model. Checkpoint: finished tags are skipped.

  MODAL_PROFILE=modal-acct-c MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy work/timescreen/chow_xgb.py
  python work/timescreen/queue_chow.py      # spawns the job list, <= 3 at a time, budget guard
"""
import json, os, time
import modal

app = modal.App("fwcore-xgb")
vol = modal.Volume.from_name("ts-sharechat")
img = modal.Image.debian_slim(python_version="3.12").pip_install("xgboost==2.1.4", "numpy==1.26.4", "scikit-learn==1.5.1")  # 3.0.3 hit cuMemCreate INVALID_VALUE on chow L4
V = "/ts"; OUT = f"{V}/out"; S, MID = 1_150_000, 1_343_819
PARAMS = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cuda", max_depth=6, eta=0.05,
              subsample=0.85, colsample_bytree=0.7, reg_lambda=10, min_child_weight=20, max_bin=128, seed=0)   # = fe_modal


@app.function(image=img, gpu=["H100", "A100", "L4", "A10G"], volumes={V: vol}, memory=40960, cpu=4, timeout=2 * 3600)
def run(tag: str, seed: int = 0, over: dict = None, neg_frac: float = None, keep_only: list = None, rounds: int = 8000,
        extra: str = None, full_rounds: int = None, fw: dict = None):
    import numpy as np, xgboost as xgb
    from sklearn.metrics import roc_auc_score as A
    vol.reload(); os.makedirs(OUT, exist_ok=True); t0 = time.time()
    if os.path.exists(f"{OUT}/{tag}_result.json"): print("done already"); return json.load(open(f"{OUT}/{tag}_result.json"))
    import glob
    X = np.concatenate([np.load(p) for p in sorted(glob.glob(f"{V}/X630_train_part*.npy"))])
    Xt = np.concatenate([np.load(p) for p in sorted(glob.glob(f"{V}/X630_test_part*.npy"))]); y = np.load(f"{V}/y.npy")
    assert X.shape == (1_537_638, 630) and Xt.shape == (1_037_090, 630) and len(y) == len(X), (X.shape, Xt.shape)
    keep = np.array(keep_only) if keep_only else np.arange(X.shape[1])
    v2_only = False
    if extra:   # extra columns (e.g. PCA16 block summaries, N1b neighbour cols) appended after the kept columns
        tr_parts = sorted(glob.glob(f"{V}/{extra}_train_part*.npy")) or [f"{V}/{extra}_train.npy"]
        E = np.concatenate([np.load(p) for p in tr_parts]); assert len(E) == len(X), E.shape
        X = np.hstack([X[:, keep], E]); del E
        if os.path.exists(f"{V}/{extra}_test.npy"): Xt = np.hstack([Xt[:, keep], np.load(f"{V}/{extra}_test.npy")])
        else: v2_only = True; Xt = None          # no test-row features yet: V2 check only, no test preds
        keep = np.arange(X.shape[1])
    P = {**PARAMS, "seed": seed, **(over or {})}; print(tag, "cols", len(keep), P, "neg_frac", neg_frac, "fw", fw, flush=True)
    def fwset(d):
        if fw:
            w = np.ones(len(keep), dtype=np.float32)
            for k, v in fw.items(): w[int(k)] = float(v)
            d.set_info(feature_weights=w)
        return d
    if full_rounds:   # FULL refit: all train rows, fixed rounds, no eval set; test preds + model only
        fit = np.arange(len(y))
        if neg_frac:
            r = np.random.default_rng(1000 + seed).random(len(y)); fit = np.where((y == 1) | (r < neg_frac))[0]
        dtr = fwset(xgb.QuantileDMatrix(np.asarray(X)[fit][:, keep], label=y[fit], missing=np.nan, max_bin=P["max_bin"]))
        b = xgb.train(P, dtr, full_rounds, verbose_eval=False)
        pt = b.predict(xgb.DMatrix(np.asarray(Xt)[:, keep], missing=np.nan))
        if neg_frac: w = neg_frac; pt = pt * w / (pt * w + 1 - pt)
        assert len(pt) == 1_037_090 and np.isfinite(pt).all()
        np.save(f"{OUT}/{tag}_test.npy", pt.astype(np.float32)); b.save_model(f"{OUT}/{tag}_model.json")
        r = dict(tag=tag, seed=seed, over=over, fw=fw, neg_frac=neg_frac, nfit=int(len(fit)), ncol=int(len(keep)), full=True,
                 rounds=int(full_rounds), minutes=round((time.time() - t0) / 60, 1), test_mean=float(pt.mean()))
        json.dump(r, open(f"{OUT}/{tag}_result.json", "w"), indent=1); vol.commit(); print(json.dumps(r), flush=True)
        return r
    fit = np.arange(S)
    if neg_frac:
        r = np.random.default_rng(1000 + seed).random(S); fit = np.where((y[:S] == 1) | (r < neg_frac))[0]
    Xf = np.asarray(X[:S])[fit][:, keep]; dtr = fwset(xgb.QuantileDMatrix(Xf, label=y[fit], missing=np.nan, max_bin=P["max_bin"])); del Xf
    dva = xgb.QuantileDMatrix(np.asarray(X[S:])[:, keep], label=y[S:], missing=np.nan, max_bin=P["max_bin"], ref=dtr)
    es = None if P.get("booster") == "dart" else 100
    b = xgb.train(P, dtr, rounds, evals=[(dva, "v2")], early_stopping_rounds=es, verbose_eval=200)
    it = (0, b.best_iteration + 1) if es else (0, rounds); pv = b.predict(dva, iteration_range=it)
    pt = np.full(1, np.nan) if v2_only else b.predict(xgb.DMatrix(np.asarray(Xt)[:, keep], missing=np.nan), iteration_range=it)
    yv = y[S:]; h = MID - S
    if neg_frac:
        w = neg_frac; pv = pv * w / (pv * w + 1 - pv); pt = pt * w / (pt * w + 1 - pt)
    np.save(f"{OUT}/{tag}_v2.npy", pv.astype(np.float32))
    if not v2_only: np.save(f"{OUT}/{tag}_test.npy", pt.astype(np.float32))
    b.save_model(f"{OUT}/{tag}_model.json")
    r = dict(tag=tag, seed=seed, over=over, fw=fw, neg_frac=neg_frac, nfit=int(len(fit)), ncol=int(len(keep)), auc=float(A(yv, pv)),
             h1=float(A(yv[:h], pv[:h])), h2=float(A(yv[h:], pv[h:])), iters=int(it[1]), minutes=round((time.time() - t0) / 60, 1),
             test_mean=float(pt.mean()))
    json.dump(r, open(f"{OUT}/{tag}_result.json", "w"), indent=1); vol.commit(); print(json.dumps(r), flush=True)
    return r
