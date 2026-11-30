"""Stable-core XGB + 17 affinity columns on Modal modal-acct-c (same model code / params as work/timescreen/chow_xgb.py stable
core: eta .05 depth 6, mcw 80, colsample .5, num_parallel_tree 3). Reads X630 parts from volume ts-sharechat, affinity
columns from /ts/affinity/aff_{src}_train.npy + aff_test.npy (uploaded from out/affinity/).
  mode "v2"  : fit [0, 1.15M) with src "v2" features, ES 100 on V2; saves V2 + test preds + model.
  mode "full": fit ALL 1,537,638 rows with src "full" features, fixed rounds (= V2 best_iter x 1.155); test preds + model.
Checkpoint: a finished tag is skipped (result json on the volume).

  deploy : MODAL_PROFILE=modal-acct-c MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy work/affinity/aff_modal.py
  run    : python work/affinity/launch.py v2 <seed> [src]          (one job, waits, appends results/gpu_runs.jsonl)
  refit  : python work/affinity/launch.py full <seed> <rounds>     (full refit: ONLY with Siddhant's OK)
"""
import json, os, time
import modal

app = modal.App("aff-chow-xgb")
vol = modal.Volume.from_name("ts-sharechat")
img = modal.Image.debian_slim(python_version="3.12").pip_install("xgboost==2.1.4", "numpy==1.26.4", "scikit-learn==1.5.1")
V = "/ts"; OUT = f"{V}/affinity/out"; S, N, MID = 1_150_000, 1_537_638, 1_343_819
PARAMS = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cuda", max_depth=6, eta=0.05,
              subsample=0.85, colsample_bytree=0.5, reg_lambda=10, min_child_weight=80, num_parallel_tree=3, max_bin=128)


@app.function(image=img, gpu=["L4", "A10G", "T4"], volumes={V: vol}, memory=40960, cpu=4, timeout=2 * 3600)
def run(tag: str, seed: int, mode: str = "v2", src: str = "v2", core: list = None, rounds: int = 8000, use_aff: bool = True, aff_cols: list = None):
    import glob, numpy as np, xgboost as xgb
    from sklearn.metrics import roc_auc_score as A
    vol.reload(); os.makedirs(OUT, exist_ok=True); t0 = time.time()
    if os.path.exists(f"{OUT}/{tag}_result.json"): print("done already"); return json.load(open(f"{OUT}/{tag}_result.json"))
    X = np.concatenate([np.load(p) for p in sorted(glob.glob(f"{V}/X630_train_part*.npy"))])[:, core]
    Xt = np.concatenate([np.load(p) for p in sorted(glob.glob(f"{V}/X630_test_part*.npy"))])[:, core]; y = np.load(f"{V}/y.npy")
    assert X.shape == (N, len(core)) and len(Xt) == 1_037_090
    if use_aff:
        ac = slice(None) if aff_cols is None else aff_cols   # e.g. list(range(15)) = z-scores only, no count columns
        X = np.hstack([X, np.load(f"{V}/affinity/aff_{src}_train.npy")[:, ac]]); Xt = np.hstack([Xt, np.load(f"{V}/affinity/aff_test.npy")[:, ac]])
    P = {**PARAMS, "seed": seed}; print(tag, mode, src, "cols", X.shape[1], P, flush=True)
    fit = np.arange(S) if mode == "v2" else np.arange(N)
    dtr = xgb.QuantileDMatrix(X[fit], label=y[fit], missing=np.nan, max_bin=128)
    if mode == "v2":
        dva = xgb.QuantileDMatrix(X[S:], label=y[S:], missing=np.nan, max_bin=128, ref=dtr)
        b = xgb.train(P, dtr, rounds, evals=[(dva, "v2")], early_stopping_rounds=100, verbose_eval=200)
        it = (0, b.best_iteration + 1); pv = b.predict(dva, iteration_range=it); np.save(f"{OUT}/{tag}_v2.npy", pv.astype(np.float32))
    else:
        b = xgb.train(P, dtr, rounds, verbose_eval=200); it = (0, rounds); pv = None
    pt = b.predict(xgb.DMatrix(Xt, missing=np.nan), iteration_range=it)
    np.save(f"{OUT}/{tag}_test.npy", pt.astype(np.float32)); b.save_model(f"{OUT}/{tag}_model.json")
    r = dict(tag=tag, seed=seed, mode=mode, src=src, use_aff=use_aff, ncol=int(X.shape[1]), iters=int(it[1]),
             minutes=round((time.time() - t0) / 60, 1), test_mean=float(pt.mean()))
    if pv is not None:
        yv = y[S:]; h = MID - S; r.update(auc=float(A(yv, pv)), h1=float(A(yv[:h], pv[:h])), h2=float(A(yv[h:], pv[h:])))
    json.dump(r, open(f"{OUT}/{tag}_result.json", "w"), indent=1); vol.commit(); print(json.dumps(r), flush=True)
    return r
