"""Idea #5 (round 2): drift-robust CatBoost = numeric CatBoost on the stable-core columns (champion base minus the 137
drift cols, 548), on chow. The cb leg (092d9e81) uses ID categoricals that are not in these matrices, so this is a new
CatBoost leg, not a copy of cb. Fit [0, 1.15M), early stop on V2, V2 + test preds from the same model.
  MODAL_PROFILE=modal-acct-c MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy work/timescreen/chow_cb.py
  python -c "import modal,json; ..."   (see queue_chow2.py batch 8)
"""
import json, os, time, glob
import modal

app = modal.App("ts-chow-cb")
vol = modal.Volume.from_name("ts-sharechat")
img = modal.Image.debian_slim(python_version="3.11").pip_install("catboost==1.2.8", "numpy==1.26.4", "scikit-learn==1.6.1")
V = "/ts"; OUT = f"{V}/out"; S, MID = 1_150_000, 1_343_819


@app.function(image=img, gpu=["L4", "A10G", "T4"], volumes={V: vol}, memory=49152, cpu=8, timeout=3 * 3600)
def run(tag: str, seed: int = 0, keep_only: list = None, params: dict = None):
    import numpy as np
    from catboost import CatBoostClassifier, Pool
    from sklearn.metrics import roc_auc_score as A
    vol.reload(); os.makedirs(OUT, exist_ok=True); t0 = time.time()
    if os.path.exists(f"{OUT}/{tag}_result.json"): return json.load(open(f"{OUT}/{tag}_result.json"))
    X = np.concatenate([np.load(p) for p in sorted(glob.glob(f"{V}/X630_train_part*.npy"))])
    Xt = np.concatenate([np.load(p) for p in sorted(glob.glob(f"{V}/X630_test_part*.npy"))]); y = np.load(f"{V}/y.npy")
    keep = np.array(keep_only); X, Xt = X[:, keep], Xt[:, keep]
    P = dict(iterations=6000, learning_rate=0.05, depth=8, l2_leaf_reg=10, border_count=128, loss_function="Logloss",
             eval_metric="AUC", task_type="GPU", devices="0", random_seed=seed, od_type="Iter", od_wait=150, verbose=250)
    P.update(params or {}); print(tag, X.shape, P, flush=True)
    m = CatBoostClassifier(**P); m.fit(Pool(X[:S], y[:S]), eval_set=Pool(X[S:], y[S:]), use_best_model=True)
    pv = m.predict_proba(X[S:])[:, 1]; pt = m.predict_proba(Xt)[:, 1]; yv = y[S:]; h = MID - S
    np.save(f"{OUT}/{tag}_v2.npy", pv.astype(np.float32)); np.save(f"{OUT}/{tag}_test.npy", pt.astype(np.float32))
    m.save_model(f"{OUT}/{tag}_model.cbm")
    r = dict(tag=tag, seed=seed, params=P, ncol=int(len(keep)), auc=float(A(yv, pv)), h1=float(A(yv[:h], pv[:h])),
             h2=float(A(yv[h:], pv[h:])), iters=int(m.get_best_iteration() + 1), minutes=round((time.time() - t0) / 60, 1),
             test_mean=float(pt.mean()))
    json.dump(r, open(f"{OUT}/{tag}_result.json", "w"), indent=1); vol.commit(); print(json.dumps(r), flush=True)
    return r
