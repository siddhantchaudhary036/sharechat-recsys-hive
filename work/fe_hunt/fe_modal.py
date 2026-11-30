"""Modal GPU run of full_v2.py (Siddhant 2026-11-25 ~14:35: "use modal, don't change learning rates").

One GPU job, two models back to back (checkpointed: a finished model is skipped on relaunch):
  new     = champion base (685) + 30 residual-selected ratios + n,k of 26 stored-ratio columns (82 uploaded cols)
  control = champion base (685)
Fit ALL train rows [0, 1,150,000), early stopping on V2; V2 + test preds from the same model. Harness params, eta 0.05.
Base is rebuilt from the volume cache (/vol/cache, same columns as the local cache) with base_block copied verbatim from
harness.py, and checked bit-for-bit against 1000 locally built train and test rows before training.

  MODAL_PROFILE=modal-acct-b modal run --detach work/fe_hunt/fe_modal.py
"""
import json, os, time
import modal

app = modal.App("fe-hunt")
vol = modal.Volume.from_name("sid-sharechat")
img = modal.Image.debian_slim(python_version="3.12").pip_install("xgboost==3.0.3", "numpy==1.26.4", "pandas==2.2.2", "scikit-learn==1.5.1")
V = "/vol"; OUT = f"{V}/fe_hunt/out"
S, MID = 1_150_000, 1_343_819
PARAMS = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cuda", max_depth=6, eta=0.05,
              subsample=0.85, colsample_bytree=0.7, reg_lambda=10, min_child_weight=20, max_bin=128, seed=0)


def base_block(num, emb, tms, COL):        # verbatim from harness.py (codes unused)
    import numpy as np
    cols = [num]
    E = emb.reshape(len(emb), 14, 32); dots, lat = [], []
    for a in range(7):
        for b in range(7, 14):
            d = np.einsum("ij,ij->i", E[:, a], E[:, b]); dots.append(d)
            lat.append(d + num[:, COL[f"feature{33 + a}"]] + num[:, COL[f"feature{47 + b - 7}"]])
    cols += [np.column_stack(dots), np.column_stack(lat)]
    now = tms.astype(np.float64) / 1000.0; ages = []
    for i in (57, 58, 59):
        r = num[:, COL[f"feature{i}"]].astype(np.float64); ep = np.where(r > 1e11, r / 1000.0, r); ages.append((now - ep) / 86400)
    cols.append(np.column_stack(ages))
    return np.column_stack(cols).astype(np.float32)


def matrix(part, COL, n_new):
    import numpy as np
    num = np.load(f"{V}/cache/{part}_num.npy", mmap_mode="r"); emb = np.load(f"{V}/cache/{part}_emb.npy", mmap_mode="r")
    tms = np.load(f"{V}/cache/{part}_tms.npy"); new = np.load(f"{V}/fe_hunt/new_{'train' if part == 'tr' else 'test'}.npy", mmap_mode="r")
    n = len(tms); X = np.empty((n, 685 + n_new), np.float32)
    for s in range(0, n, 200_000):
        e = min(s + 200_000, n); X[s:e, :685] = base_block(np.asarray(num[s:e]), np.asarray(emb[s:e]), tms[s:e], COL); X[s:e, 685:] = new[s:e]
    ref = np.load(f"{V}/fe_hunt/ref_base_{'train' if part == 'tr' else 'test'}1000.npy")
    ok = np.array_equal(np.nan_to_num(X[:1000, :685], nan=-7), np.nan_to_num(ref, nan=-7))
    print(part, X.shape, "base == local reference:", ok, flush=True); assert ok, part
    return X


@app.function(image=img, gpu="L4", volumes={V: vol}, memory=49152, cpu=8, timeout=3 * 3600)
def run():
    import numpy as np, xgboost as xgb
    from sklearn.metrics import roc_auc_score as A
    vol.reload(); os.makedirs(OUT, exist_ok=True); t0 = time.time()
    meta = json.load(open(f"{V}/cache/meta.json")); COL = {c: j for j, c in enumerate(meta["NUM"])}
    names = json.load(open(f"{V}/fe_hunt/names.json")); n_new = len(names) - 685
    te_id = np.load(f"{V}/cache/te_id.npy", allow_pickle=True); up_id = np.load(f"{V}/fe_hunt/test_ids.npy", allow_pickle=True)
    assert len(te_id) == len(up_id) and (te_id.astype(str) == up_id.astype(str)).all(), "test row order differs"
    y = np.load(f"{V}/cache/y.npy").astype(np.float32); X = matrix("tr", COL, n_new); Xt = matrix("te", COL, n_new)
    for kind in ("new", "control"):
        if os.path.exists(f"{OUT}/{kind}_result.json"): print(kind, "done already, skip"); continue
        k = slice(0, X.shape[1]) if kind == "new" else slice(0, 685); t1 = time.time()
        dtr = xgb.QuantileDMatrix(X[:S, k], label=y[:S], missing=np.nan, max_bin=PARAMS["max_bin"])
        dva = xgb.QuantileDMatrix(X[S:, k], label=y[S:], missing=np.nan, max_bin=PARAMS["max_bin"], ref=dtr)
        b = xgb.train(PARAMS, dtr, 8000, evals=[(dva, "v2")], early_stopping_rounds=100, verbose_eval=100)
        it = (0, b.best_iteration + 1); pv = b.predict(dva, iteration_range=it)
        pt = b.predict(xgb.DMatrix(Xt[:, k], missing=np.nan), iteration_range=it); yv = y[S:]; h = MID - S
        np.save(f"{OUT}/{kind}_v2.npy", pv.astype(np.float32)); np.save(f"{OUT}/{kind}_test.npy", pt.astype(np.float32))
        b.save_model(f"{OUT}/{kind}_model.json")
        r = dict(kind=kind, ncol=k.stop, auc=float(A(yv, pv)), h1=float(A(yv[:h], pv[:h])), h2=float(A(yv[h:], pv[h:])),
                 iters=b.best_iteration + 1, minutes=round((time.time() - t1) / 60, 1), test_mean=float(pt.mean()))
        json.dump(r, open(f"{OUT}/{kind}_result.json", "w"), indent=1); vol.commit(); print(json.dumps(r), flush=True)
        del dtr, dva
    print(f"all done {(time.time() - t0) / 60:.1f} min", flush=True)


@app.local_entrypoint()
def main():
    run.remote()
