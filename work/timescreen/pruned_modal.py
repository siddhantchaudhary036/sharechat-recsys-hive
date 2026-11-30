"""Idea 3 (ai-deep-research): fe_new XGB recipe (work/fe_hunt/fe_modal.py, 'new' = champion base 685 + 82 fe cols)
minus the drift-flagged blocks from work/timescreen/screen.py. Fit [0, 1.15M), early stop on V2, V2 + test preds from the
same model (the fe_new leg contract). Harness params, eta 0.05. Checkpointed per arm.

  MODAL_PROFILE=modal-acct-b MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy work/timescreen/pruned_modal.py
  python -c "import modal,json; modal.Function.from_name('timescreen-pruned','run').spawn('<arm>', json.load(open('work/timescreen/results/drop_<arm>.json')), 0)"
"""
import json, os, time
import modal
from fe_modal import img, V, S, MID, PARAMS, matrix

app = modal.App("timescreen-pruned")
vol = modal.Volume.from_name("sid-sharechat")
OUT = f"{V}/timescreen/out"


@app.function(image=img.add_local_python_source("fe_modal"), gpu="L4", volumes={V: vol}, memory=49152, cpu=8, timeout=3 * 3600)
def run(arm: str, drop: list, seed: int = 0, over: dict = None, neg_frac: float = None, keep_only: list = None):
    """over: XGB param overrides (ideas 4/5); neg_frac: keep all positives + this share of fit negatives (seeded),
    preds recalibrated p' = p*w / (p*w + 1 - p) (idea 5b); keep_only: column indices to use instead of 'all minus drop'."""
    import numpy as np, xgboost as xgb
    from sklearn.metrics import roc_auc_score as A
    vol.reload(); os.makedirs(OUT, exist_ok=True); t0 = time.time(); tag = f"{arm}_s{seed}"
    if os.path.exists(f"{OUT}/{tag}_result.json"): print("done already"); return
    meta = json.load(open(f"{V}/cache/meta.json")); COL = {c: j for j, c in enumerate(meta["NUM"])}
    names = json.load(open(f"{V}/fe_hunt/names.json")); n_new = len(names) - 685
    te_id = np.load(f"{V}/cache/te_id.npy", allow_pickle=True); up_id = np.load(f"{V}/fe_hunt/test_ids.npy", allow_pickle=True)
    assert len(te_id) == len(up_id) and (te_id.astype(str) == up_id.astype(str)).all(), "test row order differs"
    y = np.load(f"{V}/cache/y.npy").astype(np.float32); X = matrix("tr", COL, n_new); Xt = matrix("te", COL, n_new)
    keep = np.array(keep_only) if keep_only else np.array([j for j in range(X.shape[1]) if j not in set(drop)])
    print(arm, "cols", len(keep), "over", over, "neg_frac", neg_frac, flush=True)
    P = {**PARAMS, "seed": seed, **(over or {})}
    fit = np.arange(S)
    if neg_frac:
        r = np.random.default_rng(1000 + seed).random(S); fit = np.where((y[:S] == 1) | (r < neg_frac))[0]
    dtr = xgb.QuantileDMatrix(X[fit][:, keep], label=y[fit], missing=np.nan, max_bin=P["max_bin"])
    dva = xgb.QuantileDMatrix(X[S:][:, keep], label=y[S:], missing=np.nan, max_bin=P["max_bin"], ref=dtr)
    b = xgb.train(P, dtr, 8000, evals=[(dva, "v2")], early_stopping_rounds=100, verbose_eval=200)
    it = (0, b.best_iteration + 1); pv = b.predict(dva, iteration_range=it)
    pt = b.predict(xgb.DMatrix(Xt[:, keep], missing=np.nan), iteration_range=it); yv = y[S:]; h = MID - S
    if neg_frac:
        w = neg_frac; pv = pv * w / (pv * w + 1 - pv); pt = pt * w / (pt * w + 1 - pt)
    np.save(f"{OUT}/{tag}_v2.npy", pv.astype(np.float32)); np.save(f"{OUT}/{tag}_test.npy", pt.astype(np.float32))
    b.save_model(f"{OUT}/{tag}_model.json")
    r = dict(arm=arm, seed=seed, over=over, neg_frac=neg_frac, nfit=int(len(fit)), ncol=len(keep), auc=float(A(yv, pv)), h1=float(A(yv[:h], pv[:h])), h2=float(A(yv[h:], pv[h:])),
             iters=b.best_iteration + 1, minutes=round((time.time() - t0) / 60, 1), test_mean=float(pt.mean()))
    json.dump(r, open(f"{OUT}/{tag}_result.json", "w"), indent=1); vol.commit(); print(json.dumps(r), flush=True)
    return r
