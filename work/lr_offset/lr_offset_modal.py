"""LR-offset XGB leg (Siddhant 25 Nov ~13:30, "Boost from the recommender's logit", one GPU run). V2 only.

Idea: the pretrained recommender's user x video embeddings already give a strong linear score: logistic regression on the
49 raw user x video dots + 14 bias-like scalars (feature33-39, 47-53) reaches ~0.81 AUC. The stacked version of that
score as a FEATURE (linemb, LOG 24 Nov 15:30) lost -0.00013 on 4 folds and took 32% of the split gain: XGB leaned on it
and lost finer splits. Here the LR logit is the XGB base_margin instead: boosting starts from it and the trees only
learn the correction; there is no column to split on. Everything else is exactly the 1771ead8 V2 recipe
(work/tabr/n1_base_cfg.json: blocks base+emb_cross+latent+emb_pca, 448 raw emb dims dropped, depth 6, eta .05,
3 parallel trees, seeds 0/1, ES 100 on V2 like the original). Control = existing 1771ead8 V2 preds (registry, 0.84100;
the N1 run reproduced them bit-exactly in this image), so only the offset arm runs.

LR: fit on fit rows [0, 1.15M) only (63 params on 1.15M rows, so in-sample fit-row logits are ~ out-of-sample: no OOB
needed, unlike a stacked feature). Same standardisation as sid_xgb_modal._bil_inputs (fit-window sample stats, NaN -> 0).
Checkpoints (volume sid-sharechat, /vol/lr_offset/V2/): lr.npz (coef, stats, logits all train rows); per seed
s{seed}.json + s{seed}_va.npy + s{seed}.ubj (V2 weights); final lrm.json + lrm_va.npy. Relaunch skips finished units.
Usage: modal deploy lr_offset_modal.py ; python lr_offset_modal.py launch [smoke_rows]
"""
import json, os, sys, time
import modal

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "sid"))
app = modal.App("lr-offset")
vol = modal.Volume.from_name("sid-sharechat")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("xgboost==3.0.3", "numpy==2.2.6", "pandas==2.2.3", "pyarrow==19.0.1", "scikit-learn==1.6.1",
                      "optuna==4.2.1", "catboost==1.2.8")
         .add_local_python_source("sid_xgb_modal"))
V = "/vol"; OUT = f"{V}/lr_offset/V2"; F = 1_150_000
CFG_PATH = os.path.join(ROOT, "work", "tabr", "n1_base_cfg.json")
CFG = json.load(open(CFG_PATH)) if os.path.exists(CFG_PATH) else None


def _p(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def lr_logit():
    """Logistic regression on [49 dots, 14 biases] fit on rows [0, F); returns logits for all train rows (float32)."""
    import numpy as np
    import sid_xgb_modal as S
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    path = f"{OUT}/lr.npz"
    if os.path.exists(path):
        z = np.load(path); _p("skip LR (done)", float(z["v2_auc"])); return z["s"]
    M = S._meta(); L, NUM = M["LIST"], M["NUM"]
    ui = [L.index(f"feature{i}") for i in range(26, 33)]; vi = [L.index(f"feature{i}") for i in range(40, 47)]
    bias = [NUM.index(f"feature{i}") for i in list(range(33, 40)) + list(range(47, 54))]
    E = np.load(f"{V}/cache/tr_emb.npy", mmap_mode="r"); Xn = np.load(f"{V}/cache/tr_num.npy", mmap_mode="r")
    y = np.load(f"{V}/cache/y.npy").astype(np.int8); N = len(y)
    D = np.empty((N, 49), np.float32)
    for lo in range(0, N, 200_000):
        e = np.nan_to_num(np.asarray(E[lo:lo + 200_000], dtype=np.float32)).reshape(-1, 14, 32)
        D[lo:lo + 200_000] = np.einsum("npd,nqd->npq", e[:, ui], e[:, vi]).reshape(-1, 49)
    Z = np.hstack([D, np.asarray(Xn[:, bias], dtype=np.float32)]); del D
    r = np.random.default_rng(0).choice(F, 200_000, replace=False)
    mu, sd = np.nanmean(Z[r], 0), np.nanstd(Z[r], 0) + 1e-6
    Z = np.nan_to_num((Z - mu) / sd).astype(np.float32)
    m = LogisticRegression(C=1.0, max_iter=500, tol=1e-6).fit(Z[:F], y[:F])
    s = (Z @ m.coef_[0] + m.intercept_[0]).astype(np.float32)
    fa, va = float(roc_auc_score(y[:F], s[:F])), float(roc_auc_score(y[F:], s[F:]))
    _p(f"LR fit AUC {fa:.5f}  V2 AUC {va:.5f}")
    os.makedirs(OUT, exist_ok=True)
    np.savez(path + ".tmp.npz", s=s, coef=m.coef_[0], intercept=m.intercept_, mu=mu, sd=sd, fit_auc=fa, v2_auc=va)
    os.replace(path + ".tmp.npz", path); vol.commit()
    return s


@app.function(image=image, gpu="L4", volumes={V: vol}, cpu=8, memory=65536, timeout=3 * 3600, max_containers=1,
              retries=modal.Retries(max_retries=3, initial_delay=5.0))   # XGB 3.0.3 cuMemCreate flake on L4 (LESSONS)
def run(cfg: dict, smoke: int = 0):
    import numpy as np, xgboost as xgb
    import sid_xgb_modal as S
    from sklearn.metrics import roc_auc_score
    vol.reload(); os.makedirs(OUT, exist_ok=True); t0 = time.time()
    s = lr_logit()
    D = S._prepare(cfg); params = S._base_params(cfg)
    if smoke:
        D["fit"] = D["fit"][::max(1, len(D["fit"]) // smoke)]; D["va"] = D["va"][::max(1, len(D["va"]) // smoke)]
    tag = f"smoke{smoke}_" if smoke else ""
    ft = ["c" if c else "q" for c in D["cats"]]
    dtr = xgb.QuantileDMatrix(D["X"][D["fit"]], label=D["y"][D["fit"]], base_margin=s[D["fit"]], feature_names=D["names"],
                              feature_types=ft, enable_categorical=True, max_bin=params["max_bin"])
    dva = xgb.QuantileDMatrix(D["X"][D["va"]], label=D["y"][D["va"]], base_margin=s[D["va"]], ref=dtr,
                              feature_names=D["names"], feature_types=ft, enable_categorical=True, max_bin=params["max_bin"])
    _p(f"matrices ready {(time.time() - t0) / 60:.1f} min, n_feat {len(D['names'])}, fit {len(D['fit'])}, va {len(D['va'])}")
    yv = D["y"][D["va"]]; runs, preds, gain = [], [], {}
    for seed in cfg.get("seeds", [0, 1]):
        rp = f"{OUT}/{tag}s{seed}.json"
        if os.path.exists(rp):
            runs.append(json.load(open(rp))); preds.append(np.load(f"{OUT}/{tag}s{seed}_va.npy")); _p("skip seed", seed); continue
        r, pv, bst = S._fit_one(D, cfg, params, dtr, dva, seed)     # predict(dva) adds dva's base_margin
        mt = bst.predict(dva, output_margin=True, iteration_range=(0, r["best_iter"]))
        r["trees_only_auc"] = float(roc_auc_score(yv, mt - s[D["va"]]))  # what the trees add on their own
        r["offset_only_auc"] = float(roc_auc_score(yv, s[D["va"]]))
        g = bst.get_score(importance_type="total_gain"); tot = sum(g.values()) or 1
        r["top_gain"] = {k: v / tot for k, v in sorted(g.items(), key=lambda kv: -kv[1])[:40]}
        bst.save_model(f"{OUT}/{tag}s{seed}.ubj"); np.save(f"{OUT}/{tag}s{seed}_va.npy", pv.astype(np.float32))
        json.dump(r, open(rp, "w")); vol.commit(); _p("seed", seed, {k: v for k, v in r.items() if k != "top_gain"})
        runs.append(r); preds.append(pv)
    pm = np.mean(preds, 0)
    res = dict(arm="lrm", auc=float(roc_auc_score(yv, pm)), seeds=[r["auc"] for r in runs],
               best_iters=[r["best_iter"] for r in runs], trees_only=[r["trees_only_auc"] for r in runs],
               offset_only=runs[0]["offset_only_auc"], n_feat=len(D["names"]), smoke=smoke, cfg=cfg, params=params,
               minutes=(time.time() - t0) / 60, top_gain=runs[0]["top_gain"])
    np.save(f"{OUT}/{tag}lrm_va.npy", pm.astype(np.float32)); json.dump(res, open(f"{OUT}/{tag}lrm.json", "w")); vol.commit()
    _p("DONE", res["auc"], res["seeds"], res["best_iters"])
    return {k: v for k, v in res.items() if k not in ("top_gain", "cfg", "params")}


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "launch":
    f = modal.Function.from_name("lr-offset", "run")
    smoke = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    c = f.spawn(CFG, smoke); print("spawned", c.object_id, "smoke", smoke)
