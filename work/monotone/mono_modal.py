"""Monotone-constrained XGB leg (Siddhant 25 Nov: "Monotone-constrained XGB (one GPU run)"). V2 only:
fit [0, 1.15M), valid [1.15M, N).

Recipe = exactly the 1771ead8 V2 config used as the N1 control (work/tabr/n1_base_cfg.json: blocks
base+emb_cross+latent+emb_pca, 448 raw emb dims dropped, depth 6, eta .05, 3 parallel trees, seeds 0/1, ES on V2 like
the xgb leg). ONE change: monotone_constraints on the features picked by work/monotone/directions.py (fit rows only;
|bin Spearman| >= 0.9 on the fit window and on both halves, same sign): 25 latent sums + feature214/221/222/223.
The control is NOT re-run: its V2 preds are /vol/tabr2/n1/V2/ctrl_va.npy (AUC 0.84100, identical to the xgb leg).

Checkpoints (resume-safe): each seed -> /vol/mono/V2/mono_s{seed}.json + _va.npy + .ubj (booster), committed at once;
finished seeds are skipped on relaunch. Final -> /vol/mono/V2/mono.json + mono_va.npy (2-seed prob mean, as the xgb leg).
Usage: modal deploy work/monotone/mono_modal.py ; python work/monotone/mono_modal.py launch [smoke_rows]
"""
import json, os, sys, time
import modal

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "sid"))
app = modal.App("mono-xgb")
vol = modal.Volume.from_name("sid-sharechat")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("xgboost==3.0.3", "numpy==2.2.6", "pandas==2.2.3", "pyarrow==19.0.1", "scikit-learn==1.6.1",
                      "optuna==4.2.1", "catboost==1.2.8", "torch==2.6.0")
         .add_local_python_source("sid_xgb_modal"))
V = "/vol"; OUT = f"{V}/mono/V2"


def _p(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


@app.function(image=image, gpu="L4", volumes={V: vol}, cpu=8, memory=65536, timeout=3 * 3600, max_containers=1,
              retries=modal.Retries(max_retries=3, initial_delay=5.0))   # XGB 3.0.3 cuMemCreate flake on L4 (LESSONS)
def run(cfg: dict, dirs: dict, smoke: int = 0):
    import numpy as np
    import sid_xgb_modal as S
    from sklearn.metrics import roc_auc_score
    vol.reload(); os.makedirs(OUT, exist_ok=True)
    tag = f"mono_smoke{smoke}" if smoke else "mono"
    if smoke: cfg = dict(cfg, smoke=smoke)
    D = S._prepare(cfg); params = S._base_params(cfg)
    idx = {n: i for i, n in enumerate(D["names"])}
    miss = [n for n in dirs if n not in idx]
    assert not miss, f"constraint features missing from the matrix: {miss}"
    assert not any(D["cats"][idx[n]] for n in dirs), "a constrained feature is categorical"
    cons = [0] * len(D["names"])
    for n, d in dirs.items(): cons[idx[n]] = int(d)
    params["monotone_constraints"] = "(" + ",".join(map(str, cons)) + ")"
    _p(f"{len(D['names'])} features, {sum(c != 0 for c in cons)} constrained, fit {len(D['fit'])} va {len(D['va'])}")
    dtr, dva = S._dmats(D, cfg, params); yv = D["y"][D["va"]]; runs, preds = [], []
    for s in cfg.get("seeds", [0, 1]):
        base = f"{OUT}/{tag}_s{s}"
        if os.path.exists(base + ".json"):
            runs.append(json.load(open(base + ".json"))); preds.append(np.load(base + "_va.npy")); _p("skip seed", s); continue
        t0 = time.time(); r, pv, bst = S._fit_one(D, cfg, params, dtr, dva, s)
        g = bst.get_score(importance_type="total_gain"); tot = sum(g.values()) or 1
        r.update(minutes=(time.time() - t0) / 60, cons_gain_share=float(sum(v for k, v in g.items() if k in dirs) / tot),
                 top_gain={k: v / tot for k, v in sorted(g.items(), key=lambda kv: -kv[1])[:40]})
        np.save(base + "_va.npy", pv.astype(np.float32)); bst.save_model(base + ".ubj")
        json.dump(r, open(base + ".json", "w")); vol.commit(); _p("seed", s, {k: r[k] for k in ("auc", "best_iter", "minutes", "cons_gain_share")})
        runs.append(r); preds.append(pv)
    pm = np.mean(preds, 0)
    res = dict(arm=tag, auc=float(roc_auc_score(yv, pm)), runs=runs, n_feat=len(D["names"]), n_cons=len(dirs),
               constraints=dirs, smoke=smoke, cfg={k: v for k, v in cfg.items() if k != "drop"})
    if not smoke and os.path.exists(f"{V}/tabr2/n1/V2/ctrl_va.npy"):
        c = np.load(f"{V}/tabr2/n1/V2/ctrl_va.npy"); res["ctrl_auc"] = float(roc_auc_score(yv, c))
        res["corr_ctrl"] = float(np.corrcoef(pm, c)[0, 1])
    np.save(f"{OUT}/{tag}_va.npy", pm.astype(np.float32)); json.dump(res, open(f"{OUT}/{tag}.json", "w")); vol.commit()
    _p("DONE", tag, res["auc"], res.get("ctrl_auc"))
    return {k: res.get(k) for k in ("auc", "ctrl_auc", "corr_ctrl", "n_cons")}


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "launch":
    cfg = json.load(open(os.path.join(ROOT, "work/tabr/n1_base_cfg.json")))
    cfg = dict(cfg, name="mono__V2", wave="mono")
    dj = json.load(open(os.path.join(HERE, "results/directions.json")))["feats"]
    dirs = {n: v["dir"] for n, v in dj.items() if v["dir"] != 0}
    smoke = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    f = modal.Function.from_name("mono-xgb", "run")
    c = f.spawn(cfg, dirs, smoke); print("spawned", c.object_id, "constraints", len(dirs), "smoke", smoke)
