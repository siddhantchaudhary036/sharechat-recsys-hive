"""N2 hypothesis test (tabr path, 25 Nov ~22:00): is N1b's gain mostly a COLUMN-SAMPLING effect?

Evidence: in the N1b A / B boosters the neighbour gain sits almost entirely in n1_video_k10/k100_feature54 (~7.5% of
13%); feature54 is constant within an item and 81% of video neighbours are the same item, so those columns are
near-copies of XGB's #2 feature. With colsample_bytree 0.5, extra copies raise the chance a tree can see feature54.
Arms (sid 1771ead8 V2 recipe, ES on V2 like the xgb leg; one container per (arm, seed), H100, in parallel):
  dup54  : + 2 exact copies of feature54                 fw54 : feature_weights 3x for feature54 (no new columns)
  cs07   : colsample_bytree 0.7                          cs10 : colsample_bytree 1.0 (no column sampling)
Outputs /vol/tabr2/n2/V2/{arm}_s{seed}.json / _va.npy / .ubj on krishna sid-sharechat (cache via tf-sharechat).
Usage: modal deploy work/tabr/n2_modal.py; python work/tabr/n2_modal.py launch
"""
import json, os, sys, time
import modal

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "sid"), HERE]
app = modal.App("tabr-n2")
vol = modal.Volume.from_name("sid-sharechat"); tfvol = modal.Volume.from_name("tf-sharechat")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("xgboost==3.0.3", "numpy==2.2.6", "pandas==2.2.3", "pyarrow==19.0.1", "scikit-learn==1.6.1",
                      "optuna==4.2.1", "catboost==1.2.8")
         .add_local_python_source("sid_xgb_modal", "n1b_core"))
V = "/vol"; OUT = f"{V}/tabr2/n2/V2"
_cfgp = os.path.join(HERE, "n1_base_cfg.json"); CFG = json.load(open(_cfgp)) if os.path.exists(_cfgp) else None
ARMS = {"dup54": dict(dup={"feature54": 2}), "fw54": dict(fw={"feature54": 3.0}),
        "cs07": dict(params={"colsample_bytree": 0.7}), "cs10": dict(params={"colsample_bytree": 1.0}),
        # round 2 (22:08, after fw54 +0.00019): stronger / wider importance-weighted column sampling
        "fw54x6": dict(fw={"feature54": 6.0}),
        "fwtop5x3": dict(fw={c: 3.0 for c in ("latent_u4_v6", "feature54", "latent_u6_v3", "feature493", "xdot_u6_v3")}),
        "fwtop10x3": dict(fw={c: 3.0 for c in ("latent_u4_v6", "feature54", "latent_u6_v3", "xdot_u6_v3", "feature493",
                                               "feature515", "feature352", "feature419", "feature514", "feature418")}),
        # round 3 (22:30, Siddhant "lean in"): dose, importance-weighted sampling, per-node sampling, N1b A + fw54
        "ctrl": dict(), "fw54x2": dict(fw={"feature54": 2.0}), "fw54x4": dict(fw={"feature54": 4.0}),
        "fwgain": dict(fw="gain"),
        "bynode": dict(params={"colsample_bytree": 1.0, "colsample_bynode": 0.5}),
        "bynode_fw54": dict(params={"colsample_bytree": 1.0, "colsample_bynode": 0.5}, fw={"feature54": 3.0}),
        "A_fw54": dict(n1bA=True, fw={"feature54": 3.0}),
        "B_fw54": dict(n1bA=True, rule="B", fw={"feature54": 3.0})}     # 22:40 Siddhant: N1b arm B cols + fw54


def _link_work(work="/work"):
    os.makedirs(f"{work}/cache", exist_ok=True)
    for f in os.listdir("/tf/cache"):
        if not os.path.exists(f"{work}/cache/{f}"): os.symlink(f"/tf/cache/{f}", f"{work}/cache/{f}")
    for d in ("feat", "results"):
        if not os.path.exists(f"{work}/{d}"): os.symlink(f"{V}/{d}", f"{work}/{d}")
    return work


@app.function(image=image, gpu="H100", volumes={V: vol, "/tf": tfvol}, cpu=8, memory=49152, timeout=2 * 3600,
              max_containers=24, retries=modal.Retries(max_retries=2, initial_delay=5.0))
def run(cfg: dict, arm: str, seed: int, final: bool = False, rounds: int = 0):
    import numpy as np, xgboost as xgb
    import sid_xgb_modal as S
    from sklearn.metrics import roc_auc_score
    vol.reload(); S.V = _link_work(); os.makedirs(OUT, exist_ok=True); t0 = time.time()
    spec = ARMS[arm]; tag = f"{arm}_s{seed}"
    D = S._prepare(cfg); params = {**S._base_params(cfg), **spec.get("params", {})}
    names = list(D["names"]); X = D["X"]; cats = list(D["cats"])
    for c, k in spec.get("dup", {}).items():
        j = names.index(c); X = np.hstack([X] + [X[:, [j]]] * k); names += [f"{c}_dup{i + 1}" for i in range(k)]; cats += [False] * k
    if spec.get("n1bA"):                       # N1b arm A neighbour columns (cached V2 kNN matrices, the same 124 cols)
        import n1b_core as C
        gain = json.load(open(f"{V}/results/CV/1771ead8__V2.json"))["top_gain"]
        top = [n for n in gain if n in D["names"]][:C.TOP_N]
        cols_all = top + [g for g in C.GROW6 if g in D["names"] and g not in top]
        for sp in ("user", "video"):
            M = np.load(f"{V}/tabr2/n1b/V2/rule{spec.get('rule', 'A')}_{sp}.npy"); keep = C.col_names(sp, top)
            assert M.shape == (len(X), len(C.col_names(sp, cols_all))), (M.shape, len(cols_all))
            X = np.hstack([X, C.select(M, C.col_names(sp, cols_all), keep)]); names += keep; cats += [False] * len(keep)
    Da = dict(D); Da["X"] = X; Da["names"] = names; Da["cats"] = cats
    dtr, dva = S._dmats(Da, cfg, params)
    if spec.get("fw"):
        fw = np.ones(len(names), np.float32)
        if spec["fw"] == "gain":                 # importance-weighted sampling: w = 1 + 4 sqrt(gain share) (1771ead8 V2 gains)
            gain = json.load(open(f"{V}/results/CV/1771ead8__V2.json"))["top_gain"]
            for c, g in gain.items():
                if c in names: fw[names.index(c)] = 1.0 + 4.0 * float(g) ** 0.5
        else:
            for c, w in spec["fw"].items(): fw[names.index(c)] = w
        dtr.set_info(feature_weights=fw)
    r, pv, b = S._fit_one(Da, cfg, params, dtr, dva, seed)
    np.save(f"{OUT}/{tag}_va.npy", pv.astype(np.float32)); b.save_model(f"{OUT}/{tag}.ubj")
    g = b.get_score(importance_type="total_gain"); tot = sum(g.values()) or 1
    res = dict(arm=arm, seed=seed, auc=r["auc"], best_iter=r["best_iter"], n_feat=len(names), params=params,
               f54_gain=float(sum(v for k, v in g.items() if k.startswith("feature54")) / tot), minutes=(time.time() - t0) / 60)
    json.dump(res, open(f"{OUT}/{tag}.json", "w")); vol.commit(); print(res, flush=True); return res


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "launch":
    f = modal.Function.from_name("tabr-n2", "run")
    seeds = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 1]
    for arm in (sys.argv[2].split(",") if len(sys.argv) > 2 else ARMS):
        for s in seeds:
            c = f.spawn(CFG, arm, s); print("spawned", arm, s, c.object_id)


@app.function(image=image, gpu="H100", volumes={V: vol, "/tf": tfvol}, cpu=8, memory=49152, timeout=2 * 3600,
              max_containers=4, retries=modal.Retries(max_retries=2, initial_delay=5.0))
def run_final(cfg: dict, arm: str, rounds: int, seeds: list = (0, 1)):
    """N2 FULL fit: all train rows (sid FULL blocks), fixed rounds, arm's column weights; test preds -> /vol/tabr2/n2/FULL/{arm}.csv.
    Pure XGB on the row's own features: row-independent by construction (no cross-row features)."""
    import numpy as np, pandas as pd, xgboost as xgb
    import sid_xgb_modal as S
    vol.reload(); work = _link_work(); S.V = work; out = f"{V}/tabr2/n2/FULL"; os.makedirs(out, exist_ok=True); t0 = time.time()
    spec = ARMS[arm]
    X, names, cats = S._load_matrix("FULL", cfg["blocks"], cfg.get("drop"), "tr")
    Xt, names_t, _ = S._load_matrix("FULL", cfg["blocks"], cfg.get("drop"), "te"); assert names_t == names
    names = list(names); cats = list(cats)
    for c, k in spec.get("dup", {}).items():
        j = names.index(c); X = np.hstack([X] + [X[:, [j]]] * k); Xt = np.hstack([Xt] + [Xt[:, [j]]] * k)
        names += [f"{c}_dup{i + 1}" for i in range(k)]; cats += [False] * k
    if spec.get("n1bA"):    # N1b arm A FULL neighbour cols, cached by the A full fit (tr = rule A over all train, te = serving rule)
        import n1b_core as C
        gain = json.load(open(f"{V}/results/CV/1771ead8__V2.json"))["top_gain"]
        rl = spec.get("rule", "A"); top = [n for n in gain if n in names][:C.TOP_N]; fd = f"{V}/tabr2/n1b/FULL_{rl}_std"
        for sp in ("user", "video"):
            keep = C.col_names(sp, top); Mtr = np.load(f"{fd}/tr_{rl}_std_{sp}.npy"); Mte = np.load(f"{fd}/te_std_{sp}.npy")
            assert Mtr.shape == (len(X), len(keep)) and Mte.shape == (len(Xt), len(keep)), (Mtr.shape, Mte.shape, len(keep))
            X = np.hstack([X, Mtr]); Xt = np.hstack([Xt, Mte]); names += keep; cats += [False] * len(keep)
    y = np.load(f"{work}/cache/y.npy").astype(np.float32); ids = np.load(f"{work}/cache/te_id.npy", allow_pickle=True)
    params = {**S._base_params(cfg), **spec.get("params", {})}; ft = ["c" if c else "q" for c in cats]
    dtr = xgb.QuantileDMatrix(X, label=y, feature_names=names, feature_types=ft, enable_categorical=True, max_bin=params["max_bin"]); del X
    if spec.get("fw"):
        fw = np.ones(len(names), np.float32)
        for c, w in spec["fw"].items(): fw[names.index(c)] = w
        dtr.set_info(feature_weights=fw)
    dte = xgb.QuantileDMatrix(Xt, ref=dtr, feature_names=names, feature_types=ft, enable_categorical=True); del Xt
    preds = []
    for s in seeds:
        b = xgb.train({**params, "seed": s}, dtr, rounds); p = b.predict(dte)
        b.save_model(f"{out}/{arm}_s{s}.ubj"); np.save(f"{out}/{arm}_s{s}_test.npy", p.astype(np.float32)); preds.append(p)
        print(time.strftime("%H:%M:%S"), arm, "seed", s, "done", flush=True)
    pm = np.mean(preds, 0).astype(np.float64)
    assert len(ids) == len(pm) == 1_037_090 and np.isfinite(pm).all() and ((pm >= 0) & (pm <= 1)).all()
    pd.DataFrame({"id": ids, "watched": pm}).to_csv(f"{out}/{arm}.csv", index=False)
    res = dict(arm=arm, rounds=rounds, rows=int(len(pm)), mean=float(pm.mean()), seed_corr=float(np.corrcoef(preds)[0, 1]),
               minutes=(time.time() - t0) / 60)
    json.dump(res, open(f"{out}/{arm}_full.json", "w")); vol.commit(); print(res, flush=True); return res


if __name__ == "__main__" and len(sys.argv) > 3 and sys.argv[1] == "final":      # python n2_modal.py final <arm> <rounds>
    f = modal.Function.from_name("tabr-n2", "run_final")
    c = f.spawn(CFG, sys.argv[2], int(sys.argv[3])); print("spawned final", sys.argv[2], c.object_id)
