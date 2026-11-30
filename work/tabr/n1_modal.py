"""N1 (tabr research, Siddhant "Yes, run N1" 25 Nov ~11:10): label-free neighbour-feature aggregates as NEW inputs to
the sid XGB leg (Intel RecSys'23 2nd-place mechanism, legal form). V2 only: fit [0, 1.15M), valid [1.15M, N).

For every train row q (fit and valid): neighbours = top-k TRAIN FIT rows in two fixed spaces
  user: PCA-32 of the 7 user embedding blocks (dims 0:224), video: PCA-32 of the 7 video blocks (224:448),
  PCA fit on a 200k fit-window sample, L2-normalised, cosine similarity,
EXCLUDING every bank row within +-EXCL_H hours of q (removes q itself and its request siblings: a repeated user
vector always has the same timestamp = same slate; video repeats sit within 4h). Same rule for fit, valid and test
rows, so the features mean the same thing at train and serving time. Features per space and k in (10, 100):
mean of the TOP_N highest-gain columns of the 1771ead8 XGB over the neighbours + mean cosine similarity.
No labels are used anywhere in the features. Bank = train rows only; request_id never read; row-independent.

XGB = exactly the 1771ead8 V2 config (blocks base+emb_cross+latent+emb_pca, 448 raw emb dims dropped, depth 6, eta .05,
3 parallel trees, seeds 0/1, ES on V2 like the original). Runs the control (no N1 columns) in the same container.
Checkpoints: knn features per space -> /vol/tabr2/n1/V2/{space}.npy; each XGB arm -> {arm}.json + {arm}_va.npy.
Usage: python n1_modal.py launch      (detached spawn; deploy first: modal deploy n1_modal.py)
"""
import json, os, sys, time
import modal

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "sid"))
app = modal.App("tabr-n1")
vol = modal.Volume.from_name("sid-sharechat")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("xgboost==3.0.3", "numpy==2.2.6", "pandas==2.2.3", "pyarrow==19.0.1", "scikit-learn==1.6.1",
                      "optuna==4.2.1", "catboost==1.2.8", "torch==2.6.0")
         .add_local_python_source("sid_xgb_modal"))
V = "/vol"; OUT = f"{V}/tabr2/n1/V2"
F = 1_150_000; EXCL_H = 4.0; KS = (10, 100); TOP_N = 30
CFG = json.load(open(os.path.join(HERE, "n1_base_cfg.json"))) if os.path.exists(os.path.join(HERE, "n1_base_cfg.json")) else None


def _p(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def knn_feats(space, Z, X_cols, tms_h, dev):
    """Z: (N, 32) normalised keys (all train rows); bank = rows [0, F). Returns (N, len(KS) * (TOP_N + 1)) float32."""
    import numpy as np, torch
    path = f"{OUT}/{space}.npy"
    if os.path.exists(path):
        _p("skip (done)", space); return np.load(path)
    N = len(Z); Zb = torch.tensor(Z[:F], device=dev); Xb = torch.tensor(X_cols[:F], device=dev)
    tb = torch.tensor(tms_h[:F], device=dev, dtype=torch.float64); kmax = max(KS)
    out = np.empty((N, len(KS) * (X_cols.shape[1] + 1)), np.float32); t0 = time.time(); CH = 1024
    for s in range(0, N, CH):
        q = torch.tensor(Z[s:s + CH], device=dev); tq = torch.tensor(tms_h[s:s + CH], device=dev, dtype=torch.float64)
        sim = q @ Zb.T
        lo = torch.searchsorted(tb, tq - EXCL_H); hi = torch.searchsorted(tb, tq + EXCL_H, right=True)
        ar = torch.arange(F, device=dev)
        sim.masked_fill_((ar[None, :] >= lo[:, None]) & (ar[None, :] < hi[:, None]), -9.0)
        v, idx = torch.topk(sim, kmax, dim=1)
        cols = []
        for k in KS:
            cols.append(torch.nan_to_num(Xb[idx[:, :k]], nan=0.0).mean(1)); cols.append(v[:, :k].mean(1, keepdim=True))
        out[s:s + CH] = torch.cat(cols, 1).float().cpu().numpy()
        if s % (CH * 200) == 0: _p(space, s, f"{(time.time() - t0) / 60:.1f} min")
    os.makedirs(OUT, exist_ok=True); np.save(path + ".tmp.npy", out); os.replace(path + ".tmp.npy", path); vol.commit()
    _p(space, "done", f"{(time.time() - t0) / 60:.1f} min"); return out


def pca_keys(E, lo, hi):
    import numpy as np
    A = np.nan_to_num(np.asarray(E[:, lo:hi], dtype=np.float32))
    rng = np.random.default_rng(0); smp = rng.choice(F, 200_000, replace=False)
    mu = A[smp].mean(0); _, _, vt = np.linalg.svd(A[smp] - mu, full_matrices=False)
    Z = (A - mu) @ vt[:32].T; return (Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)).astype(np.float32)


@app.function(image=image, gpu="L4", volumes={V: vol}, cpu=8, memory=65536, timeout=3 * 3600, max_containers=1,
              retries=modal.Retries(max_retries=3, initial_delay=5.0))   # XGB 3.0.3 cuMemCreate flake on L4 (LESSONS)
def run(cfg: dict, smoke: int = 0):
    import numpy as np, torch
    import sid_xgb_modal as S
    from sklearn.metrics import roc_auc_score
    vol.reload(); os.makedirs(OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = S._prepare(cfg); params = S._base_params(cfg)
    gain = json.load(open(f"{V}/results/CV/1771ead8__V2.json"))["top_gain"]
    top = [n for n in gain if n in D["names"]][:TOP_N]; ci = [D["names"].index(n) for n in top]
    tms_h = D["tms"].astype(np.float64) / 3.6e6
    E = np.load(f"{V}/cache/tr_emb.npy", mmap_mode="r")
    blocks, names = [], []
    for space, (lo, hi) in {"user": (0, 224), "video": (224, 448)}.items():
        Z = pca_keys(E, lo, hi); Xc = np.ascontiguousarray(D["X"][:, ci])
        blocks.append(knn_feats(space, Z, Xc, tms_h, dev)); del Z, Xc
        for k in KS:
            names += [f"n1_{space}_k{k}_{n}" for n in top] + [f"n1_{space}_k{k}_sim"]
    if dev == "cuda" and torch.cuda.is_initialized(): torch.cuda.empty_cache()
    res = {}
    for arm in ("ctrl", "n1"):
        tag = f"{arm}_smoke{smoke}" if smoke else arm; rp = f"{OUT}/{tag}.json"
        if os.path.exists(rp):
            res[arm] = json.load(open(rp)); _p("skip", arm, res[arm]["auc"]); continue
        Da = dict(D)
        if arm == "n1":
            Da["X"] = np.hstack([D["X"]] + blocks); Da["names"] = D["names"] + names; Da["cats"] = list(D["cats"]) + [False] * len(names)
        if smoke:
            Da["fit"] = Da["fit"][::max(1, len(Da["fit"]) // smoke)]; Da["va"] = Da["va"][::max(1, len(Da["va"]) // smoke)]
        dtr, dva = S._dmats(Da, cfg, params); runs, preds = [], []
        for s in cfg.get("seeds", [0, 1]):
            r, pv, bst = S._fit_one(Da, cfg, params, dtr, dva, s); runs.append(r); preds.append(pv); _p(arm, r)
        pm = np.mean(preds, 0); yv = Da["y"][Da["va"]]
        g = bst.get_score(importance_type="total_gain"); tot = sum(g.values()) or 1
        res[arm] = dict(arm=arm, auc=float(roc_auc_score(yv, pm)), runs=runs, n_feat=len(Da["names"]), smoke=smoke,
                        n1_gain_share=float(sum(v for k, v in g.items() if k.startswith("n1_")) / tot),
                        top_gain={k: v / tot for k, v in sorted(g.items(), key=lambda kv: -kv[1])[:40]})
        np.save(f"{OUT}/{tag}_va.npy", pm.astype(np.float32)); json.dump(res[arm], open(rp, "w")); vol.commit()
        _p(arm, "AUC", res[arm]["auc"]); del dtr, dva, Da
    return {a: (r["auc"], r.get("n1_gain_share")) for a, r in res.items()}


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "launch":
    f = modal.Function.from_name("tabr-n1", "run")
    c = f.spawn(CFG); print("spawned", c.object_id)


# ---- N1 fix batch (Siddhant 25 Nov ~13:40): reuse the saved kNN matrices, XGB only ----
USED = ["n1_video_k10_feature54", "n1_video_k100_feature54", "n1_video_k10_feature418", "n1_video_k10_feature53",
        "n1_user_k100_latent_u6_v3", "n1_video_k10_feature515", "n1_video_k10_feature430", "n1_video_k100_feature515"]
SIMS = [f"n1_{s}_k{k}_sim" for s in ("user", "video") for k in KS]


@app.function(image=image, gpu="L4", volumes={V: vol}, cpu=8, memory=65536, timeout=3 * 3600, max_containers=1,
              retries=modal.Retries(max_retries=3, initial_delay=5.0))
def run_arms(cfg: dict, arms: list):
    """arms: gate (aggregates -> NaN where that space's k10 sim < its fit-window q20), prune (USED + SIMS only), gate_prune.
    Saves {arm}.json, {arm}_va.npy, {arm}_s{seed}.ubj (boosters) under OUT."""
    import numpy as np
    import sid_xgb_modal as S
    from sklearn.metrics import roc_auc_score
    vol.reload()
    D = S._prepare(cfg); params = S._base_params(cfg)
    gain = json.load(open(f"{V}/results/CV/1771ead8__V2.json"))["top_gain"]
    top = [n for n in gain if n in D["names"]][:TOP_N]
    blocks, names, thr = {}, {}, {}
    for space in ("user", "video"):
        B = np.load(f"{OUT}/{space}.npy"); nm = []
        for k in KS:
            nm += [f"n1_{space}_k{k}_{n}" for n in top] + [f"n1_{space}_k{k}_sim"]
        blocks[space], names[space] = B, nm
        thr[space] = float(np.quantile(B[:F, nm.index(f"n1_{space}_k10_sim")], 0.2))
    _p("gate thresholds (fit q20 of k10 sim)", thr)
    res = {}
    for arm in arms:
        rp = f"{OUT}/{arm}.json"
        if os.path.exists(rp):
            res[arm] = json.load(open(rp)); _p("skip", arm, res[arm]["auc"]); continue
        add, add_names = [], []
        for space in ("user", "video"):
            B, nm = blocks[space], names[space]
            if "gate" in arm:
                B = B.copy(); low = B[:, nm.index(f"n1_{space}_k10_sim")] < thr[space]
                agg = [i for i, n in enumerate(nm) if not n.endswith("_sim")]
                B[np.ix_(low, agg)] = np.nan
                _p(arm, space, "gated rows: fit", float(low[:F].mean()), "valid", float(low[F:].mean()))
            keep = [i for i, n in enumerate(nm) if ("prune" not in arm) or n in USED or n in SIMS]
            add.append(B[:, keep]); add_names += [nm[i] for i in keep]
        Da = dict(D); Da["X"] = np.hstack([D["X"]] + add); Da["names"] = D["names"] + add_names
        Da["cats"] = list(D["cats"]) + [False] * len(add_names)
        dtr, dva = S._dmats(Da, cfg, params); runs, preds = [], []
        for s in cfg.get("seeds", [0, 1]):
            r, pv, bst = S._fit_one(Da, cfg, params, dtr, dva, s); runs.append(r); preds.append(pv); _p(arm, r)
            bst.save_model(f"{OUT}/{arm}_s{s}.ubj")
        pm = np.mean(preds, 0); yv = Da["y"][Da["va"]]
        g = bst.get_score(importance_type="total_gain"); tot = sum(g.values()) or 1
        res[arm] = dict(arm=arm, auc=float(roc_auc_score(yv, pm)), runs=runs, n_feat=len(Da["names"]), thr=thr,
                        n1_gain_share=float(sum(v for k, v in g.items() if k.startswith("n1_")) / tot),
                        n1_gain={k: v / tot for k, v in sorted(g.items(), key=lambda kv: -kv[1]) if k.startswith("n1_")})
        np.save(f"{OUT}/{arm}_va.npy", pm.astype(np.float32)); json.dump(res[arm], open(rp, "w")); vol.commit()
        _p(arm, "AUC", res[arm]["auc"]); del dtr, dva, Da, add
    return {a: (r["auc"], r["n1_gain_share"]) for a, r in res.items()}


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "arms":
    f = modal.Function.from_name("tabr-n1", "run_arms")
    c = f.spawn(CFG, ["prune", "gate", "gate_prune"]); print("spawned", c.object_id)


# ---- N1 FULL fit (test preds). Bank = ALL train rows; same +-4 h rule; test-row search in float64 (row-independent) ----
FULL_OUT = f"{V}/tabr2/n1/FULL"


def knn_feats2(path, Zq, tq, Zb, Xb, tb, dev, f64=False, CH=1024):
    """Queries (Zq, tq) against bank (Zb, Xb, tb sorted by time). Excludes bank rows within +-EXCL_H of each query."""
    import numpy as np, torch
    if os.path.exists(path):
        _p("skip (done)", path); return np.load(path)
    dt = torch.float64 if f64 else torch.float32
    Zbt = torch.tensor(Zb, device=dev, dtype=dt); Xbt = torch.tensor(Xb, device=dev); tbt = torch.tensor(tb, device=dev, dtype=torch.float64)
    nb = len(Zb); ar = torch.arange(nb, device=dev); kmax = max(KS); t0 = time.time()
    out = np.empty((len(Zq), len(KS) * (Xb.shape[1] + 1)), np.float32)
    for s in range(0, len(Zq), CH):
        q = torch.tensor(Zq[s:s + CH], device=dev, dtype=dt); tq_ = torch.tensor(tq[s:s + CH], device=dev, dtype=torch.float64)
        sim = q @ Zbt.T
        lo = torch.searchsorted(tbt, tq_ - EXCL_H); hi = torch.searchsorted(tbt, tq_ + EXCL_H, right=True)
        sim.masked_fill_((ar[None, :] >= lo[:, None]) & (ar[None, :] < hi[:, None]), -9.0)
        v, idx = torch.topk(sim, kmax, dim=1)
        cols = []
        for k in KS:
            cols.append(torch.nan_to_num(Xbt[idx[:, :k]], nan=0.0).mean(1)); cols.append(v[:, :k].float().mean(1, keepdim=True))
        out[s:s + CH] = torch.cat(cols, 1).float().cpu().numpy()
        if s % (CH * 200) == 0: _p(os.path.basename(path), s, f"{(time.time() - t0) / 60:.1f} min")
    np.save(path + ".tmp.npy", out); os.replace(path + ".tmp.npy", path); vol.commit()
    _p(os.path.basename(path), "done", f"{(time.time() - t0) / 60:.1f} min"); return out


@app.function(image=image, gpu="L4", volumes={V: vol}, cpu=8, memory=98304, timeout=4 * 3600, max_containers=1,
              retries=modal.Retries(max_retries=3, initial_delay=5.0))
def run_full(cfg: dict, rounds: int = 500):
    import numpy as np, pandas as pd, torch, xgboost as xgb
    import sid_xgb_modal as S
    vol.reload(); os.makedirs(FULL_OUT, exist_ok=True); t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X, names, cats = S._load_matrix("FULL", cfg["blocks"], cfg.get("drop"), "tr")
    y = np.load(f"{V}/cache/y.npy").astype(np.float32); N = len(y)
    gain = json.load(open(f"{V}/results/CV/1771ead8__V2.json"))["top_gain"]
    top = [n for n in gain if n in names][:TOP_N]; ci = [names.index(n) for n in top]
    Xt, names_t, _ = S._load_matrix("FULL", cfg["blocks"], cfg.get("drop"), "te"); assert names_t == names
    ttr = np.load(f"{V}/cache/tr_tms.npy").astype(np.float64) / 3.6e6; tte = np.load(f"{V}/cache/te_tms.npy").astype(np.float64) / 3.6e6
    assert (np.diff(ttr) >= 0).all(), "train rows must be time-sorted for the +-4h index window"
    Etr = np.load(f"{V}/cache/tr_emb.npy", mmap_mode="r"); Ete = np.load(f"{V}/cache/te_emb.npy", mmap_mode="r")
    add_tr, add_te, add_names = [], [], []
    for space, (lo, hi) in {"user": (0, 224), "video": (224, 448)}.items():
        A = np.nan_to_num(np.asarray(Etr[:, lo:hi], dtype=np.float32)); smp = np.random.default_rng(0).choice(N, 200_000, replace=False)
        mu = A[smp].mean(0); _, _, vt = np.linalg.svd(A[smp] - mu, full_matrices=False); P = vt[:32].T
        Ztr = (A - mu) @ P; Ztr = (Ztr / (np.linalg.norm(Ztr, axis=1, keepdims=True) + 1e-8)).astype(np.float32); del A
        B = np.nan_to_num(np.asarray(Ete[:, lo:hi], dtype=np.float32)); Zte = (B - mu) @ P
        Zte = (Zte / (np.linalg.norm(Zte, axis=1, keepdims=True) + 1e-8)).astype(np.float32); del B
        Xc = np.ascontiguousarray(X[:, ci])
        ftr = knn_feats2(f"{FULL_OUT}/{space}_tr.npy", Ztr, ttr, Ztr, Xc, ttr, dev)
        fte = knn_feats2(f"{FULL_OUT}/{space}_te.npy", Zte, tte, Ztr, Xc, ttr, dev, f64=True, CH=512)
        # row-independence check: 512 test rows recomputed in reversed order with a different chunk size
        sub = np.arange(0, len(Zte), max(1, len(Zte) // 512))[:512][::-1].copy()
        chk = knn_feats2(f"{FULL_OUT}/{space}_te_chk.npy", Zte[sub], tte[sub], Ztr, Xc, ttr, dev, f64=True, CH=97)
        diff = float(np.abs(chk - fte[sub]).max()); _p(space, "test batch-independence max|diff|", diff)
        assert diff < 1e-4, diff
        add_tr.append(ftr); add_te.append(fte)
        for k in KS:
            add_names += [f"n1_{space}_k{k}_{n}" for n in top] + [f"n1_{space}_k{k}_sim"]
        del Ztr, Zte, Xc
    if dev == "cuda" and torch.cuda.is_initialized(): torch.cuda.empty_cache()
    names2 = names + add_names; ft = ["c" if c else "q" for c in list(cats) + [False] * len(add_names)]
    params = S._base_params(cfg)
    dtr = xgb.QuantileDMatrix(np.hstack([X] + add_tr), label=y, feature_names=names2, feature_types=ft, enable_categorical=True,
                              max_bin=params["max_bin"]); del X, add_tr
    dte = xgb.QuantileDMatrix(np.hstack([Xt] + add_te), ref=dtr, feature_names=names2, feature_types=ft, enable_categorical=True)
    del Xt, add_te
    preds = []
    for s in cfg.get("seeds", [0, 1]):
        done = f"{FULL_OUT}/n1_s{s}_test.npy"
        if os.path.exists(done): preds.append(np.load(done)); _p("seed", s, "already done"); continue
        bst = xgb.train({**params, "seed": s}, dtr, rounds); p = bst.predict(dte)
        bst.save_model(f"{FULL_OUT}/n1_s{s}.ubj"); np.save(done, p.astype(np.float32)); vol.commit(); preds.append(p)
        _p("seed", s, "done", f"{(time.time() - t0) / 60:.1f} min")
    pm = np.mean(preds, 0).astype(np.float64); ids = np.load(f"{V}/cache/te_id.npy", allow_pickle=True)
    assert len(ids) == len(pm) == 1_037_090 and np.isfinite(pm).all() and ((pm >= 0) & (pm <= 1)).all()
    pd.DataFrame({"id": ids, "watched": pm}).to_csv(f"{FULL_OUT}/n1.csv", index=False)
    res = dict(status="ok", rows=int(len(pm)), mean=float(pm.mean()), rounds=rounds, seeds=cfg.get("seeds", [0, 1]),
               seed_corr=float(np.corrcoef(preds)[0, 1]) if len(preds) > 1 else None, minutes=(time.time() - t0) / 60)
    json.dump(res, open(f"{FULL_OUT}/n1_full.json", "w")); vol.commit(); _p(res); return res


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "full":
    f = modal.Function.from_name("tabr-n1", "run_full")
    c = f.spawn(CFG, 500); print("spawned", c.object_id)


# ---- N1b (25 Nov ~16:30): past-only neighbours for EVERY query (train rows see only bank rows older than t-4h, exactly
# like valid/test rows), + neighbour age, + optional growth columns (own - neighbour mean) for time-varying counters.
# Evidence (CPU, LOG 16:35): with +-4h, fit-row neighbours are 54% future, so (nbr - own) is ~centred on fit rows but
# shifted on valid rows (-0.02..-0.04 SD, growing to 9h) and more predictive there (AUC .44-.46 vs .48-.52).
MIN_PAST = 200          # queries with fewer past bank rows than this get NaN features (first minutes of the window)
GROW = ["feature418", "feature53", "feature430", "feature515"]


def knn_feats_past(path, Zq, tq, Zb, Xb, tb, dev, f64=False, CH=1024):
    """Past-only: bank rows with t_b < t_q - EXCL_H (tb sorted). Returns per k: TOP means + mean sim, then mean age (h) at k10."""
    import numpy as np, torch
    if os.path.exists(path):
        _p("skip (done)", path); return np.load(path)
    dt = torch.float64 if f64 else torch.float32
    Zbt = torch.tensor(Zb, device=dev, dtype=dt); Xbt = torch.tensor(Xb, device=dev); tbt = torch.tensor(tb, device=dev, dtype=torch.float64)
    ar = torch.arange(len(Zb), device=dev); kmax = max(KS); t0 = time.time(); w = len(KS) * (Xb.shape[1] + 1) + 1
    out = np.full((len(Zq), w), np.nan, np.float32)
    for s in range(0, len(Zq), CH):
        q = torch.tensor(Zq[s:s + CH], device=dev, dtype=dt); tq_ = torch.tensor(tq[s:s + CH], device=dev, dtype=torch.float64)
        cut = torch.searchsorted(tbt, tq_ - EXCL_H)                       # allowed bank rows: index < cut
        ok = cut >= MIN_PAST
        if not bool(ok.any()): continue
        sim = q[ok] @ Zbt.T; sim.masked_fill_(ar[None, :] >= cut[ok][:, None], -9.0)
        v, idx = torch.topk(sim, kmax, dim=1)
        cols = []
        for k in KS:
            cols.append(torch.nan_to_num(Xbt[idx[:, :k]], nan=0.0).mean(1)); cols.append(v[:, :k].float().mean(1, keepdim=True))
        cols.append((tq_[ok][:, None] - tbt[idx[:, :KS[0]]]).mean(1, keepdim=True).float())
        rows = np.arange(s, min(s + CH, len(Zq)))[ok.cpu().numpy()]
        out[rows] = torch.cat(cols, 1).float().cpu().numpy()
        if s % (CH * 200) == 0: _p(os.path.basename(path), s, f"{(time.time() - t0) / 60:.1f} min")
    np.save(path + ".tmp.npy", out); os.replace(path + ".tmp.npy", path); vol.commit()
    _p(os.path.basename(path), "done", f"{(time.time() - t0) / 60:.1f} min"); return out


@app.function(image=image, gpu="L4", volumes={V: vol}, cpu=8, memory=65536, timeout=3 * 3600, max_containers=1,
              retries=modal.Retries(max_retries=3, initial_delay=5.0))
def run_n1b(cfg: dict, arms: list):
    """V2: bank = fit rows; every query past-only (t_b < t_q - 4h). arms: n1b (aggregates + age), n1b_grow (+ own-nbr
    growth cols for GROW in video k10). Saves {arm}.json / {arm}_va.npy / {arm}_s{seed}.ubj under OUT."""
    import numpy as np, torch
    import sid_xgb_modal as S
    from sklearn.metrics import roc_auc_score
    vol.reload(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = S._prepare(cfg); params = S._base_params(cfg)
    gain = json.load(open(f"{V}/results/CV/1771ead8__V2.json"))["top_gain"]
    top = [n for n in gain if n in D["names"]][:TOP_N]; ci = [D["names"].index(n) for n in top]
    tms_h = D["tms"].astype(np.float64) / 3.6e6; E = np.load(f"{V}/cache/tr_emb.npy", mmap_mode="r")
    blocks, names = {}, {}
    for space, (lo, hi) in {"user": (0, 224), "video": (224, 448)}.items():
        Z = pca_keys(E, lo, hi); Xc = np.ascontiguousarray(D["X"][:, ci])
        blocks[space] = knn_feats_past(f"{OUT}/{space}_past.npy", Z, tms_h, Z[:F], Xc[:F], tms_h[:F], dev); del Z, Xc
        nm = []
        for k in KS:
            nm += [f"n1b_{space}_k{k}_{n}" for n in top] + [f"n1b_{space}_k{k}_sim"]
        names[space] = nm + [f"n1b_{space}_age_k{KS[0]}"]
    if dev == "cuda" and torch.cuda.is_initialized(): torch.cuda.empty_cache()
    res = {}
    for arm in arms:
        rp = f"{OUT}/{arm}.json"
        if os.path.exists(rp):
            res[arm] = json.load(open(rp)); _p("skip", arm, res[arm]["auc"]); continue
        add = [blocks["user"], blocks["video"]]; add_names = names["user"] + names["video"]
        if arm == "n1b_grow":
            g = []
            for c in GROW:
                own = D["X"][:, D["names"].index(c)]; nb = blocks["video"][:, names["video"].index(f"n1b_video_k10_{c}")]
                g.append((own - nb)[:, None]); add_names = add_names + [f"n1b_grow_{c}"]
            add = add + g
        Da = dict(D); Da["X"] = np.hstack([D["X"]] + add); Da["names"] = D["names"] + add_names
        Da["cats"] = list(D["cats"]) + [False] * len(add_names)
        dtr, dva = S._dmats(Da, cfg, params); runs, preds = [], []
        for s in cfg.get("seeds", [0, 1]):
            r, pv, bst = S._fit_one(Da, cfg, params, dtr, dva, s); runs.append(r); preds.append(pv); _p(arm, r)
            bst.save_model(f"{OUT}/{arm}_s{s}.ubj")
        pm = np.mean(preds, 0); yv = Da["y"][Da["va"]]
        gg = bst.get_score(importance_type="total_gain"); tot = sum(gg.values()) or 1
        res[arm] = dict(arm=arm, auc=float(roc_auc_score(yv, pm)), runs=runs, n_feat=len(Da["names"]),
                        n1_gain_share=float(sum(v for k, v in gg.items() if k.startswith("n1b_")) / tot),
                        n1_gain={k: v / tot for k, v in sorted(gg.items(), key=lambda kv: -kv[1]) if k.startswith("n1b_")})
        np.save(f"{OUT}/{arm}_va.npy", pm.astype(np.float32)); json.dump(res[arm], open(rp, "w")); vol.commit()
        _p(arm, "AUC", res[arm]["auc"]); del dtr, dva, Da, add
    return {a: (r["auc"], r["n1_gain_share"]) for a, r in res.items()}


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "n1b":
    f = modal.Function.from_name("tabr-n1", "run_n1b")
    c = f.spawn(CFG, ["n1b", "n1b_grow"]); print("spawned", c.object_id)
