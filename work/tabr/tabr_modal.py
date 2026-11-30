"""tabr path: GPU screen of the fixed TabR on the merge fold contract (Modal app "tabr2-screen", Siddhant 24 Nov 23:30).

Recipe = local sandbox champion A3 (work/tabr/tabr_local.py): Muse's TabR architecture + self-match exclusion in
training + bank = ALL fit rows (50% sampled per training batch, ModernNCA-style) + TabM PLE numeric encoding (32 bins,
d 8). Merge contract: fit = train rows [0, F), valid = [F, N), F in K1/V1/K3/V2 = 600k/800k/1M/1.15M, y = cache/y.npy.
Inputs = the merge-2 TabR surface rebuilt from the cache (raw numerics minus epoch cols + 4 time features + row-local
engineered block), statistics from a 200k sample of the fit window only. Fixed epoch: index 5 (last), declared now.

Compute rules: ONE GPU container (max_containers=1), jobs strictly in order, run detached. Every epoch: checkpoint +
valid preds committed to the volume; a killed seed resumes from its last epoch; finished seeds are skipped.
Writes ONLY under /vol/tabr2/. request_id is never read. The bank holds fit-window train rows only.

FULL mode (Siddhant 25 Nov 00:55): fold "FULL" fits on ALL train rows (fit stats from a 200k sample of all train
rows, bank = all train rows, same recipe and fixed epoch 5) and writes test preds for every eval epoch; the test part is
built with the same columns / edges. Test rows are never in the bank and no test statistic is used.

Launch (from work/tabr/):  $env:MODAL_PROFILE="modal-acct-b"; modal deploy tabr_modal.py
  then:  python tabr_modal.py launch K3,V2 0,1      (spawns run_jobs detached on the deployed app)
"""
import json, os, sys, time, traceback
from pathlib import Path
import modal

APP_NAME = "tabr2-screen"
VOL_NAME = os.environ.get("TABR_VOL", "sid-sharechat")
GPU = os.environ.get("TABR_GPU", "A10G")
SCHEMES = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000, "V2": 1_150_000}
N = 1_537_638
HERE = Path(__file__).resolve().parent
V = os.environ.get("TABR_VOL_ROOT", "/vol")
OUT = f"{V}/tabr2"
CFG = dict(enc="ple", arch="muse", self_excl=True, bank_frac=1.0, cand_frac=0.5, refresh=0, eval_eps=(3, 4, 5),
           epochs=6, batch=512, lr=1e-3, wd=1e-4, bpr=0.3, dropout=0.1, k=50, emb_dim=64, hidden=256, d_ple=8,
           emb=False, cats=False, sched="cos", n_bins=32, pred_chunk=256,
           ext=False, resid=False, past_gap=0.0, min_hist=20_000, gap_emb=False, cf=False, cf_k=32, key_feats=0, resid_zero_init=True)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.6.0", "numpy==2.2.6", "scikit-learn==1.6.1", "xgboost==3.0.3")
         .add_local_file(str(HERE.parent / "transformer" / "tf_data.py"), "/root/tf_data.py")
         .add_local_python_source("tabr_local", "tabr_ext"))


def _p(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, default=float, indent=1)
    os.replace(path + ".tmp", path)


def _commit():
    try:
        vol.commit()
    except Exception:            # local tests: no live volume
        pass


# ----------------------------------------------------------------------------- inputs (cached per F on the volume)
def prep(F):
    """X (all train rows, raw values with NaN, kept columns), edges (32-bin quantiles), miss_idx; fit stats on [0,F)."""
    import numpy as np
    from tf_data import _engineered, EPOCH_COLS
    d = f"{OUT}/prep/{F}"
    if os.path.exists(f"{d}/meta.json"):
        return d
    t0 = time.time(); os.makedirs(d, exist_ok=True)
    NUM = json.load(open(f"{V}/cache/meta.json"))["NUM"]; col = {c: j for j, c in enumerate(NUM)}
    keep = [j for j, c in enumerate(NUM) if c not in EPOCH_COLS]
    SRC = {pp: (np.load(f"{V}/cache/{pp}_num.npy", mmap_mode="r"), np.load(f"{V}/cache/{pp}_emb.npy", mmap_mode="r"),
                np.load(f"{V}/cache/{pp}_tms.npy", mmap_mode="r")) for pp in ("tr", "te") if pp == "tr" or os.path.exists(f"{V}/cache/te_num.npy")}

    def assemble(sl, pp="tr"):
        Xn_all, E_all, T_all = SRC[pp]
        Xn = np.asarray(Xn_all[sl]); E = np.asarray(E_all[sl]); now = np.asarray(T_all[sl]).astype(np.float64) / 1000.0

        def ep(c):
            v = Xn[:, col[c]].astype(np.float64)
            return np.where(v > 1e11, v / 1000.0, v)
        e57, e58, e59 = ep("feature57"), ep("feature58"), ep("feature59")
        T = np.column_stack([(now - e57) / 86400, (now - e58) / 86400, (now - e59) / 86400, e58 - e59]).astype(np.float32)
        G, gn = _engineered(Xn, E, col)
        return np.hstack([Xn[:, keep], T, G]).astype(np.float32), [NUM[j] for j in keep] + ["age57_d", "age58_d", "age59_d", "d58_59_s"] + gn

    n_all = len(np.load(f"{V}/cache/y.npy", mmap_mode="r"))
    rng = np.random.default_rng(0); samp = np.sort(rng.choice(F, min(200_000, F), replace=False))
    Xs, names = assemble(samp)
    nan_frac = np.isnan(Xs).mean(0)
    with np.errstate(all="ignore"):
        edges = np.nanquantile(Xs, np.linspace(0, 1, CFG["n_bins"] + 1), axis=0).T.astype(np.float32)
    edges = np.maximum.accumulate(np.where(np.isnan(edges), 0, edges), axis=1)
    use = (edges[:, -1] - edges[:, 0]) > 0
    miss_idx = np.searchsorted(np.flatnonzero(use), np.flatnonzero((nan_frac > 0.01) & use))
    X = np.lib.format.open_memmap(f"{d}/X.npy", mode="w+", dtype=np.float32, shape=(n_all, int(use.sum())))
    for s in range(0, n_all, 200_000):
        X[s:s + 200_000] = assemble(slice(s, s + 200_000))[0][:, use]
    X.flush(); del X
    if F >= n_all:                                       # FULL: test inputs with the same columns and edges
        n_te = len(SRC["te"][0])
        Xt = np.lib.format.open_memmap(f"{d}/X_te.npy", mode="w+", dtype=np.float32, shape=(n_te, int(use.sum())))
        for s in range(0, n_te, 200_000):
            Xt[s:s + 200_000] = assemble(slice(s, s + 200_000), "te")[0][:, use]
        Xt.flush(); del Xt
        np.save(f"{d}/te_id.npy", np.load(f"{V}/cache/te_id.npy"))
    np.save(f"{d}/edges.npy", edges[use]); np.save(f"{d}/miss_idx.npy", miss_idx)
    _save_json(f"{d}/meta.json", dict(F=F, n_feat=int(use.sum()), n_miss=int(len(miss_idx)),
                                      names=[n for n, u in zip(names, use) if u], minutes=(time.time() - t0) / 60))
    _commit(); _p(f"prep F={F}: {int(use.sum())} feats, {len(miss_idx)} miss flags, {(time.time()-t0)/60:.1f} min")
    return d


# ----------------------------------------------------------------------------- one seed, resumable
def run_seed(cfg, X, y, edges, mi, F, seed, dev, D, Xte=None):
    N = len(X)
    import numpy as np, torch, torch.nn.functional as Fn
    import tabr_local as T
    done = f"{D}/s{seed}_done.json"
    if os.path.exists(done):
        _p("skip done", D, seed); return json.load(open(done))
    ck = f"{D}/s{seed}_ckpt.pt"
    torch.manual_seed(seed)
    inp = T.Inputs(cfg, edges, mi, X.shape[1])
    model = T.MuseTabR(cfg, inp).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    E, bs = cfg["epochs"], cfg["batch"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=E)
    g = torch.Generator(); g.manual_seed(10_000 + seed)                 # CPU generator: perms + candidate samples
    bank_rows = torch.arange(F, device=dev)                             # bank = all fit rows; position == row index
    yb = y[:F]; va = torch.arange(F, N, device=dev); yv = y[F:].cpu().numpy()
    start, hist = 0, []
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        g.set_state(st["gen"]); torch.set_rng_state(st["rng"])
        if dev == "cuda":
            torch.cuda.set_rng_state(st["cuda_rng"])
        start, hist = st["epoch"] + 1, st["hist"]; _p(f"seed {seed}: resumed after epoch {st['epoch']}")
    t0 = time.time()
    for ep in range(start, E):
        perm = torch.randperm(F, generator=g).to(dev); losses = []
        bank = T.Bank(T.embed(model, X, X, bank_rows), yb)
        for s in range(0, F, bs):
            b = perm[s:s + bs]
            sub = torch.nonzero(torch.rand(F, generator=g) < cfg["cand_frac"]).squeeze(1).to(dev)
            lg = model(X[b], X[b], bank, b if cfg["self_excl"] else None, sub)
            yy = y[b]; loss = Fn.binary_cross_entropy_with_logits(lg, yy)
            lp, ln = lg[yy > 0.5], lg[yy < 0.5]; m = min(len(lp), len(ln))
            if m and cfg["bpr"] > 0:
                loss = loss + cfg["bpr"] * Fn.softplus(-(lp[:m] - ln[:m])).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(loss.detach())
        sched.step()
        a = None; bi = None
        if ep in cfg["eval_eps"] and (len(va) or Xte is not None):
            bank = T.Bank(T.embed(model, X, X, bank_rows), yb)
            if len(va):
                pv = T.predict(model, X, X, va, bank, chunk=cfg["pred_chunk"])
                a = T.auc(yv, pv); np.save(f"{D}/s{seed}_ep{ep}_va.npy", pv.astype(np.float32))
            if Xte is not None and ep == cfg["epochs"] - 1:   # test preds at the fixed (last) epoch only
                # bank = train rows only, frozen. Neighbour search in float64: float32 BLAS rounding depends on the
                # batch shape and flips near-tie neighbours (CPU test: up to 0.016), so each test row's prediction
                # would depend on which rows share its batch. In float64 a row's prediction is its own.
                T.Bank.f64 = True
                it = torch.arange(len(Xte), device=dev)
                pt = T.predict(model, Xte, Xte, it, bank, chunk=cfg["pred_chunk"])
                np.save(f"{D}/s{seed}_ep{ep}_test.npy", pt.astype(np.float32))
                k = min(512, len(Xte)); rev = torch.arange(k - 1, -1, -1, device=dev)   # row-order independence
                bi = float(np.abs(T.predict(model, Xte, Xte, rev, bank, chunk=97)[::-1] - pt[:k]).max())
                T.Bank.f64 = False
                assert np.isfinite(pt).all() and bi < 1e-5, f"test preds: finite {np.isfinite(pt).all()} order-diff {bi}"
        hist.append(dict(epoch=ep, loss=float(torch.stack(losses).mean()), auc=a, order_diff=bi,
                         min=(time.time() - t0) / 60))
        _p(f"{D.split('/')[-1]} seed {seed} epoch {ep}: loss {hist[-1]['loss']:.4f} auc {a} order_diff {bi} ({hist[-1]['min']:.1f} min)")
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, f"{D}/s{seed}_ep{ep}_model.pt")
        st = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), gen=g.get_state(),
                  rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if dev == "cuda" else None,
                  epoch=ep, hist=hist)
        torch.save(st, ck + ".tmp"); os.replace(ck + ".tmp", ck); _commit()
        if os.environ.get("TABR_DIE_AFTER") == str(ep):                 # resume test hook
            raise RuntimeError(f"test kill after epoch {ep}")
    r = dict(hist=hist, cfg=cfg)
    _save_json(done, r)
    if os.path.exists(ck):
        os.remove(ck)
    _commit(); return r


# ----------------------------------------------------------------------------- reopened ideas: aux inputs (cached per F)
def xgb_offset(F, X, y):
    """In-container XGB on the same inputs: 5-block OOF margins on fit rows [0,F), margins of a model fit on all of
    [0,F) for rows [F,N), and that model's gain importance per input column. Train rows only; cached on the volume."""
    import numpy as np
    d = f"{OUT}/xgboff/{F}"
    if os.path.exists(f"{d}/gain.json"):
        return np.load(f"{d}/zoff.npy"), {int(k): v for k, v in json.load(open(f"{d}/gain.json")).items()}
    import xgboost as xgb
    t0 = time.time(); os.makedirs(d, exist_ok=True); N = len(X)
    P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", device="cuda" if _cuda() else "cpu",
             max_depth=8, eta=0.08, subsample=0.8, colsample_bytree=0.5, min_child_weight=50, reg_lambda=1.0, seed=0)
    R = int(os.environ.get("TABR_XGB_ROUNDS", "600"))
    z = np.zeros(N, np.float32); edges = np.linspace(0, F, 6).astype(int)
    for b in range(5):
        lo, hi = edges[b], edges[b + 1]
        tr = np.r_[0:lo, hi:F]
        bst = xgb.train(P, xgb.QuantileDMatrix(X[tr], label=y[tr]), R)
        z[lo:hi] = bst.predict(xgb.DMatrix(X[lo:hi]), output_margin=True)
        _p(f"xgb offset block {b}: {time.time()-t0:.0f}s")
    bst = xgb.train(P, xgb.QuantileDMatrix(X[:F], label=y[:F]), R)
    if N > F:
        z[F:] = bst.predict(xgb.DMatrix(X[F:]), output_margin=True)
    bst.save_model(f"{d}/xgb_fitwindow.json")
    g = bst.get_score(importance_type="gain"); gain = {int(k[1:]): float(v) for k, v in g.items()}
    np.save(f"{d}/zoff.npy", z); _save_json(f"{d}/gain.json", gain)
    from sklearn.metrics import roc_auc_score
    info = dict(oof_auc=float(roc_auc_score(y[:F], z[:F])), va_auc=float(roc_auc_score(y[F:], z[F:])) if N > F else None,
                rounds=R, minutes=(time.time() - t0) / 60)
    _save_json(f"{d}/info.json", info); _commit(); _p("xgb offset", info)
    return z, gain


def cf_keys(F, n_all):
    """Fixed retrieval spaces: PCA-32 of the 7 user vectors (224 dims) and of the 7 video vectors, fit on a 200k sample
    of fit rows [0,F), applied to all train rows, L2-normalised. Train-only statistics."""
    import numpy as np
    d = f"{OUT}/cf/{F}"
    if os.path.exists(f"{d}/v.npy"):
        return np.load(f"{d}/u.npy"), np.load(f"{d}/v.npy")
    os.makedirs(d, exist_ok=True)
    E = np.load(f"{V}/cache/tr_emb.npy", mmap_mode="r")
    samp = np.sort(np.random.default_rng(1).choice(F, min(200_000, F), replace=False))
    out = []
    for lo, hi in [(0, 224), (224, 448)]:
        S = np.asarray(E[samp, lo:hi], np.float64); mu = S.mean(0)
        _, _, Vt = np.linalg.svd(S - mu, full_matrices=False); W = Vt[:32].T.astype(np.float32)
        K = np.empty((n_all, 32), np.float32)
        for s in range(0, n_all, 200_000):
            K[s:s + 200_000] = (np.asarray(E[s:s + 200_000, lo:hi], np.float32) - mu.astype(np.float32)) @ W
        K /= np.linalg.norm(K, axis=1, keepdims=True) + 1e-6
        out.append(K)
    np.save(f"{d}/u.npy", out[0]); np.save(f"{d}/v.npy", out[1]); _commit()
    return out[0], out[1]


def _cuda():
    import torch
    return torch.cuda.is_available()


def run_seed_ext(cfg, X, y, edges, mi, F, seed, dev, D, aux, key_idx):
    """run_seed for tabr_ext.ExtTabR. aux: device tensors over all rows: tms (hours), zoff, u, v (as configured)."""
    import numpy as np, torch, torch.nn.functional as Fn
    import tabr_local as T, tabr_ext as TE
    N = len(X)
    done = f"{D}/s{seed}_done.json"
    if os.path.exists(done):
        _p("skip done", D, seed); return json.load(open(done))
    ck = f"{D}/s{seed}_ckpt.pt"
    torch.manual_seed(seed)
    model = TE.ExtTabR(cfg, edges, mi, X.shape[1], key_idx).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    E, bs = cfg["epochs"], cfg["batch"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=E)
    g = torch.Generator(); g.manual_seed(10_000 + seed)
    yb = y[:F]; va = torch.arange(F, N, device=dev); yv = y[F:].cpu().numpy()
    baux = {}
    if "tms" in aux: baux["tms"] = aux["tms"][:F]
    if cfg["resid"]: baux["resid"] = yb - torch.sigmoid(aux["zoff"][:F])
    if cfg["cf"]:
        for sd in ("u", "v"):
            baux[sd] = aux[sd][:F]; baux[sd + "_sq"] = (baux[sd] ** 2).sum(1)

    def qa_of(rows):
        return {k: aux[k][rows] for k in aux}

    def embed():
        model.eval()
        with torch.no_grad():
            z = torch.cat([model.key(X[s:min(F, s + 2048)]) for s in range(0, F, 2048)])
        model.train(); return TE.ExtBank(z, yb, baux)

    def predict(rows, bank):
        model.eval()
        with torch.no_grad():
            o = torch.cat([model(X[rows[s:s + cfg["pred_chunk"]]], qa_of(rows[s:s + cfg["pred_chunk"]]), bank)
                           for s in range(0, len(rows), cfg["pred_chunk"])])
        model.train(); return torch.sigmoid(o).cpu().numpy()

    start, hist = 0, []
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        g.set_state(st["gen"]); torch.set_rng_state(st["rng"])
        if dev == "cuda":
            torch.cuda.set_rng_state(st["cuda_rng"])
        start, hist = st["epoch"] + 1, st["hist"]; _p(f"seed {seed}: resumed after epoch {st['epoch']}")
    tfit = aux["tms"][:F] if "tms" in aux else None
    t0 = time.time()
    for ep in range(start, E):
        perm = torch.randperm(F, generator=g).to(dev); losses = []
        bank = embed()
        for s in range(0, F, bs):
            b = perm[s:s + bs]
            sub = torch.nonzero(torch.rand(F, generator=g) < cfg["cand_frac"]).squeeze(1).to(dev)
            cut = None
            if cfg["past_gap"] > 0:
                gap = (torch.rand(len(b), generator=g) * cfg["past_gap"]).to(dev)
                cut = torch.searchsorted(tfit, aux["tms"][b] - gap)                 # rows strictly older than t - g
                cut = torch.where(cut < cfg["min_hist"], b, cut)                     # too little history: strict past
                cut = torch.where(b < cfg["min_hist"], torch.full_like(b, F), cut)  # start of window: no mask
            lg = model(X[b], qa_of(b), bank, b if cfg["self_excl"] else None, sub, cut)
            yy = y[b]; loss = Fn.binary_cross_entropy_with_logits(lg, yy)
            lp, ln = lg[yy > 0.5], lg[yy < 0.5]; m = min(len(lp), len(ln))
            if m and cfg["bpr"] > 0:
                loss = loss + cfg["bpr"] * Fn.softplus(-(lp[:m] - ln[:m])).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(loss.detach())
        sched.step()
        a = None
        if ep in cfg["eval_eps"] and len(va):
            bank = embed(); pv = predict(va, bank)
            a = T.auc(yv, pv); np.save(f"{D}/s{seed}_ep{ep}_va.npy", pv.astype(np.float32))
        hist.append(dict(epoch=ep, loss=float(torch.stack(losses).mean()), auc=a, min=(time.time() - t0) / 60))
        _p(f"{D.split('/')[-2]}/{D.split('/')[-1]} seed {seed} epoch {ep}: loss {hist[-1]['loss']:.4f} auc {a} ({hist[-1]['min']:.1f} min)")
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, f"{D}/s{seed}_ep{ep}_model.pt")
        st = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), gen=g.get_state(),
                  rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if dev == "cuda" else None,
                  epoch=ep, hist=hist)
        torch.save(st, ck + ".tmp"); os.replace(ck + ".tmp", ck); _commit()
        if os.environ.get("TABR_DIE_AFTER") == str(ep):
            raise RuntimeError(f"test kill after epoch {ep}")
    r = dict(hist=hist, cfg=cfg)
    _save_json(done, r)
    if os.path.exists(ck):
        os.remove(ck)
    _commit(); return r


def _job_ext(job, cfg, F, d, n_all, dev):
    import numpy as np, torch
    Xh = np.load(f"{d}/X.npy", mmap_mode="r"); yh = np.load(f"{V}/cache/y.npy").astype(np.float32)
    aux_np, key_idx = {}, None
    if cfg["resid"] or cfg["key_feats"]:
        zoff, gain = xgb_offset(F, np.asarray(Xh), yh)
        if cfg["resid"]:
            aux_np["zoff"] = zoff
        if cfg["key_feats"]:
            key_idx = sorted(sorted(gain, key=lambda j: -gain[j])[:cfg["key_feats"]])
    if cfg["past_gap"] > 0 or cfg["gap_emb"]:
        t = np.load(f"{V}/cache/tr_tms.npy").astype(np.float64)
        aux_np["tms"] = ((t - t[0]) / 3.6e6).astype(np.float32)
    if cfg["cf"]:
        aux_np["u"], aux_np["v"] = cf_keys(F, n_all)
    X = torch.as_tensor(np.asarray(Xh), device=dev); y = torch.as_tensor(yh, device=dev)
    aux = {k: torch.as_tensor(v, device=dev) for k, v in aux_np.items()}
    edges, mi = np.load(f"{d}/edges.npy"), np.load(f"{d}/miss_idx.npy")
    D = f"{OUT}/{job['name']}/{job['fold']}"; os.makedirs(D, exist_ok=True)
    res = {s: run_seed_ext(cfg, X, y, edges, mi, F, s, dev, D, aux, key_idx) for s in job["seeds"]}
    return dict(name=job["name"], fold=job["fold"], status="ok", auc={s: [h["auc"] for h in r["hist"]] for s, r in res.items()})


def _job(job):
    import numpy as np, torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = {**CFG, **job.get("cfg", {})}
    n_all = len(np.load(f"{V}/cache/y.npy", mmap_mode="r"))
    F = n_all if job["fold"] == "FULL" else (job.get("F") or SCHEMES[job["fold"]])
    d = prep(F)
    if cfg["ext"]:
        return _job_ext(job, cfg, F, d, n_all, dev)
    X = torch.as_tensor(np.load(f"{d}/X.npy"), device=dev)
    Xte = torch.as_tensor(np.load(f"{d}/X_te.npy"), device=dev) if F >= n_all else None
    y = torch.as_tensor(np.load(f"{V}/cache/y.npy")[:len(X)].astype(np.float32), device=dev)
    edges, mi = np.load(f"{d}/edges.npy"), np.load(f"{d}/miss_idx.npy")
    D = f"{OUT}/{job.get('name', 'A3')}/{job['fold']}"; os.makedirs(D, exist_ok=True)
    res = {s: run_seed(cfg, X, y, edges, mi, F, s, dev, D, Xte) for s in job["seeds"]}
    return dict(fold=job["fold"], status="ok", auc={s: [h["auc"] for h in r["hist"]] for s, r in res.items()})


def _run_jobs(jobs):
    out = []
    for j in jobs:
        try:
            out.append(_job(j))
        except Exception:
            out.append(dict(fold=j["fold"], status="error", error=traceback.format_exc()[-2000:]))
        _p("job done:", out[-1]); _save_json(f"{OUT}/queue_last.json", out); _commit()
    return out


@app.function(image=image, gpu=GPU, volumes={"/vol": vol}, cpu=4, memory=49152, timeout=6 * 3600,
              max_containers=1, retries=modal.Retries(max_retries=2, initial_delay=30.0))
def run_jobs(jobs: list):
    """COMPUTE.md serialization rule: this one container is the only job; it runs `jobs` strictly in order."""
    vol.reload()
    return _run_jobs(jobs)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "launch":
    folds, seeds = sys.argv[2].split(","), [int(s) for s in sys.argv[3].split(",")]
    fn = modal.Function.from_name(APP_NAME, "run_jobs")
    jobs = json.loads(sys.argv[4]) if len(sys.argv) > 4 else [dict(fold=f, seeds=seeds) for f in folds]
    call = fn.spawn(jobs)
    print("spawned", call.object_id)
