# nn-pipeline: ground-up neural-network leg for ShareChat watch prediction (Claude Code, 2026-11-23).
# Modal app "nn-pipeline" on workspace modal-acct-a. Reads sid's cache on volume "sid-sharechat" (read-only use);
# writes only under /vol/nn/.
#   build_extra()     int64-exact time features from the raw parquet (float32 cache rounds epochs to ~2 min)
#   train_fold(cfg)   one config x one walk-forward fold x seeds -> result JSON + validation predictions
# Validation is identical to sid/sid_xgb_modal.py: fold = train rows [0,F) fit, [F,N) valid; every statistic is
# fit on [0,F) only. Compliance: request_id is never read; every feature is a function of the row itself plus
# statistics fit on train rows; test rows are only transformed.
import os, json, time, gc, math, traceback, contextlib
try:
    import modal
except ImportError:                                      # Kaggle / local: no Modal
    modal = None

# PLATFORM: "modal" (decorated remote functions on a Volume) or "local" (Kaggle kernel / this PC: plain functions,
# plain directories). NN_LOCAL=1 forces local even where the modal package is installed.
PLATFORM = "modal" if (modal is not None and not os.environ.get("NN_LOCAL")) else "local"
APP_NAME = os.environ.get("NN_APP", "nn-pipeline")     # NN_APP=nn-pipeline-dev for smoke tests of new code
VOL_NAME = os.environ.get("NN_VOL", "sid-sharechat")    # set NN_VOL at deploy time for a new workspace (baked into image env)
GPU = os.environ.get("NN_GPU", "H100")
if PLATFORM == "modal":
    app = modal.App(APP_NAME)
    vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
    image = modal.Image.debian_slim(python_version="3.12").pip_install(
        "torch==2.6.0", "numpy==2.2.6", "pandas==2.2.3", "pyarrow==19.0.1", "scikit-learn==1.6.1").env(
        {"NN_VOL": VOL_NAME, "NN_GPU": GPU,
         **{k: os.environ[k] for k in ("NN_OUT", "NN_XCACHE") if os.environ.get(k)}})   # baked at deploy time
else:
    class _NoVol:
        def commit(self): pass
        def reload(self): pass

    class _NoApp:
        def function(self, *a, **k):
            return lambda f: f
    app, vol, image = _NoApp(), _NoVol(), None

V = os.environ.get("NN_V", "/vol")                       # sid-layout array cache lives in {V}/cache (read-only use)
OUT = os.environ.get("NN_OUT", f"{V}/nn")               # everything this path writes
XC = os.environ.get("NN_XCACHE", f"{OUT}/cache")        # exact time features (build_extra)
RAW = os.environ.get("NN_RAW", f"{V}/raw")              # train.parquet / test.parquet
if PLATFORM == "modal":                                  # Git Bash rewrites /vol/... into C:/Program Files/Git/vol/...
    assert all(p.startswith("/") and ":" not in p for p in (V, OUT, XC, RAW)), f"mangled container paths: {OUT} {XC}"
SCHEMES = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000, "V2": 1_150_000, "FULL": None}
if os.environ.get("NN_SCHEMES"):                        # tests only: tiny-data fold sizes, e.g. {"V2": 20000, "FULL": null}
    SCHEMES = json.loads(os.environ["NN_SCHEMES"])
FOLDS = ["K1", "V1", "K3", "V2"]
XGB_REF = "results/CV/43ac4112__{fold}_va.npy"        # sid's XGB `base` (2-seed avg) on the same validation rows
CAT_COLS = [f"feature{i}" for i in [6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 20, 21, 22, 25]]
ID_COLS = ["feature23", "feature18"]                  # author, item: ablation arm only
EPOCH_COLS = ["feature57", "feature58", "feature59"]

DEFAULT = dict(
    seeds=[0, 1], epochs=10, patience=2, batch=2048, lr=1e-3, wd=1e-2, warmup=300, decay_after=2, decay=0.8,
    k=16, width=512, blocks=3, dropout=0.15, n_bins=16, d_ple=8, d_embproj=16, d_cat=8, cat_min=30,
    use_eng=True, use_raw_emb=True, ids=False, id_min=100, aux_pair=0.0, corrupt=0.0, ema=0.0, smoke=0,
    final_epochs=4, bilinear=0, top_flag=False, eng2=False, sid_blocks=(),
    # auxiliary losses (Siddhant's CIBMTR-HCT 11th-place NN, research/final-11th-place-submission.ipynb, mapped to AUC).
    # All 0 -> the loss is exactly the per-member BCE used by W1-W4 (bit-identical runs).
    bce_w=1.0,                     # weight of the pointwise BCE (HCT: ranking main loss + pointwise aux at ~0.27)
    pair_w=0.0, pair_kind="hinge", pair_margin=0.25,   # ALL pos x neg pairs in the batch, per member (HCT calc_loss)
    aux_head=0.0, aux_loss="mse",  # HCT aux_cls: hidden -> hidden/3 -> GELU -> 1 on the last hidden state, MSE/BCE to y
    grp_std=0.0, grp_bands=6,      # HCT race-loss std, with time bands of the fit window as the groups
    ncl=0.0,                       # negative-correlation learning: push the k members' probabilities apart
    amp="auto",                    # auto: bf16 on sm>=80 (H100/A100), fp16 + GradScaler below (T4); none on CPU
    # fixed-budget WSD schedule (PLAN A1): warmup -> constant lr -> linear cooldown to lr_end*lr over the last decay_frac
    # of budget_ep epochs; no early stopping; the run is scored on its FINAL weights (what a FULL refit reproduces).
    budget_ep=0.0, decay_frac=0.4, lr_end=0.02,   # budget_ep=0 -> legacy per-epoch decay + early stopping (bit-identical)
    save_ep=False,                 # write every epoch's valid preds (fp16) next to the checkpoint: snapshot ensembles offline
    nan_state=False,               # PLE: learned per-feature vector for NaN (default: NaN == "below the first edge")
    edge_mode="quantile",          # PLE edges: "quantile" (W1-W9) or "tie" (re-spend tied/zero-width bins, see _edges_tie)
    indep=False,                   # TabM default: each of the k members trains on its OWN shuffled batch every step
    stop_steps=0,                  # legacy schedule, stop after this many optimizer steps (0 = whole epochs); FULL refit length
    save_model=True,               # keep each finished seed's FINAL weights (fp16 state_dict + prep metadata) next to its preds
    ad_init="sign",                # first BatchEnsemble adapter: "sign" (+-1 per member x input dim, W1-W7) or
                                   # "normal_chunk" (TabM-dagger: one N(0,1) scale per member x feature token)
    # NN2 "PairTower" (NN2_DESIGN.md). arch="tabm" leaves every earlier config untouched.
    arch="tabm",                   # "tabm" (c1-c5) | "pairtower" (user/video towers + learned pair scores + rank-Gauss context)
    emb_scale="col",               # raw embeddings: "col" (per-dim z-score, W1-W11) | "vec" (one RMS scale per 32-d vector:
                                   # keeps the dot-product geometry; nulls stay exactly 0)
    nce=0.0, nce_tau=0.07,         # PairTower aux: in-batch user<->video InfoNCE weight, temperature (AT4CTR 4.4)
    pt_heads=8, pt_hd=32, pt_tw=256, pt_bott=32,   # tower heads x head dim, tower width, feature313-622 bottleneck width
)


def _host_peak_gb():
    try:
        import resource                                  # Linux (Modal/Kaggle); absent on Windows
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
    except Exception:
        return None


def _p(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, default=float, indent=1)


def _meta():
    with open(f"{V}/cache/meta.json") as f:
        return json.load(f)


# =====================================================================================================
# 0. array cache: VERBATIM port of sid/sid_xgb_modal.py build_cache (same layout, same codes) so a fresh
#    workspace reproduces sid's cache exactly. Only needed when the volume is not sid's.
# =====================================================================================================
@app.function(image=image, volumes={V: vol}, cpu=16, memory=131072, timeout=3 * 3600)
def build_cache(force: bool = False):
    import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
    vol.reload()
    if os.path.exists(f"{V}/cache/meta.json") and not force:
        _p("cache exists"); return _meta()
    os.makedirs(f"{V}/cache", exist_ok=True)
    TR, TE = f"{RAW}/train.parquet", f"{RAW}/test.parquet"
    types = {f.name: str(f.type) for f in pq.ParquetFile(TR).schema_arrow}
    LIST = [c for c, t in types.items() if t.startswith("list")]
    STR = [c for c, t in types.items() if t == "string" and c != "request_id"]
    NUM = [c for c in types if c not in LIST + STR + ["request_id", "watched", "feature1"]]

    def to_f32(col):
        return pc.cast(col, pa.float64()).to_numpy(zero_copy_only=False).astype(np.float32)

    def emb_block(col):
        col = col.combine_chunks()
        nulls = col.is_null().to_numpy(zero_copy_only=False)
        flat = pc.list_flatten(col).to_numpy(zero_copy_only=False).astype(np.float32)
        out = np.zeros((len(col), 32), np.float32)
        if (~nulls).sum():
            out[~nulls] = flat.reshape(-1, 32)
        return out, nulls

    def build(path, prefix, extra):
        pf = pq.ParquetFile(path); n = pf.metadata.num_rows
        Xn = np.empty((n, len(NUM)), np.float32); Xe = np.empty((n, 32 * len(LIST)), np.float32)
        En = np.zeros((n, len(LIST)), bool); tms = np.zeros(n, np.int64); ex = {k: [] for k in extra}
        pos = 0
        for i in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(i, columns=NUM + LIST + ["feature1"] + extra); m = t.num_rows
            Xn[pos:pos + m] = np.column_stack([to_f32(t[c]) for c in NUM])
            for j, c in enumerate(LIST):
                e, nl = emb_block(t[c]); Xe[pos:pos + m, j * 32:(j + 1) * 32] = e; En[pos:pos + m, j] = nl
            tms[pos:pos + m] = pc.cast(t["feature1"], pa.int64()).to_numpy()
            for k in extra:
                ex[k].append(t[k].to_numpy())
            pos += m; del t; gc.collect()
        np.save(f"{V}/cache/{prefix}_num.npy", Xn); np.save(f"{V}/cache/{prefix}_emb.npy", Xe)
        np.save(f"{V}/cache/{prefix}_embnull.npy", En); np.save(f"{V}/cache/{prefix}_tms.npy", tms)
        for k in extra:
            np.save(f"{V}/cache/{prefix}_{k}.npy", np.concatenate(ex[k]))
        _p(prefix, Xn.shape, Xe.shape)
        return n

    n_tr = build(TR, "tr", ["watched"]); n_te = build(TE, "te", ["id"])
    os.replace(f"{V}/cache/tr_watched.npy", f"{V}/cache/y.npy")
    ctr = np.empty((n_tr, len(STR)), np.int32); cte = np.empty((n_te, len(STR)), np.int32); levels = {}
    for j, c in enumerate(STR):
        a = pq.read_table(TR, columns=[c])[c].to_pandas(); b = pq.read_table(TE, columns=[c])[c].to_pandas()
        codes, uniques = pd.factorize(a)
        ctr[:, j] = codes
        idx = pd.Index(uniques).get_indexer(b); nb = b.isna().to_numpy()
        idx[(idx == -1) & ~nb] = -2; idx[nb] = -1
        cte[:, j] = idx; levels[c] = int(len(uniques))
    np.save(f"{V}/cache/tr_codes.npy", ctr); np.save(f"{V}/cache/te_codes.npy", cte)
    meta = dict(NUM=NUM, STR=STR, LIST=LIST, EMB=[f"{c}_d{d}" for c in LIST for d in range(32)],
                num_is_int=[types[c].startswith("int") for c in NUM], n_tr=n_tr, n_te=n_te, levels=levels)
    _save_json(f"{V}/cache/meta.json", meta)
    vol.commit()
    return meta


# =====================================================================================================
# 1. exact time features (row-local)
# =====================================================================================================
@app.function(image=image, volumes={V: vol}, cpu=8, memory=32768, timeout=3600)
def build_extra(force: bool = False):
    """age57/58/59 in days and d58_59 in seconds, from int64 raw values. ep(v) = v/1000 if v > 1e11 (ms) else v."""
    import numpy as np, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
    vol.reload()
    if os.path.exists(f"{XC}/tr_time.npy") and not force:
        return "exists"
    os.makedirs(XC, exist_ok=True)
    for part, fn in [("tr", "train"), ("te", "test")]:
        t = pq.read_table(f"{RAW}/{fn}.parquet", columns=["feature1"] + EPOCH_COLS)
        now = pc.cast(t["feature1"], pa.int64()).to_numpy().astype(np.float64) / 1000.0     # timestamp[ms] -> s
        def ep(c):
            v = pc.cast(t[c], pa.float64()).to_numpy(zero_copy_only=False)
            return np.where(v > 1e11, v / 1000.0, v)
        e57, e58, e59 = ep("feature57"), ep("feature58"), ep("feature59")
        out = np.column_stack([(now - e57) / 86400, (now - e58) / 86400, (now - e59) / 86400, e58 - e59]).astype(np.float32)
        np.save(f"{XC}/{part}_time.npy", out)
        _p(part, out.shape, "nan frac", np.isnan(out).mean(0))
    _save_json(f"{XC}/time.json", {"names": ["age57_d", "age58_d", "age59_d", "d58_59_s"]})
    vol.commit()
    return "built"


# =====================================================================================================
# 2. inputs: engineered row-local block + preprocessing fit on the fold's fit window
# =====================================================================================================
TRUE_PAIRS = [(30, 46), (32, 43), (31, 44)]        # strongest user x video pairs (research-findings.md §4.3)


def _engineered2(E):
    """Cross-model consistency: user-user and video-video dots (21 + 21) + Hadamard of the 3 true pairs (96)."""
    import numpy as np
    U = [E[:, i * 32:(i + 1) * 32] for i in range(7)]; W = [E[:, (7 + j) * 32:(8 + j) * 32] for j in range(7)]
    cols, names = [], []
    for a in range(7):
        for b in range(a + 1, 7):
            cols += [np.einsum("nd,nd->n", U[a], U[b]), np.einsum("nd,nd->n", W[a], W[b])]
            names += [f"uu_{26+a}_{26+b}", f"vv_{40+a}_{40+b}"]
    had = [U[u - 26] * W[v - 40] for u, v in TRUE_PAIRS]
    names += [f"had_{u}_{v}_{d}" for u, v in TRUE_PAIRS for d in range(32)]
    return np.column_stack(cols + had).astype(np.float32), names


def _engineered(Xn, E, col):
    """Row-local derived features. Xn: numeric (rows x 584), E: raw embeddings (rows x 448, nulls zero-filled)."""
    import numpy as np
    U = [E[:, i * 32:(i + 1) * 32] for i in range(7)]          # feature26..32
    W = [E[:, (7 + j) * 32:(8 + j) * 32] for j in range(7)]    # feature40..46
    nu = [np.linalg.norm(u, axis=1) for u in U]; nw = [np.linalg.norm(w, axis=1) for w in W]
    cols, names = [], []
    for i in range(7):
        bu = Xn[:, col[f"feature{33 + i}"]]
        for j in range(7):
            d = np.einsum("nd,nd->n", U[i], W[j])
            bv = Xn[:, col[f"feature{47 + j}"]]
            cols += [d, d / (nu[i] * nw[j] + 1e-6), d + bu + bv]
            names += [f"dot_{26+i}_{40+j}", f"cos_{26+i}_{40+j}", f"lat_{26+i}_{40+j}"]
    cols += nu + nw; names += [f"norm_{26+i}" for i in range(7)] + [f"norm_{40+j}" for j in range(7)]
    for lo, hi, den in [(61, 73, 60), (74, 86, 73)]:
        d = Xn[:, col[f"feature{den}"]]
        for i in range(lo, hi):
            if f"feature{i}" in col:
                cols.append(Xn[:, col[f"feature{i}"]] / (np.abs(d) + 1)); names.append(f"rate_{i}_{den}")
    for k in range(388, 413):
        a, b = f"feature{k}", f"feature{k + 28}"
        if a in col and b in col:
            cols.append(Xn[:, col[a]] - Xn[:, col[b]]); names.append(f"lag_{k}_{k+28}")
    return np.column_stack(cols).astype(np.float32), names


def _cat_map(codes_fit, codes_all, min_count):
    """codes: train-vocab ints (-1 null, -2 unseen). -> index: 0 rare/unseen-in-fit, 1 null, 2.. frequent in fit."""
    import numpy as np
    K = int(max(codes_all.max(), codes_fit.max(), 0)) + 1   # fit codes too (board 2125: latent IndexError on test)
    cnt = np.bincount(codes_fit[codes_fit >= 0], minlength=K)
    keep = np.flatnonzero(cnt >= min_count)
    lut = np.zeros(K, np.int64); lut[keep] = np.arange(len(keep)) + 2
    out = np.where(codes_all >= 0, lut[np.clip(codes_all, 0, K - 1)], 0)
    out[codes_all == -1] = 1
    return out, len(keep) + 2


def _edges_tie(Xs, nb):
    """Quantile PLE edges with tied edges re-spent. Columns dominated by one value (counters at 0, etc.) get several
    identical quantiles = zero-width bins. Keep the distinct quantile edges, then repeatedly split the interval holding
    the most rows strictly inside it at the median of those rows, until nb+1 edges exist or no interval holds rows.
    Pads with the last edge only when the column has fewer distinct values than bins. Fit-window sample only."""
    import numpy as np
    out = np.zeros((Xs.shape[1], nb + 1), np.float32)
    for j in range(Xs.shape[1]):
        v = np.sort(Xs[:, j][~np.isnan(Xs[:, j])])
        if not len(v):
            continue
        e = np.unique(np.quantile(v, np.linspace(0, 1, nb + 1)))
        while len(e) < nb + 1:
            lo = np.searchsorted(v, e[:-1], side="right"); hi = np.searchsorted(v, e[1:], side="left")
            inside = hi - lo
            k = int(np.argmax(inside))
            if inside[k] <= 0:
                break
            m = v[lo[k] + inside[k] // 2]                 # strictly inside (a, b): a new distinct edge
            e = np.unique(np.append(e, m))
        out[j] = np.pad(e, (0, nb + 1 - len(e)), mode="edge")
    return out


def _prepare(F, cfg, part="tr"):
    """Build model inputs for all rows of `part` (train or test) with preprocessing fit on train rows [0,F).
    Returns dict of numpy arrays + metadata. For part='te' the fit statistics still come from train rows [0,F)."""
    import numpy as np
    M = _meta(); NUM = M["NUM"]; col = {c: j for j, c in enumerate(NUM)}
    Xn_tr = np.load(f"{V}/cache/tr_num.npy", mmap_mode="r"); E_tr = np.load(f"{V}/cache/tr_emb.npy", mmap_mode="r")
    keep_num = [j for j, c in enumerate(NUM) if c not in EPOCH_COLS]

    scheme = "FULL" if F >= M["n_tr"] else {v: k for k, v in SCHEMES.items() if v}[F]
    SB = []                                         # sid's leak-checked per-fold feature blocks (fit-window statistics)
    for b in cfg["sid_blocks"]:
        j = json.load(open(f"{V}/feat/{scheme}/{b}.json"))
        if j["n"] and not j["cat"]:
            SB.append((j["names"], {pp: f"{V}/feat/{scheme}/{b}_{pp}.npy" for pp in ("tr", "te")}))

    def assemble(Xn, E, T, sl, pp):
        blocks, names = [Xn[:, keep_num], T], [NUM[j] for j in keep_num] + ["age57_d", "age58_d", "age59_d", "d58_59_s"]
        if cfg["use_eng"]:
            G, gn = _engineered(Xn, E, col); blocks.append(G); names += gn
        if cfg["eng2"]:
            G, gn = _engineered2(E); blocks.append(G); names += gn
        for nm, paths in SB:
            blocks.append(np.asarray(np.load(paths[pp], mmap_mode="r")[sl], np.float32)); names += [f"sid_{x}" for x in nm]
        return np.ascontiguousarray(np.hstack(blocks), np.float32), names

    # --- fit statistics on train rows [0, F)
    rng = np.random.default_rng(0)
    samp = np.sort(rng.choice(F, min(200_000, F), replace=False))
    Xs, names = assemble(np.asarray(Xn_tr[samp]), np.asarray(E_tr[samp]), np.load(f"{XC}/tr_time.npy")[samp], samp, "tr")
    nan_frac = np.isnan(Xs).mean(0)
    qs = np.linspace(0, 1, cfg["n_bins"] + 1)
    with np.errstate(all="ignore"):
        if cfg.get("edge_mode", "quantile") == "tie":
            edges = _edges_tie(Xs, cfg["n_bins"])
        else:
            edges = np.nanquantile(Xs, qs, axis=0).T.astype(np.float32)      # (n_feat, n_bins+1)
    edges = np.where(np.isnan(edges), 0, edges)
    edges = np.maximum.accumulate(edges, axis=1)
    const = (edges[:, -1] - edges[:, 0]) <= 0
    use = ~const
    miss_cols = np.flatnonzero((nan_frac > 0.01) & use)
    Es = np.asarray(E_tr[samp]); emu, esd = Es.mean(0), Es.std(0) + 1e-6
    if cfg.get("emb_scale", "col") == "vec":            # one RMS per 32-d vector over its non-null fit rows; no centring
        Ns = np.load(f"{V}/cache/tr_embnull.npy")[samp].astype(bool)
        rms = [float(np.sqrt((Es[~Ns[:, b], b * 32:(b + 1) * 32] ** 2).mean())) + 1e-6 if (~Ns[:, b]).any() else 1.0
               for b in range(14)]
        emu, esd = np.zeros(448, np.float32), np.repeat(np.asarray(rms, np.float32), 32)
    del Xs, Es; gc.collect()

    # --- transform the requested part
    n = M["n_tr"] if part == "tr" else M["n_te"]
    Xn = np.load(f"{V}/cache/{part}_num.npy", mmap_mode="r"); E = np.load(f"{V}/cache/{part}_emb.npy", mmap_mode="r")
    T = np.load(f"{XC}/{part}_time.npy")
    X = np.empty((n, int(use.sum())), np.float32); step = 200_000
    for s in range(0, n, step):
        Xi, _ = assemble(np.asarray(Xn[s:s + step]), np.asarray(E[s:s + step]), T[s:s + step], slice(s, s + step), part)
        X[s:s + step] = Xi[:, use]
    del T; gc.collect()
    miss_idx = np.searchsorted(np.flatnonzero(use), miss_cols)
    Emb = ((np.asarray(E) - emu) / esd).astype(np.float32) if cfg["use_raw_emb"] else None
    embnull = np.load(f"{V}/cache/{part}_embnull.npy").astype(np.float32)

    C_tr = np.load(f"{V}/cache/tr_codes.npy"); C = C_tr if part == "tr" else np.load(f"{V}/cache/te_codes.npy")
    sc = {c: j for j, c in enumerate(M["STR"])}
    cat_cols = CAT_COLS + (ID_COLS if cfg["ids"] else [])
    cats, card = [], []
    for c in cat_cols:
        mc = cfg["id_min"] if c in ID_COLS else cfg["cat_min"]
        ci, K = _cat_map(C_tr[:F, sc[c]], C[:, sc[c]], mc); cats.append(ci); card.append(K)
    a = C_tr[:, sc["feature23"]]; top_author = int(np.bincount(a[:F][a[:F] >= 0]).argmax())
    is_top = C[:, sc["feature23"]] == top_author
    if cfg["top_flag"]:
        cats.append(is_top.astype(np.int64)); card.append(2)
    out = dict(X=X, edges=edges[use], miss_idx=miss_idx, names=[nm for nm, u in zip(names, use) if u],
               Emb=Emb, embnull=embnull, cats=np.column_stack(cats).astype(np.int64), card=card, cat_cols=cat_cols,
               is_top=is_top)
    if cfg.get("arch") == "pairtower" and part == "tr":  # training-loss only (InfoNCE): ids + log fit-window frequency
        for key, c in (("item", "feature18"), ("user", "feature5")):
            v = C_tr[:, sc[c]].astype(np.int64); f = v[:F]
            cnt = np.bincount(f[f >= 0], minlength=int(v.max()) + 1)
            q = np.where(v >= 0, cnt[np.clip(v, 0, None)], 0) / F
            out[key] = v; out[f"lq_{key}"] = np.log(np.maximum(q, 1.0 / F)).astype(np.float32)
    return out


# =====================================================================================================
# 3. model
# =====================================================================================================
def _build_pairtower(D, cfg):
    """NN2 "PairTower" (NN2_DESIGN.md), k = 1. User tower (f26-32 + f33-39 + nulls) and video tower (f40-46 + f47-53 +
    nulls) -> 8 heads x 32 each. Pair scores = FvFM over the 49 raw user x video vector pairs (r init 1 on TRUE_PAIRS,
    0.1 elsewhere) + 64 head x head dots (DLRM). Context = rank-Gauss numerics (feature313-622 through a linear
    bottleneck) + NaN flags + null flags + categorical embeddings -> MLP. Logit = head(c) + w . (2 sigma(gate(c)) * pairs)
    + linear on the 14 bias scalars (FinalMLP-style gating; the gate starts at exactly 1)."""
    import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
    names = list(D["names"]); ix = {n: i for i, n in enumerate(names)}
    bu = [ix[f"feature{33 + i}"] for i in range(7) if f"feature{33 + i}" in ix]
    bv = [ix[f"feature{47 + j}"] for j in range(7) if f"feature{47 + j}" in ix]
    deep = [i for i, n in enumerate(names) if n.startswith("feature") and n[7:].isdigit() and 313 <= int(n[7:]) <= 622]
    skip = set(deep) | set(bu) | set(bv)
    rest = [i for i in range(len(names)) if i not in skip]
    H, hd, tw = cfg["pt_heads"], cfg["pt_hd"], cfg["pt_tw"]

    class RankGauss(nn.Module):
        """x -> sqrt(2) erfinv(2 F(x) - 1), F = fit-window CDF, piecewise-linear between the stored quantile edges.
        A value sitting on tied edges (a point mass, e.g. a counter at 0) gets the middle of its CDF jump. NaN -> 0."""
        def __init__(s, edges):
            super().__init__()
            s.register_buffer("edges", torch.tensor(np.ascontiguousarray(edges), dtype=torch.float32).contiguous())
        def forward(s, x):
            nanm = torch.isnan(x); xt = torch.nan_to_num(x.float(), 0.0).T.contiguous()       # (nf, B)
            e = s.edges; nb = e.shape[1] - 1
            r = torch.searchsorted(e, xt, right=True); l = torch.searchsorted(e, xt, right=False)
            jj = (r - 1).clamp(0, nb - 1)
            lo, hi = e.gather(1, jj), e.gather(1, jj + 1)
            cin = (jj + ((xt - lo) / (hi - lo).clamp_min(1e-12)).clamp(0, 1)) / nb
            cdf = torch.where(l < r, (l + r - 1).float() / (2 * nb), cin).clamp(1e-3, 1 - 1e-3)
            return (math.sqrt(2) * torch.erfinv(2 * cdf - 1)).T.masked_fill(nanm, 0.0)

    def tower(din):
        return nn.Sequential(nn.LayerNorm(din), nn.Linear(din, tw), nn.SiLU(), nn.Linear(tw, tw), nn.SiLU(), nn.Linear(tw, H * hd))

    class PairTower(nn.Module):
        def __init__(s):
            super().__init__()
            s.k, s.pred_rows = 1, 16384
            s.rg = RankGauss(D["edges"])
            for nm, v in (("miss_idx", D["miss_idx"]), ("bu", bu), ("bv", bv), ("deep", deep), ("rest", rest)):
                s.register_buffer(nm, torch.tensor(np.asarray(v, dtype=np.int64)))
            s.ut, s.vt = tower(7 * 32 + len(bu) + 7), tower(7 * 32 + len(bv) + 7)
            r = torch.full((7, 7, 32), 0.1)
            for u, v in TRUE_PAIRS:
                r[u - 26, v - 40] = 1.0
            s.r = nn.Parameter(r)
            s.bott = nn.Linear(len(deep), cfg["pt_bott"]) if deep else None
            s.cemb = nn.ModuleList([nn.Embedding(K, cfg["d_cat"]) for K in D["card"]])
            din = len(rest) + (cfg["pt_bott"] if deep else 0) + len(D["miss_idx"]) + 14 + len(D["card"]) * cfg["d_cat"]
            layers, d = [], din
            for _ in range(cfg["blocks"]):
                layers += [nn.Linear(d, cfg["width"]), nn.SiLU(), nn.Dropout(cfg["dropout"])]; d = cfg["width"]
            s.mlp = nn.Sequential(*layers)
            npair = 49 + H * H
            s.gate = nn.Linear(d, npair); nn.init.zeros_(s.gate.weight); nn.init.zeros_(s.gate.bias)
            s.wp = nn.Linear(npair, 1, bias=False)      # zero init: a random sign on the strong true-pair scores
            s.head = nn.Linear(d, 1)                    # (0.779 AUC alone) starts the model anti-predictive
            s.wb = nn.Linear(len(bu) + len(bv), 1, bias=False)
            nn.init.zeros_(s.wp.weight); nn.init.zeros_(s.wb.weight)
            s.din = din

        def forward(s, x, emb, embnull, cats, ret_h=False, member_rows=False):
            assert not member_rows, "PairTower has no BatchEnsemble members"
            z = s.rg(x)
            ev = emb.view(-1, 14, 32).float(); U, W = ev[:, :7], ev[:, 7:]
            zbu, zbv = z[:, s.bu], z[:, s.bv]
            mu = s.ut(torch.cat([U.flatten(1), zbu, embnull[:, :7]], 1)).view(-1, H, hd)
            mv = s.vt(torch.cat([W.flatten(1), zbv, embnull[:, 7:]], 1)).view(-1, H, hd)
            fm = torch.einsum("bik,ijk,bjk->bij", U, s.r, W).flatten(1) / math.sqrt(32)     # (B, 49)
            hdot = torch.einsum("bad,bcd->bac", mu, mv).flatten(1) / math.sqrt(hd)          # (B, H*H)
            sp = torch.cat([fm, hdot], 1)
            parts = [z[:, s.rest]]
            if s.bott is not None:
                parts.append(s.bott(z[:, s.deep]))
            if len(s.miss_idx):
                parts.append(torch.isnan(x[:, s.miss_idx]).float())
            parts.append(embnull)
            parts += [e(cats[:, i]) for i, e in enumerate(s.cemb)]
            c = s.mlp(torch.cat(parts, 1))
            out = s.head(c) + s.wp(2 * torch.sigmoid(s.gate(c)) * sp) + s.wb(torch.cat([zbu, zbv], 1))    # (B, 1)
            if ret_h:                                   # L2-normalised tower outputs for the InfoNCE aux (fp32)
                return out, (Fn.normalize(mu.float().flatten(1), dim=1), Fn.normalize(mv.float().flatten(1), dim=1))
            return out

    return PairTower()


def _build_model(D, cfg):
    import torch, torch.nn as nn
    if cfg.get("arch", "tabm") == "pairtower":
        return _build_pairtower(D, cfg)

    class PLE(nn.Module):
        """Piecewise-linear encoding on fixed quantile edges + per-feature linear + ReLU. NaN -> zeros."""
        def __init__(s, edges, d, nan_state=False):
            super().__init__()
            e = torch.tensor(edges, dtype=torch.float32)
            s.register_buffer("left", e[:, :-1]); s.register_buffer("width", (e[:, 1:] - e[:, :-1]).clamp_min(1e-6))
            nf, nb = s.left.shape
            s.w = nn.Parameter(torch.randn(nf, nb, d) * (1.0 / math.sqrt(nb))); s.b = nn.Parameter(torch.zeros(nf, d))
            s.nan = nn.Parameter(torch.zeros(nf, d)) if nan_state else None   # zeros: no RNG use, identical at init
        def forward(s, x):
            nanm = torch.isnan(x); x = torch.nan_to_num(x, 0.0)
            z = ((x.unsqueeze(-1) - s.left) / s.width).clamp(0, 1)
            z = z.masked_fill(nanm.unsqueeze(-1), 0.0)
            out = torch.relu(torch.einsum("bft,ftd->bfd", z, s.w) + s.b)
            if s.nan is not None:                       # learned NaN state (relu(b) at init == old behaviour)
                out = torch.where(nanm.unsqueeze(-1), s.nan + torch.relu(s.b), out)
            return out.flatten(1)

    class LinearBE(nn.Module):
        """BatchEnsemble linear: shared W, per-member input/output scales and bias. x: (B, k, din)."""
        def __init__(s, din, dout, k, first, chunks=None):
            super().__init__()
            s.lin = nn.Linear(din, dout, bias=False)
            r = torch.ones(k, din)
            if first and chunks is not None:            # TabM-dagger: one N(0,1) scale per (member, feature token)
                sz = torch.tensor(chunks)
                assert int(sz.sum()) == din, (int(sz.sum()), din)
                r = torch.randn(k, len(chunks)).repeat_interleave(sz, dim=1)
            elif first:
                r = torch.where(torch.rand(k, din) < 0.5, -1.0, 1.0)
            s.r = nn.Parameter(r); s.s = nn.Parameter(torch.ones(k, dout)); s.bias = nn.Parameter(torch.zeros(k, dout))
        def forward(s, x):
            return s.lin(x * s.r) * s.s + s.bias

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.k = cfg["k"]
            s.ple = PLE(D["edges"], cfg["d_ple"], cfg.get("nan_state", False))
            din = D["edges"].shape[0] * cfg["d_ple"] + len(D["miss_idx"])
            chunks = [cfg["d_ple"]] * D["edges"].shape[0] + [1] * len(D["miss_idx"])   # feature tokens, forward() order
            s.register_buffer("miss_idx", torch.tensor(D["miss_idx"], dtype=torch.long))
            if cfg["use_raw_emb"]:
                s.ew = nn.Parameter(torch.randn(14, 32, cfg["d_embproj"]) / math.sqrt(32)); s.eb = nn.Parameter(torch.zeros(14, cfg["d_embproj"]))
                din += 14 * cfg["d_embproj"]; chunks += [cfg["d_embproj"]] * 14
            din += 14
            s.bil = cfg["bilinear"] if cfg["use_raw_emb"] else 0
            if s.bil:                                   # learned low-rank bilinear u_i^T P_i^T Q_j v_j for all 49 pairs
                s.P = nn.Parameter(torch.randn(7, 32, s.bil) / math.sqrt(32)); s.Q = nn.Parameter(torch.randn(7, 32, s.bil) / math.sqrt(32))
                din += 49; chunks += [1] * 49
            chunks += [1] * 14                          # embnull flags
            s.cemb = nn.ModuleList([nn.Embedding(K, cfg["d_cat"]) for K in D["card"]]); din += len(D["card"]) * cfg["d_cat"]
            chunks += [cfg["d_cat"]] * len(D["card"])
            layers, d = [], din
            for i in range(cfg["blocks"]):
                layers.append(LinearBE(d, cfg["width"], s.k, first=(i == 0),
                                       chunks=chunks if (i == 0 and cfg.get("ad_init", "sign") == "normal_chunk") else None))
                d = cfg["width"]
            s.layers = nn.ModuleList(layers); s.drop = nn.Dropout(cfg["dropout"])
            s.head_w = nn.Parameter(torch.randn(s.k, d) / math.sqrt(d)); s.head_b = nn.Parameter(torch.zeros(s.k))
            s.din = din
            if cfg.get("aux_head", 0) > 0:              # created LAST so every existing init stays paired (PLAN 2.12)
                s.aux = nn.Sequential(nn.Linear(d, d // 3), nn.GELU(), nn.Linear(d // 3, 1))

        def forward(s, x, emb, embnull, cats, ret_h=False, member_rows=False):
            """member_rows=True: inputs hold k*B rows, member-major (rows [i*B,(i+1)*B) feed member i)."""
            parts = [s.ple(x)]
            if len(s.miss_idx):
                parts.append(torch.isnan(x[:, s.miss_idx]).float())
            if emb is not None:
                ev = emb.view(-1, 14, 32).float()
                parts.append(torch.relu(torch.einsum("bvd,vde->bve", ev, s.ew) + s.eb).flatten(1))
                if s.bil:
                    pu = torch.einsum("bid,ide->bie", ev[:, :7], s.P); qv = torch.einsum("bjd,jde->bje", ev[:, 7:], s.Q)
                    parts.append(torch.einsum("bie,bje->bij", pu, qv).flatten(1) / math.sqrt(s.bil))
            parts.append(embnull)
            parts += [e(cats[:, i]) for i, e in enumerate(s.cemb)]
            h = torch.cat(parts, 1)
            if member_rows:                             # (k*B, din) -> (B, k, din): member i sees its own rows
                h = h.view(s.k, -1, h.shape[1]).transpose(0, 1)
            else:
                h = h.unsqueeze(1).expand(-1, s.k, -1)
            for L in s.layers:
                h = s.drop(torch.relu(L(h)))
            out = (h * s.head_w).sum(-1) + s.head_b            # (B, k) logits
            return (out, h) if ret_h else out

    return Net()


# =====================================================================================================
# 4. training (shared by train_fold and final_fit)
# =====================================================================================================
def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def _dev():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _amp_dtype(cfg, dev):
    """None on CPU; bf16 where the GPU has native bf16 (sm>=80), else fp16 (T4 = sm75, needs a GradScaler)."""
    import torch
    if dev != "cuda" or cfg.get("amp", "auto") == "none":
        return None
    want = cfg.get("amp", "auto")
    if want == "auto":
        want = "bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16"
    return torch.bfloat16 if want == "bf16" else torch.float16


def _autocast(dev, dt):
    import torch
    return torch.autocast(dev, dtype=dt) if dt is not None else contextlib.nullcontext()


def _to_gpu(D, y=None, dev=None):
    """Move inputs to `dev` (default: the GPU if any). Embeddings are stored fp16 on a GPU (they are standardised; the
    model casts them back to fp32), which halves their memory on a 16 GB T4. dev="cpu" keeps a block on the host and
    _batch streams the rows it needs (final_fit uses this for the test rows)."""
    import torch
    dev = dev or _dev()
    edt = torch.float16 if dev == "cuda" else torch.float32
    G = dict(X=torch.from_numpy(D["X"]).to(dev),
             E=torch.from_numpy(D["Emb"]).to(dev, edt) if D["Emb"] is not None else None,
             N=torch.from_numpy(D["embnull"]).to(dev), C=torch.from_numpy(D["cats"]).to(dev))
    if y is not None:
        G["y"] = torch.from_numpy(y).to(dev)
    for k in ("item", "user", "lq_item", "lq_user"):     # PairTower InfoNCE (training loss only)
        if k in D:
            G[k] = torch.from_numpy(D[k]).to(dev)
    D["X"] = None; D["Emb"] = None; gc.collect()
    return G


def _batch(G, idx):
    if G["X"].device != idx.device:                      # host-resident block: gather on the host, ship the batch
        i, d = idx.to(G["X"].device), idx.device
        return (G["X"][i].to(d), G["E"][i].to(d) if G["E"] is not None else None, G["N"][i].to(d), G["C"][i].to(d))
    return G["X"][idx], (G["E"][idx] if G["E"] is not None else None), G["N"][idx], G["C"][idx]


def _predict(model, G, idx_all, dt=None):
    import torch
    model.eval(); out = []
    with torch.no_grad(), _autocast(idx_all.device.type, dt):
        if getattr(model, "pred_rows", None):            # PairTower: no (rows,k,din) / (rows,nf,nb) temporaries
            n = model.pred_rows
        else:
            nf, nb = model.ple.left.shape                 # cap both big temporaries at ~0.4-1.6 GB (16 GB T4 / laptop RAM):
            n = max(256, min(int(4e8 // (model.k * model.din)), int(1e8 // (nf * nb))))   # (rows,k,din) and PLE (rows,nf,nb)
        for s in range(0, len(idx_all), n):
            lg = model(*_batch(G, idx_all[s:s + n])).float()
            out.append(torch.sigmoid(lg).mean(1))
    model.train()
    return torch.cat(out).cpu().numpy()


def _cfg_hash(cfg):
    """Identity of the training-relevant config: checkpoints from a different config are never reused."""
    import hashlib
    skip = {"wave", "name", "fold", "force"}
    return hashlib.md5(json.dumps({k: v for k, v in sorted(cfg.items()) if k not in skip}, sort_keys=True, default=str).encode()).hexdigest()[:10]


def _ckpt_save(path, obj):
    """Atomic write of a checkpoint to the Volume + commit, so a killed container / disabled workspace loses <= 1 epoch."""
    import torch
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(obj, path + ".tmp"); os.replace(path + ".tmp", path); vol.commit()


def _save_weights(path, model, D, cfg):
    """Persist a trained seed for later inference: fp16 weights + everything _build_model needs (edges, miss_idx, card)."""
    import torch
    params = {n for n, _ in model.named_parameters()}   # weights fp16; buffers (PLE edges: large raw values) stay fp32
    sd = {k: (v.half() if (k in params and v.is_floating_point()) else v).cpu() for k, v in model.state_dict().items()}
    meta = dict(edges=D["edges"], miss_idx=D["miss_idx"], card=D["card"], names=D["names"],
                cfg={k: v for k, v in cfg.items() if k not in ("force",)})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(dict(state_dict=sd, meta=meta), path + ".tmp"); os.replace(path + ".tmp", path); vol.commit()


def _load_weights(path, dev=None):
    """Rebuild a saved seed (see _save_weights) for inference on inputs prepared with the same fold statistics."""
    import torch
    blob = torch.load(path, map_location="cpu", weights_only=False)
    m = blob["meta"]
    model = _build_model(dict(edges=m["edges"], miss_idx=m["miss_idx"], card=m["card"], names=m["names"]), m["cfg"])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in blob["state_dict"].items()})
    return model.to(dev or _dev()).eval(), m


def _ckpt_load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False) if path and os.path.exists(path) else None


_PREP = {}                                               # in-process memo of the last prepared fold (key, D, G)
_PREP_KEYS = ("n_bins", "use_eng", "eng2", "sid_blocks", "use_raw_emb", "cat_min", "ids", "id_min", "top_flag", "edge_mode",
              "emb_scale", "arch")


def _prep_key(F, cfg):
    return json.dumps([F] + [cfg[k] for k in _PREP_KEYS], default=str)


def _aux_on(cfg):
    return cfg.get("pair_w", 0) > 0 or cfg.get("aux_head", 0) > 0 or cfg.get("grp_std", 0) > 0 or cfg.get("ncl", 0) > 0 \
        or cfg.get("bce_w", 1.0) != 1.0 or cfg.get("nce", 0) > 0


def _wants_h(cfg):
    return cfg.get("aux_head", 0) > 0 or cfg.get("nce", 0) > 0


def _nce(zu, zv, yb, idx, G, tau):
    """In-batch user<->video InfoNCE over the watched rows (AT4CTR Eq. 6-7 / IntTower Eq. 10). zu, zv: (B, d) L2-normalised
    tower outputs. Anchors = watched rows; candidates = every row of the (random, never request-grouped) batch.
    logQ correction (Yi et al. 2019): subtract the log fit-window frequency of each candidate (item for user->video,
    user for video->user). False negatives masked: other rows with the same item or the same user. / (2 ln B)."""
    import torch, torch.nn.functional as Fn
    P = torch.nonzero(yb > 0.5).squeeze(1)
    B = len(yb)
    if len(P) < 2:
        return None
    S = (zu @ zv.T) / tau                                                       # (B, B): user i . video j
    it, us = G["item"][idx], G["user"][idx]
    same = ((it[:, None] == it[None, :]) & (it[:, None] >= 0)) | ((us[:, None] == us[None, :]) & (us[:, None] >= 0))
    same.fill_diagonal_(False)
    m = same[P]
    sui = (S[P] - G["lq_item"][idx][None, :]).masked_fill(m, float("-inf"))     # anchor: the watched row's user
    siu = (S.T[P] - G["lq_user"][idx][None, :]).masked_fill(m, float("-inf"))   # anchor: the watched row's video
    return (Fn.cross_entropy(sui, P) + Fn.cross_entropy(siu, P)) / (2 * math.log(B))


def _loss(model, lg, h, yb, idx, nfit, cfg, G=None):
    """Training loss on one batch. lg: (B, k) member logits (fp32), h: (B, k, width) last hidden state or None,
    yb: (B,) labels, idx: (B,) train row ids (time-ordered), nfit: rows in the fit window. Returns (loss, parts).
    With every aux knob at its default this is exactly the W1-W4 loss: mean per-member BCE."""
    import torch, torch.nn.functional as Fn
    yk = yb[:, None].expand_as(lg)
    per = Fn.binary_cross_entropy_with_logits(lg, yk, reduction="none")          # (B, k)
    bce = per.mean()
    if not _aux_on(cfg):
        return bce, {}
    parts = {"bce": bce}
    loss = cfg["bce_w"] * bce
    pm = yb > 0.5
    if cfg["pair_w"] > 0 and pm.any() and (~pm).any():
        # HCT calc_loss: every (pos, neg) pair in the batch, per member. AUC = share of correctly ordered pairs.
        d = lg[pm][:, None, :] - lg[~pm][None, :, :]                               # (P, N, k)
        pl = torch.relu(cfg["pair_margin"] - d) if cfg["pair_kind"] == "hinge" else Fn.softplus(cfg["pair_margin"] - d)
        parts["pair"] = pl.mean(); loss = loss + cfg["pair_w"] * parts["pair"]
    if cfg["aux_head"] > 0:
        a = model.aux(h.float()).squeeze(-1)                                       # (B, k), shared head over members, fp32
        parts["aux"] = (Fn.mse_loss(torch.sigmoid(a), yk) if cfg["aux_loss"] == "mse"
                        else Fn.binary_cross_entropy_with_logits(a, yk))
        loss = loss + cfg["aux_head"] * parts["aux"]
    if cfg["grp_std"] > 0:
        # HCT race-loss: std of the per-group losses. Groups = time bands of the fit window (row ids are time-ordered).
        band = torch.clamp(idx * cfg["grp_bands"] // max(nfit, 1), max=cfg["grp_bands"] - 1)
        pr = per.mean(1)
        gl = torch.stack([pr[band == b].mean() for b in torch.unique(band)])
        if len(gl) > 1:
            parts["grp"] = torch.sqrt(((gl - gl.mean()) ** 2).mean() + 1e-12); loss = loss + cfg["grp_std"] * parts["grp"]
    if cfg["ncl"] > 0:
        # Negative correlation learning (Liu & Yao 1999): reward each member for deviating from the (detached) ensemble mean.
        p = torch.sigmoid(lg)
        parts["ncl"] = ((p - p.mean(1, keepdim=True).detach()) ** 2).mean(); loss = loss - cfg["ncl"] * parts["ncl"]
    if cfg.get("nce", 0) > 0:
        ln = _nce(h[0], h[1], yb, idx, G, cfg["nce_tau"])
        if ln is not None:
            parts["nce"] = ln; loss = loss + cfg["nce"] * ln
    return loss, parts


def _run_seed(D, G, fit, cfg, seed, epochs, va=None, yv=None, tag="", ckpt=None):
    """Train one model. With va: early stopping on valid AUC, returns best-epoch preds. Without: exactly `epochs`.
    cfg['ema'] > 0: evaluate / return an exponential moving average of the weights (decay per step)."""
    import numpy as np, torch, torch.nn.functional as Fn, copy
    dev = G["X"].device.type
    dt = _amp_dtype(cfg, dev)
    torch.manual_seed(seed); np.random.seed(seed)
    model = _build_model(D, cfg).to(dev)
    ema = copy.deepcopy(model).eval() if cfg["ema"] > 0 else None
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    scaler = torch.amp.GradScaler("cuda", enabled=(dt == torch.float16))   # fp16 (T4) only; a no-op otherwise
    rng_get = torch.cuda.get_rng_state if dev == "cuda" else torch.get_rng_state
    rng_set = torch.cuda.set_rng_state if dev == "cuda" else torch.set_rng_state
    gfit = torch.from_numpy(fit).to(dev); gy = G["y"]
    steps_ep = math.ceil(len(fit) / cfg["batch"]); step = 0
    total = int(round(cfg.get("budget_ep", 0) * steps_ep))           # WSD step budget (0 = legacy schedule)
    d0 = int(total * (1 - cfg.get("decay_frac", 0.4)))

    def lr_at(step, ep):
        w = min(1.0, (step + 1) / cfg["warmup"])
        if not total:
            return cfg["lr"] * (cfg["decay"] ** max(0, ep - cfg["decay_after"] + 1)) * w
        if step < d0:
            return cfg["lr"] * w
        f = (total - step) / max(1, total - d0)                        # 1 -> 0 across the cooldown
        return cfg["lr"] * (cfg["lr_end"] + (1 - cfg["lr_end"]) * f)
    if total:
        epochs = math.ceil(total / steps_ep)
    stop = int(cfg.get("stop_steps", 0) or 0)
    if stop and not total:
        epochs = math.ceil(stop / steps_ep)
    best, best_ep, best_pred, hist, bad = -1.0, -1, None, [], 0
    last_pred = None                                     # WSD: predictions of the latest (final) weights
    g = torch.Generator(device=dev); g.manual_seed(seed)
    gva = torch.from_numpy(va).to(dev) if va is not None else None
    start_ep, stopped = 0, False
    st = _ckpt_load(ckpt)
    if st is not None:                                   # resume a partially trained seed (GPU checkpoint protocol)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); g.set_state(st["g"].cpu())
        rng_set(st["cuda_rng"].cpu())
        if st.get("scaler"):
            scaler.load_state_dict(st["scaler"])
        if ema is not None and st.get("ema") is not None:
            ema.load_state_dict(st["ema"])
        step, best, best_ep, best_pred, hist, bad = st["step"], st["best"], st["best_ep"], st["best_pred"], st["hist"], st["bad"]
        last_pred = st.get("last_pred")
        start_ep, stopped = st["ep"], st["stopped"]
        _p(tag, "seed", seed, f"RESUMED from checkpoint at epoch {start_ep} (stopped={stopped})")
    for ep in range(start_ep, epochs):
        if stopped:
            break
        te = time.time()
        perm = gfit[torch.randperm(len(gfit), device=dev, generator=g)]
        if cfg.get("indep"):                            # one permutation per member (TabM default)
            assert not _aux_on(cfg) and not cfg["corrupt"] and not cfg["aux_pair"], "indep supports plain BCE only"
            perms = torch.stack([perm] + [gfit[torch.randperm(len(gfit), device=dev, generator=g)] for _ in range(model.k - 1)])
        lr_ep = lr_at(step, ep); nst = 0
        tot = 0.0; acc = {}
        for s in range(0, len(perm), cfg["batch"]):
            if (total and step >= total) or (stop and not total and step >= stop):
                break
            idx = perm[s:s + cfg["batch"]]
            for pg in opt.param_groups:
                pg["lr"] = lr_at(step, ep)
            if cfg.get("indep"):
                ik = perms[:, s:s + cfg["batch"]]                       # (k, B)
                xb, eb, nb, cb = _batch(G, ik.reshape(-1)); yk = gy[ik].T  # targets (B, k)
                with _autocast(dev, dt):
                    lg = model(xb, eb, nb, cb, member_rows=True).float()
                loss = Fn.binary_cross_entropy_with_logits(lg, yk); _parts = {}
                opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); step += 1
                tot += float(loss.detach()); nst += 1
                continue
            xb, eb, nb, cb = _batch(G, idx); yb = gy[idx]
            if cfg["corrupt"] > 0:                        # Layer-6 style: resample features from random fit rows
                m = torch.rand_like(xb) < cfg["corrupt"]
                donor = gfit[torch.randint(len(gfit), (len(idx),), device=dev, generator=g)]
                xb = torch.where(m, G["X"][donor], xb)
            hb = None
            with _autocast(dev, dt):
                if _wants_h(cfg):
                    lg, hb = model(xb, eb, nb, cb, ret_h=True); lg = lg.float()
                else:
                    lg = model(xb, eb, nb, cb).float()
            loss, _parts = _loss(model, lg, hb, yb, idx, len(fit), cfg, G) if _aux_on(cfg) else \
                (Fn.binary_cross_entropy_with_logits(lg, yb[:, None].expand_as(lg)), {})
            if cfg["aux_pair"] > 0:                       # in-batch pairwise (random batch, never request-grouped)
                pos, neg = lg[yb > 0.5], lg[yb < 0.5]
                if len(pos) and len(neg):
                    nn_ = neg[torch.randint(len(neg), (len(pos) * 8,), device=dev)]
                    loss = loss + cfg["aux_pair"] * Fn.softplus(-(pos.repeat(8, 1) - nn_)).mean()
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); step += 1
            if ema is not None:
                with torch.no_grad():
                    for pe, pm_ in zip(ema.parameters(), model.parameters()):
                        pe.lerp_(pm_, 1 - cfg["ema"])
            tot += float(loss.detach()); nst += 1
            for kp, vp in _parts.items():
                acc[kp] = acc.get(kp, 0.0) + float(vp.detach())
        h = dict(epoch=ep + 1, loss=tot / max(nst, 1), lr=lr_ep, sec=time.time() - te)
        if total:
            h.update(lr_end_ep=lr_at(step - 1, ep), steps=step)
        h.update({f"l_{kp}": vp / max(nst, 1) for kp, vp in acc.items()})
        if va is not None:
            pv = _predict(ema if ema is not None else model, G, gva, dt); h["auc"] = _auc(yv, pv); last_pred = pv
            if cfg.get("save_ep") and ckpt:              # resume-safe: one file per finished epoch, kept after the seed is done
                os.makedirs(os.path.dirname(ckpt), exist_ok=True)
                np.save(ckpt.replace(".pt", f"_ep{ep + 1}.npy"), pv.astype(np.float16))
            if ema is not None:
                h["auc_raw"] = _auc(yv, _predict(model, G, gva, dt))
            if h["auc"] > best:
                best, best_ep, best_pred, bad = h["auc"], ep + 1, pv, 0
            else:
                bad += 1
        hist.append(h); _p(tag, "seed", seed, h)
        stopped = va is not None and not total and bad >= cfg["patience"]
        if ckpt:
            _ckpt_save(ckpt, dict(model=model.state_dict(), opt=opt.state_dict(), ema=ema.state_dict() if ema is not None else None,
                                  g=g.get_state(), cuda_rng=rng_get(), scaler=scaler.state_dict(), step=step, best=best, best_ep=best_ep,
                                  best_pred=best_pred, last_pred=last_pred if total else None, hist=hist, bad=bad, ep=ep + 1, stopped=stopped))
        if stopped:
            break
    final = ema if ema is not None else model
    out = dict(seed=seed, auc=best, best_epoch=best_ep, steps_per_epoch=steps_ep, hist=hist, steps=step)
    if total and va is not None:                     # WSD: the run's score is its FINAL weights; oracle kept as diagnostic
        out.update(auc_oracle=best, best_epoch_oracle=best_ep, auc=hist[-1]["auc"], best_epoch=len(hist), steps=step)
        best_pred = last_pred
    return out, best_pred, final


@app.function(image=image, gpu=GPU, volumes={V: vol}, cpu=8, memory=98304, timeout=3 * 3600, max_containers=1)   # COMPUTE.md: 1 GPU job at a time
def train_fold(cfg: dict):
    import numpy as np, torch
    vol.reload()
    cfg = {**DEFAULT, **cfg}
    wave, name, fold = cfg.get("wave", "adhoc"), cfg["name"], cfg["fold"]
    res_path = f"{OUT}/results/{wave}/{name}__{fold}.json"
    CK = f"{OUT}/ckpt/{wave}/{name}__{fold}/{_cfg_hash(cfg)}"
    if cfg.get("force") and os.path.isdir(CK):
        import shutil; shutil.rmtree(CK); vol.commit()
    t0 = time.time()
    if os.path.exists(res_path) and not cfg.get("force"):
        old = json.load(open(res_path))
        if old.get("status") == "ok":
            _p(name, fold, "already done -> skip"); return old
    try:
        if not os.path.exists(f"{XC}/tr_time.npy"):
            raise RuntimeError("run build_extra first")
        M = _meta(); N = M["n_tr"]; F = SCHEMES[fold]
        y = np.load(f"{V}/cache/y.npy").astype(np.float32)
        key = _prep_key(F, cfg)
        if _PREP.get("key") == key:                      # same inputs as the previous job in this process: reuse
            D, G = _PREP["D"], _PREP["G"]; _p(name, fold, "reusing prepared inputs")
        else:
            _PREP.clear(); gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            D = _prepare(F, cfg, "tr"); G = _to_gpu(D, y); _PREP.update(key=key, D=D, G=G)
        fit, va = np.arange(F), np.arange(F, N)
        if cfg["smoke"]:
            r = np.random.default_rng(0)
            fit = np.sort(r.choice(fit, cfg["smoke"], replace=False)); va = np.sort(r.choice(va, cfg["smoke"], replace=False))
        _p(name, fold, "prepared", tuple(G["X"].shape), "cat card", D["card"], f"{(time.time()-t0)/60:.1f} min")
        yv = y[va]
        runs, preds = [], []
        for seed in cfg["seeds"]:
            done = f"{CK}/s{seed}_done.json"
            if os.path.exists(done):                     # seed finished in an earlier (killed) container
                runs.append(json.load(open(done))); preds.append(np.load(f"{CK}/s{seed}_pred.npy")); continue
            r, pv, model = _run_seed(D, G, fit, cfg, seed, cfg["epochs"], va, yv, tag=f"{name} {fold}", ckpt=f"{CK}/s{seed}.pt")
            runs.append(r); preds.append(pv)
            if cfg.get("save_model", True):              # weights first, then the done-marker (resume never skips a seed
                _save_weights(f"{CK}/s{seed}_model.pt", model, D, cfg)   # whose weights are missing)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            np.save(f"{CK}/s{seed}_pred.npy", pv.astype(np.float32)); _save_json(done, r)
            if os.path.exists(f"{CK}/s{seed}.pt"):
                os.remove(f"{CK}/s{seed}.pt")
            vol.commit()
        pm = np.mean(preds, 0).astype(np.float32)
        it = D["is_top"][va]
        res = dict(status="ok", name=name, wave=wave, fold=fold, F=F, n_fit=int(len(fit)), n_valid=int(len(va)),
                   auc=_auc(yv, pm), auc_seeds=[r["auc"] for r in runs], best_epochs=[r["best_epoch"] for r in runs],
                   auc_top_author=_auc(yv[it], pm[it]), auc_rest=_auc(yv[~it], pm[~it]),
                   n_inputs=len(D["names"]), n_missing_flags=int(len(D["miss_idx"])), card=D["card"],
                   runs=runs, cfg=cfg, minutes=(time.time() - t0) / 60)
        xp = f"{V}/{XGB_REF.format(fold=fold)}"
        if os.path.exists(xp) and not cfg["smoke"]:
            px = np.load(xp)
            if len(px) == len(va):
                b = {f"w{w:.1f}": _auc(yv, (1 - w) * px + w * pm) for w in [0.2, 0.4, 0.6, 0.7, 0.8, 0.9]}
                res["xgb"] = dict(auc=_auc(yv, px), corr=float(np.corrcoef(px, pm)[0, 1]), blend_prob=b,
                                  best_w=max(b, key=b.get), best_delta=max(b.values()) - _auc(yv, px))
        os.makedirs(f"{OUT}/results/{wave}", exist_ok=True)
        np.save(f"{OUT}/results/{wave}/{name}__{fold}_va.npy", pm)
    except Exception:
        res = dict(status="error", name=name, wave=wave, fold=fold, cfg=cfg, error=traceback.format_exc(),
                   minutes=(time.time() - t0) / 60)
        _p(res["error"])
    _save_json(res_path, res); vol.commit()
    return res


# =====================================================================================================
# 5. final fit: all train rows, fixed epochs, several seeds -> test predictions + submission CSV
# =====================================================================================================
@app.function(image=image, gpu=GPU, volumes={V: vol}, cpu=8, memory=131072, timeout=4 * 3600, max_containers=1)
def final_fit(cfg: dict):
    """cfg['final_epochs'] = fixed epoch count (choose from the CV best epochs); cfg['seeds'] = seeds to average.
    Preprocessing statistics are fit on all train rows; test rows are only transformed (identical code path)."""
    import numpy as np, pandas as pd, torch, hashlib
    vol.reload()
    cfg = {**DEFAULT, **cfg}; name = cfg["name"]; t0 = time.time()
    M = _meta(); N = M["n_tr"]
    D = _prepare(N, cfg, "tr"); Dt = _prepare(N, cfg, "te")
    assert D["names"] == Dt["names"] and D["card"] == Dt["card"], "train/test preprocessing mismatch"
    y = np.load(f"{V}/cache/y.npy").astype(np.float32)
    _PREP.clear(); gc.collect()
    G = _to_gpu(D, y); Gt = _to_gpu(Dt, dev="cpu")      # test rows stay on the host (16 GB T4), streamed per batch
    dev = G["X"].device.type; dt = _amp_dtype(cfg, dev)
    te_idx = np.arange(M["n_te"]); gte = torch.from_numpy(te_idx).to(dev)
    preds, runs = [], []
    CK = f"{OUT}/ckpt/FINAL/{name}/{_cfg_hash(cfg)}"
    if cfg.get("force") and os.path.isdir(CK):
        import shutil; shutil.rmtree(CK); vol.commit()
    for seed in cfg["seeds"]:
        done = f"{CK}/s{seed}_done.json"
        if os.path.exists(done):                         # seed finished in an earlier (killed) container
            runs.append(json.load(open(done))); preds.append(np.load(f"{CK}/s{seed}_test.npy")); continue
        r, _, model = _run_seed(D, G, np.arange(N), cfg, seed, cfg["final_epochs"], tag=f"FINAL {name}", ckpt=f"{CK}/s{seed}.pt")
        p = _predict(model, Gt, gte, dt)
        rev = torch.from_numpy(te_idx[:1000][::-1].copy()).to(dev)     # row-order invariance BEFORE persisting the seed
        assert np.allclose(_predict(model, Gt, rev, dt)[::-1], p[:1000], atol=2e-3), "row-order dependence"
        preds.append(p); runs.append(r)
        if cfg.get("save_model", True):
            _save_weights(f"{CK}/s{seed}_model.pt", model, D, cfg)
        np.save(f"{CK}/s{seed}_test.npy", p.astype(np.float32)); _save_json(done, r)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if os.path.exists(f"{CK}/s{seed}.pt"):
            os.remove(f"{CK}/s{seed}.pt")
        vol.commit()
    pm = np.mean(preds, 0).astype(np.float64)
    ids = np.load(f"{V}/cache/te_id.npy", allow_pickle=True)
    assert len(ids) == len(pm) and np.isfinite(pm).all() and ((pm >= 0) & (pm <= 1)).all()
    os.makedirs(f"{OUT}/sub", exist_ok=True)
    np.save(f"{OUT}/sub/{name}_test.npy", pm.astype(np.float32))
    path = f"{OUT}/sub/{name}.csv"
    pd.DataFrame({"id": ids, "watched": pm}).to_csv(path, index=False)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    res = dict(status="ok", name=name, rows=int(len(pm)), mean=float(pm.mean()),
               seed_corr=float(np.corrcoef(preds)[0, 1]) if len(preds) > 1 else None,
               sha256=sha, runs=runs, cfg=cfg, minutes=(time.time() - t0) / 60)
    _save_json(f"{OUT}/sub/{name}.json", res); vol.commit()
    return res


# =====================================================================================================
# 6. serial queue (COMPUTE.md serialization rule: never more than 1 GPU job at a time)
# =====================================================================================================
@app.function(image=image, volumes={V: vol}, cpu=1, memory=2048, timeout=24 * 3600, max_containers=1)
def run_queue(jobs: list):
    """Run jobs strictly one after another. job = {"fn": "train_fold"|"final_fit", "cfg": {...}}.
    Idempotent with the checkpoint protocol: finished jobs are skipped, partial seeds resume."""
    out = []
    for j in jobs:
        fn = train_fold if j["fn"] == "train_fold" else final_fit
        tag = f'{j["fn"]} {j["cfg"].get("wave", "")}/{j["cfg"]["name"]}__{j["cfg"].get("fold", "")}'
        try:
            r = (fn.remote(j["cfg"]) if PLATFORM == "modal" else fn(j["cfg"])); out.append(dict(job=tag, status=r.get("status"), auc=r.get("auc")))
        except Exception as e:
            out.append(dict(job=tag, status="error", error=str(e)[:500]))
        _p("queue:", out[-1])
        _save_json(f"{OUT}/queue_last.json", out); vol.commit()
    return out


# =====================================================================================================
# 7. ONE GPU container per launch (Siddhant 2026-11-24: one Modal task at a time, nothing queued in Modal)
# =====================================================================================================
@app.function(image=image, gpu=GPU, volumes={V: vol}, cpu=8, memory=49152, timeout=3 * 3600, max_containers=1)
def run_jobs(jobs: list):
    """Run a short job list IN THIS CONTAINER, in order, sharing the prepared fold (_PREP memo). No CPU queue container,
    no spawned functions: exactly one GPU job exists. Host RAM 48 GB: measured peak 25-26 GB for a fold, plus the test block in final_fit."""
    import torch
    _p("device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", "torch", torch.__version__,
       "OUT", OUT, "XC", XC)
    out = []
    for j in jobs:
        fn = train_fold if j["fn"] == "train_fold" else final_fit
        call = getattr(fn, "local", fn)                  # in-process inside the container
        tag = f'{j["fn"]} {j["cfg"].get("wave", "")}/{j["cfg"]["name"]}__{j["cfg"].get("fold", "FULL")}'
        try:
            r = call(j["cfg"]); out.append(dict(job=tag, status=r.get("status"), auc=r.get("auc"), minutes=r.get("minutes"),
                                                gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
                                                host_peak_gb=_host_peak_gb()))
        except Exception as e:
            out.append(dict(job=tag, status="error", error=str(e)[:500]))
        _p("jobs:", out[-1]); _save_json(f"{OUT}/jobs_last.json", out); vol.commit()
    if torch.cuda.is_available():
        _p("peak GPU memory GB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
    return out

