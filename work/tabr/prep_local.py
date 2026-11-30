"""TabR local sandbox: build per-fold inputs on CPU from sid's local cache (out/sid/*.npy).

Same input surface as the merge-2 TabR leg (work/merge/legs2_core.py via tf_data._prepare, PREP 15ea1dd4d7:
n_bins 32, use_eng on, eng2 off, no sid blocks): numerics minus the 3 epoch columns + 4 time features + the
row-local engineered block (dots / cos / latents / norms / rates / lags). Columns constant in the fit window are
dropped; 32-bin quantile edges and missing flags (> 1 % NaN) come from the fold's fit window only.

Local folds mirror the merge contract's cut points but use a short window each (100-300k rows, CPU):
  fit   = train rows [F - NF, F)     (the most recent NF rows before the cut)
  valid = train rows [F, F + NV)     (the rows right after the cut, strictly later in time)
Time features use float32 epoch columns from the cache (precision ~2 min; fine for day-scale ages).

Compliance: request_id is never read; every feature is row-local; statistics come from the fit window only.
Output: out/tabr/prep/<fold>/{X.npy (fit then valid rows), y.npy, edges.npy, miss_idx.npy, meta.json}
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "work", "transformer"))
from tf_data import _engineered, _cat_map, EPOCH_COLS, CAT_COLS  # noqa: E402  (verbatim row-local blocks)

CACHE = os.path.join(ROOT, "out", "sid")
OUT = os.path.join(ROOT, "out", "tabr", "prep")
FOLDS = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000, "V2": 1_150_000}
NF, NV, NBINS = 150_000, 60_000, 32


def time_feats(Xn, tms, col):
    now = tms.astype(np.float64) / 1000.0

    def ep(c):
        v = Xn[:, col[c]].astype(np.float64)
        return np.where(v > 1e11, v / 1000.0, v)
    e57, e58, e59 = ep("feature57"), ep("feature58"), ep("feature59")
    return np.column_stack([(now - e57) / 86400, (now - e58) / 86400, (now - e59) / 86400, e58 - e59]).astype(np.float32)


def assemble(sl):
    NUM = json.load(open(os.path.join(CACHE, "eda_artifacts.json")))["NUM_COLS"]
    col = {c: j for j, c in enumerate(NUM)}
    keep = [j for j, c in enumerate(NUM) if c not in EPOCH_COLS]
    Xn = np.asarray(np.load(os.path.join(CACHE, "tr_num.npy"), mmap_mode="r")[sl])
    E = np.asarray(np.load(os.path.join(CACHE, "tr_emb.npy"), mmap_mode="r")[sl])
    tms = np.asarray(np.load(os.path.join(CACHE, "tr_tms.npy"), mmap_mode="r")[sl])
    G, gn = _engineered(Xn, E, col)
    X = np.hstack([Xn[:, keep], time_feats(Xn, tms, col), G]).astype(np.float32)
    names = [NUM[j] for j in keep] + ["age57_d", "age58_d", "age59_d", "d58_59_s"] + gn
    return X, names


def build(fold):
    F = FOLDS[fold]; d = os.path.join(OUT, fold)
    if os.path.exists(os.path.join(d, "meta.json")):
        return
    t0 = time.time(); os.makedirs(d, exist_ok=True)
    X, names = assemble(slice(F - NF, F + NV))
    y = np.load(os.path.join(CACHE, "y.npy"), mmap_mode="r")[F - NF:F + NV].astype(np.float32)
    Xf = X[:NF]
    nan_frac = np.isnan(Xf).mean(0)
    with np.errstate(all="ignore"):
        edges = np.nanquantile(Xf, np.linspace(0, 1, NBINS + 1), axis=0).T.astype(np.float32)
    edges = np.where(np.isnan(edges), 0, edges)
    edges = np.maximum.accumulate(edges, axis=1)
    use = (edges[:, -1] - edges[:, 0]) > 0
    miss_cols = np.flatnonzero((nan_frac > 0.01) & use)
    miss_idx = np.searchsorted(np.flatnonzero(use), miss_cols)
    np.save(os.path.join(d, "X.npy"), np.ascontiguousarray(X[:, use]))
    np.save(os.path.join(d, "y.npy"), y)
    np.save(os.path.join(d, "edges.npy"), edges[use])
    np.save(os.path.join(d, "miss_idx.npy"), miss_idx)
    json.dump(dict(fold=fold, F=F, NF=NF, NV=NV, n_feat=int(use.sum()), n_miss=int(len(miss_idx)),
                   pos_fit=float(y[:NF].mean()), pos_va=float(y[NF:].mean()),
                   names=[n for n, u in zip(names, use) if u]), open(os.path.join(d, "meta.json"), "w"))
    print(fold, X.shape, "->", int(use.sum()), "feats", len(miss_idx), "miss", f"{time.time() - t0:.0f}s", flush=True)


def build_extra(fold, cat_min=30):
    """TabM's other inputs: the 14 raw 32-d embedding vectors (z-scored on the fit window), their 14 null flags, and the
    16 low-card categorical columns mapped like nn-pipeline _cat_map (fit-window frequency >= cat_min, else bucket 0;
    null = 1). No ID columns (author/item/user), no request_id."""
    F = FOLDS[fold]; d = os.path.join(OUT, fold)
    if os.path.exists(os.path.join(d, "cats.npy")):
        return
    sl = slice(F - NF, F + NV)
    E = np.asarray(np.load(os.path.join(CACHE, "tr_emb.npy"), mmap_mode="r")[sl])
    mu, sd = E[:NF].mean(0), E[:NF].std(0) + 1e-6
    np.save(os.path.join(d, "emb.npy"), ((E - mu) / sd).astype(np.float32))
    np.save(os.path.join(d, "embnull.npy"), np.asarray(np.load(os.path.join(CACHE, "tr_embnull.npy"), mmap_mode="r")[sl]).astype(np.float32))
    STR = json.load(open(os.path.join(CACHE, "eda_artifacts.json")))["STR_COLS"]
    C = np.load(os.path.join(CACHE, "tr_codes.npy"), mmap_mode="r")
    cats, card = [], []
    for c in CAT_COLS:
        j = STR.index(c); codes = np.asarray(C[sl, j]).astype(np.int64)
        ci, K = _cat_map(codes[:NF], codes, cat_min); cats.append(ci); card.append(int(K))
    np.save(os.path.join(d, "cats.npy"), np.column_stack(cats).astype(np.int64))
    m = json.load(open(os.path.join(d, "meta.json"))); m["card"] = card; json.dump(m, open(os.path.join(d, "meta.json"), "w"))
    print(fold, "extra: emb", E.shape, "cards", card, flush=True)


if __name__ == "__main__":
    for f in (sys.argv[1:] or list(FOLDS)):
        build(f); build_extra(f)
