# transformer path: input preparation. VERBATIM copy of work/nn-pipeline/nn_modal.py (sha256 bfa19a2807fc, 2026-11-23)
# lines 21-28 (paths, folds, columns), _meta, _engineered2, _engineered, _cat_map, _prepare -- so the transformer sees
# exactly the same rows, folds, features and fit-window statistics as the TabM leg and its OOF preds align row-for-row.
# Do not edit the copied functions; changes to inputs belong in tf_model.py (tokenization) or a new function here.
# Compliance: request_id is never read; every column is row-local; statistics are fit on train rows [0, F) only.
import os, json, gc

V = "/vol"
OUT = f"{V}/nn"
SCHEMES = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000, "V2": 1_150_000, "FULL": None}
FOLDS = ["K1", "V1", "K3", "V2"]
XGB_REF = "results/CV/43ac4112__{fold}_va.npy"        # sid's XGB `base` (2-seed avg) on the same validation rows
CAT_COLS = [f"feature{i}" for i in [6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 20, 21, 22, 25]]
ID_COLS = ["feature23", "feature18"]                  # author, item: ablation arm only
EPOCH_COLS = ["feature57", "feature58", "feature59"]


def _meta():
    with open(f"{V}/cache/meta.json") as f:
        return json.load(f)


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
    # deviation from the nn-pipeline copy (latent crash found by test_wrapper.py): K must also cover the fit codes,
    # else a test part whose max code is below a kept fit code indexes past lut. Identical output whenever the old
    # line did not crash (lut entries for every code in codes_all are unchanged).
    K = int(max(codes_all.max(), codes_fit.max(), 0)) + 1
    cnt = np.bincount(codes_fit[codes_fit >= 0], minlength=K)
    keep = np.flatnonzero(cnt >= min_count)
    lut = np.zeros(K, np.int64); lut[keep] = np.arange(len(keep)) + 2
    out = np.where(codes_all >= 0, lut[np.clip(codes_all, 0, K - 1)], 0)
    out[codes_all == -1] = 1
    return out, len(keep) + 2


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
    Xs, names = assemble(np.asarray(Xn_tr[samp]), np.asarray(E_tr[samp]), np.load(f"{OUT}/cache/tr_time.npy")[samp], samp, "tr")
    nan_frac = np.isnan(Xs).mean(0)
    qs = np.linspace(0, 1, cfg["n_bins"] + 1)
    with np.errstate(all="ignore"):
        edges = np.nanquantile(Xs, qs, axis=0).T.astype(np.float32)          # (n_feat, n_bins+1)
    edges = np.where(np.isnan(edges), 0, edges)
    edges = np.maximum.accumulate(edges, axis=1)
    const = (edges[:, -1] - edges[:, 0]) <= 0
    use = ~const
    miss_cols = np.flatnonzero((nan_frac > 0.01) & use)
    Es = np.asarray(E_tr[samp]); emu, esd = Es.mean(0), Es.std(0) + 1e-6
    del Xs, Es; gc.collect()

    # --- transform the requested part
    n = M["n_tr"] if part == "tr" else M["n_te"]
    Xn = np.load(f"{V}/cache/{part}_num.npy", mmap_mode="r"); E = np.load(f"{V}/cache/{part}_emb.npy", mmap_mode="r")
    T = np.load(f"{OUT}/cache/{part}_time.npy")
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
    return dict(X=X, edges=edges[use], miss_idx=miss_idx, names=[nm for nm, u in zip(names, use) if u],
                Emb=Emb, embnull=embnull, cats=np.column_stack(cats).astype(np.int64), card=card, cat_cols=cat_cols,
                is_top=is_top)
