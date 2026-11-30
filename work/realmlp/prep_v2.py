"""Build the RealMLP V2 input matrix locally (memmap, low RAM) -> out/realmlp/v2/, then it is uploaded to modal-acct-c.
Numeric = the sid XGB+pca champion's 797 columns (1771ead8): 584 numerics + hour + 2 embedding-null flags + emb_cross (49)
+ latent (49) + emb_pca (112), raw embedding dims dropped. Order/names = sid_xgb_modal._load_matrix.
Categorical = the raw ID columns with <= MAX_LEVELS distinct values in the V2 fit window (counts only, fit rows only):
code by fit frequency rank 1..L, anything else (unseen in fit) -> 0.
All block statistics were fit on V2's fit window [0, 1,150,000) by sid_xgb_modal (out-of-block for fit rows)."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SID, BLK, OUT = ROOT / "out/sid", ROOT / "out/realmlp/blocks", ROOT / "out/realmlp/v2"
F = 1_150_000; MAX_LEVELS = 64
EMB_DIMS = {f"feature{i}_d{d}" for i in list(range(26, 33)) + list(range(40, 47)) for d in range(32)}
clean = lambda s: s.replace("[", "(").replace("]", ")").replace("<", "lt")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    M = json.loads((BLK / "meta.json").read_text()); N = M["n_tr"]
    num = np.load(SID / "tr_num.npy", mmap_mode="r"); assert num.shape == (N, len(M["NUM"]))
    tms = np.load(SID / "tr_tms.npy"); en = np.load(SID / "tr_embnull.npy"); L = M["LIST"]
    parts = [("num", list(M["NUM"]), num)]
    parts.append(("hour", ["hour"], ((((tms // 1000) % 86400) / 3600).astype(np.float32))[:, None]))
    parts.append(("embnull", ["u_emb_null", "v_emb_null"], np.column_stack([
        en[:, [L.index(f"feature{i}") for i in range(26, 33)]].any(1),
        en[:, [L.index(f"feature{i}") for i in range(40, 47)]].any(1)]).astype(np.float32)))
    for b in ["emb_cross", "latent", "emb_pca"]:
        j = json.loads((BLK / f"{b}.json").read_text()); A = np.load(BLK / f"{b}_tr.npy", mmap_mode="r")
        assert A.shape == (N, j["n"]), (b, A.shape); parts.append((b, j["names"], A))
    assert not any(n in EMB_DIMS for _, nm, _ in parts for n in nm)        # raw dims are not in these blocks
    names = [clean(n) for _, nm, _ in parts for n in nm]; W = len(names)
    print("numeric columns:", W, [(p, len(nm)) for p, nm, _ in parts]); assert W == 797, W
    X = np.lib.format.open_memmap(OUT / "X.npy", mode="w+", dtype=np.float32, shape=(N, W))
    off = 0
    for p, nm, A in parts:
        for lo in range(0, N, 200_000):
            X[lo:lo + 200_000, off:off + len(nm)] = A[lo:lo + 200_000]
        off += len(nm); print(" wrote", p, flush=True)
    X.flush()

    # low-cardinality ID columns as categoricals
    cj = json.loads((BLK / "cat_codes_usable.json").read_text()); Cc = np.load(BLK / "cat_codes_usable_tr.npy")
    cats, cnames, levels = [], [], {}
    for j, nm in enumerate(cj["names"]):
        v = np.nan_to_num(Cc[:, j], nan=-1).astype(np.int64)
        vals, cnt = np.unique(v[:F][v[:F] >= 0], return_counts=True)
        if len(vals) > MAX_LEVELS: continue
        order = vals[np.argsort(-cnt, kind="stable")]; lut = {k: i + 1 for i, k in enumerate(order)}
        cats.append(np.array([lut.get(k, 0) for k in range(int(v.max()) + 1)] + [0], np.int16)[np.where(v < 0, -1, v)])
        cnames.append(clean(nm)); levels[clean(nm)] = len(vals) + 1
    C = np.column_stack(cats).astype(np.int16) if cats else np.zeros((N, 0), np.int16)
    np.save(OUT / "C.npy", C)
    y = np.load(SID / "y.npy").astype(np.int8); assert len(y) == N; np.save(OUT / "y.npy", y)
    meta = dict(N=N, F=F, num_names=names, cat_names=cnames, cat_levels=levels,
                note="V2 fold: fit rows [0,F), valid [F,N). Same features as sid XGB+pca 1771ead8.")
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print("cats:", levels)

    # sanity: a few known-strong columns vs labels on valid rows, and NaN/inf census
    from sklearn.metrics import roc_auc_score
    Xr = np.load(OUT / "X.npy", mmap_mode="r"); yv = y[F:]
    for c in ["latent_u4_v6", "feature54", "latent_u6_v3"]:
        if c in names:
            x = np.asarray(Xr[F:, names.index(c)]); ok = np.isfinite(x)
            print(f" valid AUC {c}: {roc_auc_score(yv[ok], x[ok]):.4f}")
    s = np.asarray(Xr[::97]); print(" sample NaN frac", float(np.isnan(s).mean()), "inf", int(np.isinf(s).sum()),
                                    "max|x|", float(np.nanmax(np.abs(s))))


if __name__ == "__main__":
    main()
