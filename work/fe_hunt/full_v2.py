"""Full-size V2 run of the fe_hunt champion vs a control (Siddhant 2026-11-25 13:30).

  control = champion base (685 cols)            new = base + pr_res30 + dn_nk (the accepted arms)
Fit on ALL train rows [0, 1,150,000), early stopping on V2 [1,150,000, N); V2 preds + test preds from the same model
(no full refit). CPU XGB, harness params but eta 0.05. Outputs out/fe_hunt/full/{control,new}_{v2.npy,test.csv,model.json}.

  python work/fe_hunt/full_v2.py check      # test builder == cache on the first 20k train rows
  python work/fe_hunt/full_v2.py build      # full train + test matrices
  python work/fe_hunt/full_v2.py train <control|new>
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow as pa, pyarrow.compute as pc
sys.path.insert(0, str(Path(__file__).parent))
from harness import ROOT, O, C, NUM, S, N, MID, base_block, PARAMS, raw
import feats

D = C / "full"; D.mkdir(parents=True, exist_ok=True)
ART = json.load(open(O / "eda_artifacts.json")); EMB = [f"feature{i}" for i in list(range(26, 33)) + list(range(40, 47))]
ARMS = ["pr_res30", "dn_nk"]


def from_parquet(path, start=0, stop=None):
    pf = pq.ParquetFile(path); nums, embs, tms, ids = [], [], [], []; pos = 0
    for rb in pf.iter_batches(batch_size=65536, columns=NUM + EMB + ["feature1"] + (["id"] if "test" in str(path) else [])):
        if stop is not None and pos >= stop: break
        t = pa.Table.from_batches([rb]); pos += len(t)
        nums.append(np.column_stack([pc.cast(t[c], pa.float64()).to_numpy(zero_copy_only=False) for c in NUM]).astype(np.float32))
        E = np.zeros((len(t), 448), np.float32)
        for k, c in enumerate(EMB):
            col = t[c].combine_chunks(); valid = ~col.is_null().to_numpy(zero_copy_only=False)
            flat = col.flatten().to_numpy(zero_copy_only=False).astype(np.float32)
            E[np.flatnonzero(valid), k * 32:(k + 1) * 32] = flat.reshape(-1, 32)
        embs.append(E); tms.append(pc.cast(t["feature1"], pa.int64()).to_numpy())
        if "id" in t.column_names: ids.append(t["id"].to_numpy())
    num, emb, tm = np.vstack(nums), np.vstack(embs), np.concatenate(tms)
    return num[:stop], emb[:stop], tm[:stop], (np.concatenate(ids)[:stop] if ids else None)


def features(num, emb, tms):
    X, names = base_block(num, None, emb, tms); cols = [X]
    for a in ARMS:
        F, nm = feats.ARMS[a](num, None, emb, tms); F = F.astype(np.float32); F[~np.isfinite(F)] = np.nan; cols.append(F); names += nm
    return np.hstack(cols), names


def check():
    n = 20_000; num, emb, tm, _ = from_parquet(ROOT / "data/sharechat/train.parquet", stop=n)
    cn, _, ce, ct = raw(np.arange(n))
    print("num equal:", np.array_equal(np.nan_to_num(num, nan=-7), np.nan_to_num(cn, nan=-7)),
          "| emb max diff:", float(np.abs(emb - ce).max()), "| tms equal:", bool(np.array_equal(tm, ct)))
    a, _ = features(num, emb, tm); b, _ = features(cn, ce, ct)
    print("feature matrix equal:", np.array_equal(np.nan_to_num(a, nan=-7), np.nan_to_num(b, nan=-7)), a.shape)


CH = 150_000   # row chunk: the other sessions' jobs leave ~9 GB free, so everything streams through disk-backed arrays


def build():
    from numpy.lib.format import open_memmap
    t0 = time.time(); feats._raw("fit")                          # ratio priors need the fit sample; load it once
    _, names = features(*[a for i, a in enumerate(raw(np.arange(10))) if i != 1])
    (D / "names.json").write_text(json.dumps(names)); M = open_memmap(D / "X_train.npy", "w+", np.float32, (N, len(names)))
    for s in range(0, N, CH):
        num, _, emb, tms = raw(np.arange(s, min(s + CH, N))); M[s:s + len(num)] = features(num, emb, tms)[0]
    M.flush(); del M; print("train", (N, len(names)), f"{time.time() - t0:.0f}s", flush=True)
    nt = pq.ParquetFile(ROOT / "data/sharechat/test.parquet").metadata.num_rows
    M = open_memmap(D / "X_test.npy", "w+", np.float32, (nt, len(names))); ids = []; pos = 0
    for num, emb, tms, idc in test_chunks():
        M[pos:pos + len(num)] = features(num, emb, tms)[0]; ids.append(idc); pos += len(num)
    assert pos == nt; M.flush(); np.save(D / "test_ids.npy", np.concatenate(ids)); print("test", (nt, len(names)), f"{time.time() - t0:.0f}s", flush=True)


def test_chunks():
    """from_parquet, but yielding ~131k-row chunks (same per-row code path as the checked builder)."""
    pf = pq.ParquetFile(ROOT / "data/sharechat/test.parquet")
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=NUM + EMB + ["feature1", "id"])
        for off in range(0, len(t), 131_072):
            u = t.slice(off, 131_072)
            num = np.column_stack([pc.cast(u[c], pa.float64()).to_numpy(zero_copy_only=False) for c in NUM]).astype(np.float32)
            E = np.zeros((len(u), 448), np.float32)
            for k, c in enumerate(EMB):
                col = u[c].combine_chunks(); valid = ~col.is_null().to_numpy(zero_copy_only=False)
                E[np.flatnonzero(valid), k * 32:(k + 1) * 32] = col.flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(-1, 32)
            yield num, E, pc.cast(u["feature1"], pa.int64()).to_numpy(), u["id"].to_numpy(zero_copy_only=False)


def _qdm(X, lo, hi, k, y=None, ref=None):
    import xgboost as xgb
    class It(xgb.DataIter):
        def __init__(s): s.i = 0; super().__init__()
        def next(s, input_data):
            a = lo + s.i * CH
            if a >= hi: return 0
            b = min(a + CH, hi); input_data(data=np.ascontiguousarray(X[a:b, k]), label=None if y is None else y[a:b]); s.i += 1; return 1
        def reset(s): s.i = 0
    return xgb.QuantileDMatrix(It(), missing=np.nan, max_bin=PARAMS["max_bin"], ref=ref)


def train(kind):
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score as A
    names = json.loads((D / "names.json").read_text()); X = np.load(D / "X_train.npy", mmap_mode="r")
    k = slice(0, 685) if kind == "control" else slice(0, len(names))
    y = np.load(O / "y.npy").astype(np.float32); t0 = time.time()
    dtr = _qdm(X, 0, S, k, y); dva = _qdm(X, S, N, k, y, ref=dtr)
    b = xgb.train({**PARAMS, "eta": 0.05, "seed": 0}, dtr, 5000, evals=[(dva, "v2")], early_stopping_rounds=100, verbose_eval=100)
    it = (0, b.best_iteration + 1); pv = b.predict(dva, iteration_range=it); h = MID - S; yv = y[S:]
    b.save_model(str(D / f"{kind}_model.json")); np.save(D / f"{kind}_v2.npy", pv.astype(np.float32))
    del dtr, dva; Xt = np.load(D / "X_test.npy", mmap_mode="r")
    pt = np.concatenate([b.predict(xgb.DMatrix(np.ascontiguousarray(Xt[a:a + CH, k]), missing=np.nan), iteration_range=it)
                         for a in range(0, len(Xt), CH)])
    pd.DataFrame({"id": np.load(D / "test_ids.npy", allow_pickle=True), "watched": pt}).to_csv(D / f"{kind}_test.csv", index=False)
    r = dict(kind=kind, ncol=len(k), auc=A(yv, pv), h1=A(yv[:h], pv[:h]), h2=A(yv[h:], pv[h:]), iters=b.best_iteration + 1,
             minutes=round((time.time() - t0) / 60, 1), test_mean=float(pt.mean()))
    (D / f"{kind}_result.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r), flush=True)


if __name__ == "__main__":
    {"check": check, "build": build, "train": lambda: train(sys.argv[2])}[sys.argv[1]]()
