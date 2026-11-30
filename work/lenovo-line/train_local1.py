# ShareChat local1 — Lenovo line. LightGBM all-features, CHUNKED loading.
# Why chunked: this machine's Windows commit limit (~36 GB) killed whole-table
# loads (ArrayMemoryError). We stream parquet row-batches into a preallocated
# float32 matrix; peak memory stays a few GB.
# Diverse config for ensemble value vs the Kaggle v1 line (seed 7, leaves 127, lr 0.03).
# Compliance: no request_id in any form, no cross-row/test statistics, no rank
# transforms. Features are row-local only: all numeric cols, string cols as
# categoricals, 35 embedding-geometry features (feature26-32 vs feature40-46).
import os, gc, time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

REPO = r"~\Downloads\ML-Competitions\sharechat-recsys"
BASE = os.path.join(REPO, "data", "sharechat")
OUT = os.path.join(REPO, "work", "lenovo-line")
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
BATCH = 100_000

schema = pq.read_schema(os.path.join(BASE, "train.parquet"))
names = schema.names
DROP = {"request_id", "watched", "feature15", "id"}
list_cols = [n for n in names if str(schema.field(n).type).startswith(("list", "large_list", "fixed_size_list"))]
str_cols = [n for n in names if str(schema.field(n).type) in ("string", "large_string") and n not in DROP]
num_cols = [n for n in names if n not in DROP and n not in list_cols and n not in str_cols]
U = [f"feature{i}" for i in range(26, 33)]
V = [f"feature{i}" for i in range(40, 47)]
GEO_NAMES = [f"{g}{u[-2:]}" for u in U for g in ("dot", "cos", "l2", "nu", "nv")]
FEAT_NAMES = num_cols + str_cols + GEO_NAMES
CAT_IDX = [len(num_cols) + i for i in range(len(str_cols))]
print(f"num={len(num_cols)} str={len(str_cols)} list={len(list_cols)} feats={len(FEAT_NAMES)}", flush=True)

def emb_matrix(arr):
    if hasattr(arr, "combine_chunks"):
        arr = arr.combine_chunks()
    flat = np.asarray(arr.values, dtype=np.float32)
    n = len(arr)
    nulls = arr.is_null().to_numpy(zero_copy_only=False)
    n_valid = int((~nulls).sum())
    mat = np.zeros((n, flat.size // max(n_valid, 1)), dtype=np.float32)
    if n_valid:
        mat[~nulls] = flat.reshape(n_valid, -1)
    return mat

def build_categories(path):
    """Pass over string cols only: global category index per column (train)."""
    import pyarrow.compute as pc
    pf = pq.ParquetFile(path)
    uniques = {c: set() for c in str_cols}
    for batch in pf.iter_batches(batch_size=200_000, columns=str_cols):
        t = pa.Table.from_batches([batch])
        for c in str_cols:
            uniques[c].update(x for x in pc.unique(t.column(c).combine_chunks()).to_pylist() if x is not None)
    return {c: pd.Index(sorted(v)) for c, v in uniques.items()}

def encode_strings(path, cat_maps):
    """Return int32 codes array (n, n_str), categories from cat_maps; unseen -> -1."""
    pf = pq.ParquetFile(path)
    n = pf.metadata.num_rows
    codes = np.empty((n, len(str_cols)), dtype=np.int32)
    r0 = 0
    for batch in pf.iter_batches(batch_size=200_000, columns=str_cols):
        t = pa.Table.from_batches([batch])
        m = batch.num_rows
        for j, c in enumerate(str_cols):
            codes[r0:r0 + m, j] = pd.Categorical(t.column(c).to_pandas(), categories=cat_maps[c]).codes.astype(np.int32)
        r0 += m
    return codes

def load_matrix(path, is_train, cat_maps=None):
    pf = pq.ParquetFile(path)
    n = pf.metadata.num_rows
    if is_train:
        cat_maps = build_categories(path)
        print(f"categories built {time.time()-t0:.0f}s", flush=True)
    codes = encode_strings(path, cat_maps)
    print(f"strings encoded {time.time()-t0:.0f}s", flush=True)
    X = np.empty((n, len(FEAT_NAMES)), dtype=np.float32)
    X[:, len(num_cols):len(num_cols) + len(str_cols)] = (codes + 1).astype(np.float32)
    del codes
    keep = num_cols + list_cols
    num_pos = {c: i for i, c in enumerate(num_cols)}
    geo_base = len(num_cols) + len(str_cols)
    r0 = 0
    for batch in pf.iter_batches(batch_size=BATCH, columns=keep):
        t = pa.Table.from_batches([batch])
        m = batch.num_rows
        for c in num_cols:
            col = t.column(c)
            if c == "feature1":
                arr = (col.cast("int64").to_numpy(zero_copy_only=False) // 1000).astype(np.float32)
            else:
                arr = col.to_numpy(zero_copy_only=False)
                arr = arr.astype(np.float32, copy=False) if arr.dtype != np.float32 else arr
            X[r0:r0 + m, num_pos[c]] = arr
        for gi, (u, v) in enumerate(zip(U, V)):
            um, vm = emb_matrix(t.column(u)), emb_matrix(t.column(v))
            dot = np.einsum("ij,ij->i", um, vm)
            nu = np.linalg.norm(um, axis=1); nv = np.linalg.norm(vm, axis=1)
            X[r0:r0 + m, geo_base + gi * 5 + 0] = dot
            X[r0:r0 + m, geo_base + gi * 5 + 1] = dot / (nu * nv + 1e-6)
            X[r0:r0 + m, geo_base + gi * 5 + 2] = np.sqrt(np.maximum(((um - vm) ** 2).sum(axis=1), 0))
            X[r0:r0 + m, geo_base + gi * 5 + 3] = nu
            X[r0:r0 + m, geo_base + gi * 5 + 4] = nv
            del um, vm
        r0 += m
        if r0 % 500_000 < BATCH:
            print(f"  rows {r0}/{n} {time.time()-t0:.0f}s", flush=True)
    gc.collect()
    y = None
    if is_train:
        y = pq.read_table(path, columns=["watched"]).column("watched").to_numpy(zero_copy_only=False).astype(np.int8)
    return X, y, cat_maps

print("loading train...", flush=True)
X, y, cat_maps = load_matrix(os.path.join(BASE, "train.parquet"), True)
print("train", X.shape, X.dtype, f"{time.time()-t0:.0f}s", flush=True)
f1 = FEAT_NAMES.index("feature1")
cut = np.quantile(X[:, f1], 0.8333)
tr_idx = X[:, f1] <= cut; va_idx = ~tr_idx
print(f"split train={tr_idx.sum()} valid={va_idx.sum()}", flush=True)

params = dict(objective="binary", metric="auc", learning_rate=0.03,
              num_leaves=127, min_data_in_leaf=60, feature_fraction=0.7,
              bagging_fraction=0.75, bagging_freq=1, lambda_l2=1.0,
              num_threads=8, seed=7, verbose=-1)
dtr = lgb.Dataset(X[tr_idx], label=y[tr_idx], categorical_feature=CAT_IDX, feature_name=FEAT_NAMES)
dva = lgb.Dataset(X[va_idx], label=y[va_idx], reference=dtr)
model = lgb.train(params, dtr, num_boost_round=4000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(200), lgb.log_evaluation(100)])
pred_va = model.predict(X[va_idx], num_iteration=model.best_iteration)
auc = roc_auc_score(y[va_idx], pred_va)
print(f"OOF-OOT AUC local1: {auc:.5f} best_iter={model.best_iteration}", flush=True)
del dtr, dva, pred_va; gc.collect()

full = lgb.Dataset(X, label=y, categorical_feature=CAT_IDX, feature_name=FEAT_NAMES)
model_full = lgb.train(params, full, num_boost_round=int(model.best_iteration * 1.1))
del full, X, y; gc.collect()

print("loading test...", flush=True)
Xt, _, _ = load_matrix(os.path.join(BASE, "test.parquet"), False, cat_maps=cat_maps)
print("test", Xt.shape, f"{time.time()-t0:.0f}s", flush=True)
test_pred = np.clip(model_full.predict(Xt), 0.001, 0.999)
del Xt; gc.collect()
sub = pd.read_csv(os.path.join(BASE, "sample_submission.csv"))
assert len(sub) == len(test_pred), (len(sub), len(test_pred))
sub["watched"] = test_pred
sub.to_csv(os.path.join(OUT, "submission_local1.csv"), index=False)
imp = pd.Series(model_full.feature_importance(importance_type="gain"), index=FEAT_NAMES).sort_values(ascending=False)
with open(os.path.join(OUT, "local1_metrics.txt"), "w") as f:
    f.write(f"OOF-OOT AUC local1: {auc:.5f}\nbest_iter={model.best_iteration}\n")
    f.write("config: num_leaves=127 lr=0.03 ff=0.7 bf=0.75 seed=7 min_data=60 threads=8 (chunked loader)\n")
    f.write("top30 gain:\n" + imp.head(30).to_string() + "\n")
    f.write(f"pred mean={test_pred.mean():.4f} std={test_pred.std():.4f} min={test_pred.min():.4f} max={test_pred.max():.4f}\n")
print("top30:\n", imp.head(30).to_string(), flush=True)
print(f"DONE local1 AUC={auc:.5f} elapsed={time.time()-t0:.0f}s", flush=True)
