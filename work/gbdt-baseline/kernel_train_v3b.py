# ShareChat v1c — LightGBM all-features, numpy-first loading (v1b OOM'd in pandas).
# Compliance: no request_id, no cross-row features, no rank transforms.
import os, gc, time
import numpy as np
import pyarrow.parquet as pq
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

BASE = "/kaggle/input/competitions/sharechat"
OUT = "/kaggle/working"
t0 = time.time()

schema = pq.read_schema(f"{BASE}/train.parquet")
names = schema.names
DROP = {"request_id", "watched", "feature15", "id"}
list_cols = [n for n in names if str(schema.field(n).type).startswith(("list", "large_list", "fixed_size_list"))]
str_cols = [n for n in names if str(schema.field(n).type) in ("string", "large_string") and n not in DROP]
num_cols = [n for n in names if n not in DROP and n not in list_cols and n not in str_cols]
U = [f"feature{i}" for i in range(26, 33)]
V = [f"feature{i}" for i in range(40, 47)]
print(f"num={len(num_cols)} str={len(str_cols)} list={len(list_cols)}", flush=True)

def emb_matrix(arr_col):
    arr = arr_col.combine_chunks()
    flat = np.asarray(arr.values, dtype=np.float32)
    n = len(arr)
    nulls = arr.is_null().to_numpy(zero_copy_only=False)
    n_valid = int((~nulls).sum())
    mat = np.zeros((n, flat.size // max(n_valid, 1)), dtype=np.float32)
    if n_valid:
        mat[~nulls] = flat.reshape(n_valid, -1)
    return mat

def load_matrix(path, is_train, cat_maps=None):
    keep = list(dict.fromkeys(num_cols + str_cols + list_cols + (["watched", "feature1"] if is_train else [])))
    t = pq.read_table(path, columns=keep)
    n = t.num_rows
    blocks, feat_names = [], []
    for c in num_cols:
        col = t.column(c)
        if c == "feature1":
            arr = (col.cast("int64").to_numpy(zero_copy_only=False) // 1000).astype(np.float64)
        else:
            arr = col.to_numpy(zero_copy_only=False)
            arr = arr.astype(np.float32, copy=False) if arr.dtype != np.float32 else arr
        blocks.append(np.asarray(arr).reshape(n, 1)); feat_names.append(c)
    del arr
    cat_idx = []
    building = cat_maps is None
    if building:
        cat_maps = {}
    for c in str_cols:
        vals = t.column(c).to_pandas()
        if building:
            codes, uniques = pd.factorize(vals, sort=True)
            cat_maps[c] = uniques
        else:
            codes = pd.Categorical(vals, categories=cat_maps[c]).codes
        blocks.append((codes + 1).astype(np.float32).reshape(n, 1)); feat_names.append(c)
        cat_idx.append(len(feat_names) - 1)
    for u, v in zip(U, V):
        um, vm = emb_matrix(t.column(u)), emb_matrix(t.column(v))
        for i in range(um.shape[1]):
            blocks.append(um[:, i:i + 1]); feat_names.append(f"{u}d{i}")
        for i in range(vm.shape[1]):
            blocks.append(vm[:, i:i + 1]); feat_names.append(f"{v}d{i}")
        dot = np.einsum("ij,ij->i", um, vm)
        nu = np.linalg.norm(um, axis=1); nv = np.linalg.norm(vm, axis=1)
        k = u[-2:]
        geo = [dot, dot / (nu * nv + 1e-6), np.sqrt(np.maximum(((um - vm) ** 2).sum(axis=1), 0)), nu, nv]
        for gname, g in zip(["dot", "cos", "l2", "nu", "nv"], geo):
            blocks.append(g.astype(np.float32).reshape(n, 1)); feat_names.append(f"{gname}{k}")
        del um, vm
    X = np.concatenate(blocks, axis=1).astype(np.float32)  # v3b: avoid float64 upcast OOM
    del blocks, t
    gc.collect()
    y = None
    if is_train:
        y = pq.read_table(path, columns=["watched"]).column("watched").to_numpy(zero_copy_only=False).astype(np.int8)
    return X, y, feat_names, cat_idx, cat_maps

print("loading train...", flush=True)
X, y, feat_names, cat_idx, cat_maps = load_matrix(f"{BASE}/train.parquet", True)
print("train", X.shape, X.dtype, f"{time.time()-t0:.0f}s", flush=True)
# f19_present: shared feature19/feature21 missingness flag (code 0 == was null)
j19 = feat_names.index("feature19")
X = np.column_stack([X, (X[:, j19] == 0).astype(np.float32)])
feat_names.append("f19_present")

# ---- target encoding (train-only) + frequency encoding ----
TE_CANDIDATES = ["feature5", "feature18", "feature24", "feature23", "feature6", "feature20"]
TE_COLS = [c for c in TE_CANDIDATES if c in str_cols]
yf = y.astype(np.float64)
global_mean = float(yf.mean())
f1 = feat_names.index("feature1")

def smoothed_map(keys, vals, smooth=30.0):
    s = pd.Series(vals).groupby(keys).agg(["sum", "count"])
    enc = (s["sum"] + smooth * global_mean) / (s["count"] + smooth)
    return enc

te_keys_train = {}
for c in TE_COLS:
    j = feat_names.index(c)
    keys = X[:, j].astype(np.int64)  # codes+1, consistent train/test, 0 = unseen-in-train
    te_keys_train[c] = keys
    # OOF by 5 contiguous time blocks
    order = np.argsort(X[:, f1], kind="stable")
    oof = np.full(len(X), global_mean)
    for fold in np.array_split(order, 5):
        mask = np.ones(len(X), bool); mask[fold] = False
        enc = smoothed_map(keys[mask], yf[mask])
        oof[fold] = pd.Series(keys[fold]).map(enc).fillna(global_mean).values
    # frequency from train
    vc = pd.Series(keys).value_counts(normalize=True)
    freq_tr = pd.Series(keys).map(vc).fillna(0).values
    X = np.column_stack([X, oof.astype(np.float32), freq_tr.astype(np.float32)])
    feat_names += [f"te_{c}", f"freq_{c}"]
    print("TE done", c, flush=True)

cut = np.quantile(X[:, f1], 0.8333)
tr_idx = X[:, f1] <= cut; va_idx = ~tr_idx
print(f"split train={tr_idx.sum()} valid={va_idx.sum()}", flush=True)

params = dict(objective="binary", metric="auc", learning_rate=0.05,
              num_leaves=127, min_data_in_leaf=80, feature_fraction=0.75,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              num_threads=4, seed=42, verbose=-1)
dtr = lgb.Dataset(X[tr_idx], label=y[tr_idx], categorical_feature=cat_idx, feature_name=feat_names)
dva = lgb.Dataset(X[va_idx], label=y[va_idx], reference=dtr)
model = lgb.train(params, dtr, num_boost_round=5000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(250), lgb.log_evaluation(100)])
pred_va = model.predict(X[va_idx], num_iteration=model.best_iteration)
auc = roc_auc_score(y[va_idx], pred_va)
print(f"OOF-OOT AUC v3b: {auc:.5f} best_iter={model.best_iteration}", flush=True)
del dtr, dva, pred_va; gc.collect()

full = lgb.Dataset(X, label=y, categorical_feature=cat_idx, feature_name=feat_names)
model_full = lgb.train(params, full, num_boost_round=int(model.best_iteration * 1.1))
del full, X; gc.collect()

print("loading test...", flush=True)
Xt, _, _, _, _ = load_matrix(f"{BASE}/test.parquet", False, cat_maps=cat_maps)
print("test base", Xt.shape, f"{time.time()-t0:.0f}s", flush=True)
Xt = np.column_stack([Xt, (Xt[:, j19] == 0).astype(np.float32)])
for c in TE_COLS:
    j = feat_names.index(c)
    keys_te = Xt[:, j].astype(np.int64)
    enc = smoothed_map(te_keys_train[c], yf)
    te_vals = pd.Series(keys_te).map(enc).fillna(global_mean).values
    vc = pd.Series(te_keys_train[c]).value_counts(normalize=True)
    freq_te = pd.Series(keys_te).map(vc).fillna(0).values
    Xt = np.column_stack([Xt, te_vals.astype(np.float32), freq_te.astype(np.float32)])
    print("TE test done", c, flush=True)
test_pred = np.clip(model_full.predict(Xt), 0.001, 0.999)
sub = pd.read_csv(f"{BASE}/sample_submission.csv")
assert len(sub) == len(test_pred), (len(sub), len(test_pred))
sub["watched"] = test_pred
sub.to_csv(f"{OUT}/submission.csv", index=False)
imp = pd.Series(model_full.feature_importance(importance_type="gain"), index=feat_names).sort_values(ascending=False)
with open(f"{OUT}/v3b_metrics.txt", "w") as f:
    f.write(f"OOF-OOT AUC v3b: {auc:.5f}\nbest_iter={model.best_iteration}\n")
    f.write("top30 gain:\n" + imp.head(30).to_string() + "\n")
    f.write(f"pred mean={test_pred.mean():.4f} std={test_pred.std():.4f}\n")
print("top30:\n", imp.head(30).to_string(), flush=True)
print(f"DONE v3b AUC={auc:.5f} elapsed={time.time()-t0:.0f}s", flush=True)
