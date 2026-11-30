"""Raw-dims-view MLP on the exact 150k sandbox split (decorrelation probe).

View = scalar numerics + the 448 RAW embedding dims (14 list cols x 32),
WITHOUT the geometry/cross features the XGB and the retrieval encoder use.
Hypothesis (user directive 2026-11-24): a different input view decorrelates
from XGB (same-surface MLP measured Pearson 0.88, blend gain only +0.0015)
and adds ensemble value despite a lower solo score.
Split identical to train.py/xgb150k.py: first 150k rows, fit 80%, val 20%.
Saves preds/preds_rawdims150k.npz (preds, y) + results_rawdims.jsonl line.
"""
import sys, os, json, time
import numpy as np
import polars as pl
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

DATA = sys.argv[1]
ROWS = 150000
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
torch.manual_seed(0)
rng = np.random.default_rng(0)

t0 = time.time()
lf = pl.scan_parquet(DATA)
schema = lf.collect_schema()
numeric = [n for n, t in schema.items()
           if str(t) in ("Float32", "Int64", "Int8", "Float64", "Int32")
           and n != "watched"]
emb_cols = [n for n, t in schema.items() if str(t).startswith("List")]
df = lf.select(numeric + emb_cols + ["watched"]).limit(ROWS).collect()
y = df["watched"].to_numpy().astype(np.float32)
blocks = [df.select(numeric).to_numpy().astype(np.float32)]


def emb_matrix(col):
    arrs = df[col].to_numpy()
    out = np.zeros((len(arrs), 32), dtype=np.float32)
    by_len = {}
    for i, a in enumerate(arrs):
        if a is not None and len(a) > 0:
            by_len.setdefault(min(len(a), 32), []).append(i)
    for length, idxs in by_len.items():
        out[idxs, :length] = np.stack([np.asarray(arrs[i][:length])
                                       for i in idxs])
    return out


for c in emb_cols:
    blocks.append(emb_matrix(c))
X = np.concatenate(blocks, axis=1)
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
n_fit = int(0.8 * len(y))
Xtr, ytr, Xva, yva = X[:n_fit], y[:n_fit], X[n_fit:], y[n_fit:]
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
Xtr = (Xtr - mu) / sd
Xva = (Xva - mu) / sd
print(f"loaded X {X.shape} ({len(numeric)} numerics + {len(emb_cols)}x32 raw dims)"
      f" in {time.time()-t0:.0f}s", flush=True)

model = nn.Sequential(
    nn.Linear(X.shape[1], 256), nn.GELU(), nn.Dropout(0.1),
    nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.1),
    nn.Linear(256, 1))
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
lossf = nn.BCEWithLogitsLoss()
EPOCHS, BS = 8, 1024
steps = int(np.ceil(len(ytr) / BS)) * EPOCHS
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
xtr = torch.tensor(Xtr)
ytr_t = torch.tensor(ytr).unsqueeze(1)
xva = torch.tensor(Xva)
best_auc, best_preds = 0.0, None
for ep in range(EPOCHS):
    model.train()
    perm = torch.randperm(len(xtr))
    for i in range(0, len(xtr), BS):
        idx = perm[i:i + BS]
        opt.zero_grad()
        out = model(xtr[idx])
        loss = lossf(out, ytr_t[idx])
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        pv = torch.sigmoid(model(xva)).numpy().ravel()
    auc = roc_auc_score(yva, pv)
    print(f"epoch {ep} val AUC {auc:.4f}", flush=True)
    if auc > best_auc:
        best_auc, best_preds = auc, pv.copy()
print(f"rawdims150k best val AUC {best_auc:.4f} ({time.time()-t0:.0f}s total)",
      flush=True)
os.makedirs("preds", exist_ok=True)
np.savez("preds/preds_rawdims150k.npz", preds=best_preds, y=yva)
with open("results_rawdims.jsonl", "a") as f:
    f.write(json.dumps({"tag": "rawdims150k", "rows": ROWS,
                        "best_val_auc": round(float(best_auc), 4),
                        "in_dim": int(X.shape[1])}) + "\n")
