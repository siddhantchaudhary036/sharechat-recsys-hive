"""Low-level CPU smoke test for the retrieval path.

NOT a score run. Proves, on a small time-ordered subsample and one CPU:
  1. the loader + feature assembly work end to end,
  2. the ModernNCA retrieval head trains (loss falls, val AUC sane),
  3. the compliance invariants hold in code: bank = fit window only,
     and predictions are batch-independent (max diff ~ 0).

Usage:  python smoke.py [--rows 60000] [--epochs 3] [--bank 16000]
Data:   reads the hive's local train parquet (path via --data).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import polars as pl
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from retrieval_model import (Bank, RetrievalModel, build_bank,
                             check_batch_independence, predict)

USER_EMB = [f"feature{i}" for i in range(26, 33)]    # 7 x 32d user
VIDEO_EMB = [f"feature{i}" for i in range(40, 47)]   # 7 x 32d video


ID_NUMERICS = ("feature5", "feature18", "feature24")  # user / item IDs.
# NOTE (verified 2026-11-24): these columns are String dtype in the parquet,
# so they NEVER enter the numeric matrix (loader takes numeric dtypes only).
# --drop-id-numerics is therefore a no-op; it8's +0.0023 over it5 was NOT an
# ID effect (identical features; the delta came from the retrieval stage's
# chunked top-k merge changing neighbour tie-breaking between the two runs).


def load_smoke_frame(path: str, rows: int, crosses: bool = False,
                     drop_ids: bool = False, offset: int = 0):
    """`rows` rows in stored (time) order starting at `offset` -> (X float32, y float32).

    Features: all scalar numeric columns (strings skipped in the smoke;
    request_id and feature1 excluded) + per-pair embedding geometry
    (norms, dot, cosine) and per-embedding means. ~627 columns.
    crosses=True appends the 49 off-diagonal user x video crosses
    (dot + cosine for every user-emb i x video-emb j pair, +98 cols) —
    the block the hive verified at +0.005-0.006 on XGB and NN
    (research/path-review-20261123.md).
    """
    lf = pl.scan_parquet(path)
    schema = lf.collect_schema()
    numeric = [n for n, t in schema.items()
               if str(t) in ("Float32", "Int64", "Int8", "Float64", "Int32")
               and n not in ("watched",)
               and not (drop_ids and n in ID_NUMERICS)]
    cols = numeric + USER_EMB + VIDEO_EMB + ["watched"]
    df = lf.select(cols).slice(offset, rows).collect()
    y = df["watched"].to_numpy().astype(np.float32)
    blocks = [df.select(numeric).to_numpy().astype(np.float32)]

    def emb_matrix(col: str) -> np.ndarray:
        # List lengths vary per row (some short / null): build a fixed
        # (n, 32) float32 matrix by grouping rows by list length.
        arrs = df[col].to_numpy()  # object array of arrays / None
        out = np.zeros((len(arrs), 32), dtype=np.float32)
        by_len: dict[int, list[int]] = {}
        for i, a in enumerate(arrs):
            if a is not None and len(a) > 0:
                by_len.setdefault(min(len(a), 32), []).append(i)
        for length, idxs in by_len.items():
            out[idxs, :length] = np.stack(
                [np.asarray(arrs[i][:length]) for i in idxs])
        return out

    U = [emb_matrix(c) for c in USER_EMB]
    V = [emb_matrix(c) for c in VIDEO_EMB]
    Un = [np.linalg.norm(u, axis=1, keepdims=True) for u in U]
    Vn = [np.linalg.norm(v, axis=1, keepdims=True) for v in V]
    geo = []
    for i in range(7):
        u, v = U[i], V[i]
        dot = (u * v).sum(axis=1, keepdims=True)
        geo += [Un[i], Vn[i], dot, dot / (Un[i] * Vn[i] + 1e-9),
                u.mean(axis=1, keepdims=True), v.mean(axis=1, keepdims=True)]
    blocks.append(np.concatenate(geo, axis=1).astype(np.float32))
    if crosses:
        cr = []
        for i in range(7):
            for j in range(7):
                d = (U[i] * V[j]).sum(axis=1, keepdims=True)
                cr += [d, d / (Un[i] * Vn[j] + 1e-9)]
        blocks.append(np.concatenate(cr, axis=1).astype(np.float32))
    x = np.concatenate(blocks, axis=1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../../data/raw/train.parquet")
    ap.add_argument("--rows", type=int, default=60000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bank", type=int, default=16000)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    t0 = time.time()
    x, y = load_smoke_frame(args.data, args.rows)
    n_fit = int(0.8 * len(x))
    x_fit, y_fit = x[:n_fit], y[:n_fit]
    x_val, y_val = x[n_fit:], y[n_fit:]
    mu, sd = x_fit.mean(0), x_fit.std(0) + 1e-6     # fit-window stats only
    x_fit = (x_fit - mu) / sd
    x_val = (x_val - mu) / sd
    print(f"loaded {x.shape} in {time.time()-t0:.1f}s | fit {len(x_fit)} "
          f"val {len(x_val)} | pos rate {y.mean():.4f}")

    # Context baseline on identical features.
    lr = LogisticRegression(max_iter=200, C=0.1)
    lr.fit(x_fit, y_fit)
    print(f"logreg val AUC (context): "
          f"{roc_auc_score(y_val, lr.predict_proba(x_val)[:, 1]):.4f}")

    model = RetrievalModel(in_dim=x.shape[1], k=args.k)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    bank_rows = rng.choice(n_fit, size=min(args.bank, n_fit),
                           replace=False)
    bank_pos = {int(r): i for i, r in enumerate(bank_rows)}

    for ep in range(args.epochs):
        bank = build_bank(model, x_fit[bank_rows], y_fit[bank_rows])
        model.train()
        perm = rng.permutation(n_fit)
        losses = []
        for i in range(0, n_fit, 512):
            idx = perm[i:i + 512]
            xb = torch.as_tensor(x_fit[idx])
            yb = torch.as_tensor(y_fit[idx])
            excl = torch.tensor([bank_pos.get(int(j), -1) for j in idx])
            p = model(xb, bank, exclude_idx=excl).clamp(1e-6, 1 - 1e-6)
            loss = torch.nn.functional.binary_cross_entropy(p, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss))
        bank = build_bank(model, x_fit[bank_rows], y_fit[bank_rows])
        auc = roc_auc_score(y_val, predict(model, x_val, bank))
        print(f"epoch {ep}: train BCE {np.mean(losses):.4f} | "
              f"retrieval val AUC {auc:.4f} | tau {model.log_temp.exp():.3f}")

    bank = build_bank(model, x_fit[bank_rows], y_fit[bank_rows])
    diff = check_batch_independence(model, x_val, bank)
    print(f"batch-independence max diff: {diff:.2e} "
          f"({'PASS' if diff < 1e-5 else 'FAIL'})")
    print(f"smoke done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
