"""DCN full-train fit + test preds for the merge-entry package.

Minimal extension of train_fold.py: identical champion recipe and
feature pipeline (deep-only MLP, hidden 128, dropout 0.1, lr 0.001,
batch 1024, crosses on, standardised numerics + embedding geometry),
but fit on ALL 1,537,638 train rows with the fixed-epoch protocol:
train 6 epochs, use the epoch-5 (last) state — NO valid split, no
epoch selection. Then predict the test parquet in parquet order,
in chunks (test matrix never fully materialised), standardised with
the full-train mu/sd only. Row-independent per-row predictions.

Outputs: preds/dcn_full_<tag>.npy (float32, test-row order),
one JSON line in results_full.jsonl.
Test loader: load_smoke_frame requires a `watched` column; the test
parquet has none, so load_test_frame below mirrors its feature
assembly exactly without the label (same numeric selection, same
embedding geometry, same crosses).
"""
from __future__ import annotations
import argparse, json, os, sys, time, types
import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

if "retrieval_model" not in sys.modules:
    try:
        import retrieval_model  # noqa: F401
    except ModuleNotFoundError:
        stub = types.ModuleType("retrieval_model")
        for _n in ("Bank", "RetrievalModel", "build_bank",
                   "check_batch_independence", "predict"):
            setattr(stub, _n, object)
        sys.modules["retrieval_model"] = stub

from smoke import load_smoke_frame, USER_EMB, VIDEO_EMB
from train_fold import DCNv2, load_fit, predict

TOTAL_ROWS = 1_537_638
TEST_ROWS = 1_037_090


def load_test_frame(path: str, rows: int, offset: int = 0):
    """Mirror of smoke.load_smoke_frame(crosses=True) minus the label."""
    lf = pl.scan_parquet(path)
    schema = lf.collect_schema()
    numeric = [n for n, t in schema.items()
               if str(t) in ("Float32", "Int64", "Int8", "Float64", "Int32")
               and n not in ("watched", "id")]
    cols = numeric + USER_EMB + VIDEO_EMB
    df = lf.select(cols).slice(offset, rows).collect()
    blocks = [df.select(numeric).to_numpy().astype(np.float32)]

    def emb_matrix(col: str) -> np.ndarray:
        arrs = df[col].to_numpy()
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
    cr = []
    for i in range(7):
        for j in range(7):
            d = (U[i] * V[j]).sum(axis=1, keepdims=True)
            cr += [d, d / (Un[i] * Vn[j] + 1e-9)]
    blocks.append(np.concatenate(cr, axis=1).astype(np.float32))
    x = np.concatenate(blocks, axis=1)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def run(args) -> dict:
    torch.manual_seed(args.seed)
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    rng = np.random.default_rng(args.seed)
    t_start = time.time()
    x_fit, y_fit, mu, sd = load_fit(args.data, TOTAL_ROWS, True)
    n_fit = len(x_fit)
    print(f"[{args.tag}] FULL fit {n_fit} pos {y_fit.mean():.4f} "
          f"hidden=128 dropout=0.1 lr=0.001 epochs=6 (fixed, take epoch 5) "
          f"seed={args.seed} crosses=True", flush=True)
    model = DCNv2(in_dim=x_fit.shape[1], cross_layers=2, cross_rank=16,
                  hidden=128, dropout=0.1, mode="deep-only")
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=6)
    for ep in range(6):
        t0 = time.time()
        model.train()
        perm = rng.permutation(n_fit)
        losses = []
        for i in range(0, n_fit, 1024):
            idx = perm[i:i + 1024]
            xb = torch.as_tensor(x_fit[idx]); yb = torch.as_tensor(y_fit[idx])
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        sched.step()
        print(f"[{args.tag}] epoch {ep}: BCE {np.mean(losses):.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    del x_fit, y_fit
    preds = np.empty(TEST_ROWS, dtype=np.float32)
    pos = 0
    while pos < TEST_ROWS:
        n = min(300_000, TEST_ROWS - pos)
        Xc = load_test_frame(args.test, n, offset=pos)
        Xc = ((Xc.astype(np.float64) - mu) / sd).astype(np.float32)
        preds[pos:pos + n] = predict(model, Xc)
        pos += n
        print(f"[test] predicted {pos}/{TEST_ROWS}", flush=True)
    assert not np.isnan(preds).any() and preds.min() >= 0 and preds.max() <= 1
    os.makedirs("preds", exist_ok=True)
    out = f"preds/dcn_full_{args.tag}.npy"
    np.save(out, preds)
    rec = {"tag": args.tag, "fit_rows": TOTAL_ROWS, "mode": "deep-only",
           "hidden": 128, "dropout": 0.1, "lr": 0.001, "epochs": 6,
           "epoch_protocol": "fixed_take_epoch_5_no_valid",
           "batch": 1024, "seed": args.seed, "crosses": True,
           "in_dim": 724, "test_rows": TEST_ROWS,
           "preds_file": out, "elapsed_s": round(time.time() - t_start, 1)}
    with open("results_full.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[{args.tag}] DONE test preds {out} "
          f"mean {preds.mean():.4f} ({time.time()-t_start:.0f}s)", flush=True)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=0)
    run(ap.parse_args())
