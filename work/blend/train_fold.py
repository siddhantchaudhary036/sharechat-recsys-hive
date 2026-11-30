"""DCN fold trainer for the DCN x TabM blend path.

Trains the DCN-v2 path champion architecture (deep-only MLP by default)
on one walk-forward fold of the nn-pipeline / sid fold contract:
  K1 fit [0, 600k)   V1 fit [0, 800k)   K3 fit [0, 1.0M)   V2 fit [0, 1.15M)
  valid = [fit_end, 1,537,638) in every case.
Features: smoke.load_smoke_frame (scalar numerics + per-pair embedding
geometry; crosses=True appends the 49 off-diagonal dot+cos crosses) --
the exact surface of the DCN-v2 sandbox champion.
Standardisation from the fold's fit window only. Epoch protocol:
--take-epoch N = fixed (train N+1 epochs, save epoch N's preds, no
selection on the scored rows; the honest protocol, matching c5's fixed
E4). Default -1 = oracle (best epoch on the fold's valid AUC, the
sandbox protocol of both parent paths) — measured inflation ~+0.0002
on the solo at this scale; see README protocol correction 2026-11-24.
Outputs: preds/dcn_<fold>_<tag>.npy (float32, valid-row order),
preds/y_<fold>.npy (labels, written if absent), one JSON line in
results.jsonl. Memory: fit loaded in 400k-row chunks into a preallocated
float32 matrix with running standardisation stats; valid loaded in
300k-row chunks and standardised per chunk. Peak on the largest fold
(V2) ~= fit 3.3 GB + valid 1.1 GB + one loader chunk ~= 5.5 GB.
"""
from __future__ import annotations
import argparse, json, os, sys, time, types
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

if "retrieval_model" not in sys.modules:
    try:
        import retrieval_model  # noqa: F401
    except ModuleNotFoundError:
        stub = types.ModuleType("retrieval_model")
        for _n in ("Bank", "RetrievalModel", "build_bank",
                   "check_batch_independence", "predict"):
            setattr(stub, _n, object)
        sys.modules["retrieval_model"] = stub

from smoke import load_smoke_frame

TOTAL_ROWS = 1_537_638
FOLDS = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000, "V2": 1_150_000}


class CrossLayer(nn.Module):
    def __init__(self, dim: int, rank: int):
        super().__init__()
        self.dim = dim
        self.rank = rank if (rank and 0 < rank < dim) else 0
        if self.rank:
            self.U = nn.Parameter(torch.empty(dim, self.rank))
            self.V = nn.Parameter(torch.empty(self.rank, dim))
            nn.init.xavier_uniform_(self.U); nn.init.xavier_uniform_(self.V)
        else:
            self.W = nn.Parameter(torch.empty(dim, dim))
            nn.init.xavier_uniform_(self.W)
        self.b = nn.Parameter(torch.zeros(dim))

    def forward(self, x0, xl):
        if self.rank:
            h = xl @ self.V.T @ self.U.T
        else:
            h = xl @ self.W.T
        return x0 * (h + self.b) + xl


class DCNv2(nn.Module):
    def __init__(self, in_dim, cross_layers=3, cross_rank=32, hidden=256,
                 dropout=0.1, mode="parallel"):
        super().__init__()
        self.mode = mode
        self.cross = nn.ModuleList([CrossLayer(in_dim, cross_rank)
                                    for _ in range(cross_layers)])
        self.deep = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
        )
        if mode == "cross-only":
            head_in = in_dim
        elif mode in ("deep-only", "stacked"):
            head_in = hidden
        else:
            head_in = in_dim + hidden
        self.head = nn.Linear(head_in, 1)

    def forward(self, x):
        x0 = x
        xl = x
        for layer in self.cross:
            xl = layer(x0, xl)
        if self.mode == "cross-only":
            return self.head(xl).squeeze(-1)
        if self.mode == "deep-only":
            return self.head(self.deep(x)).squeeze(-1)
        if self.mode == "stacked":
            return self.head(self.deep(xl)).squeeze(-1)
        deep_out = self.deep(x)
        return self.head(torch.cat([xl, deep_out], dim=1)).squeeze(-1)


def load_fit(data, fit_end, crosses, chunk=400_000):
    """Load fit rows [0, fit_end) in chunks; return X float32, y, mu, sd."""
    X = None
    y = np.empty(fit_end, dtype=np.float32)
    s = None
    ss = None
    pos = 0
    while pos < fit_end:
        n = min(chunk, fit_end - pos)
        Xc, yc = load_smoke_frame(data, n, crosses=crosses, offset=pos)
        Xc = np.asarray(Xc, dtype=np.float64)
        if X is None:
            X = np.empty((fit_end, Xc.shape[1]), dtype=np.float32)
            s = np.zeros(Xc.shape[1]); ss = np.zeros(Xc.shape[1])
        X[pos:pos + n] = Xc.astype(np.float32)
        y[pos:pos + n] = np.asarray(yc, dtype=np.float32)
        s += Xc.sum(0); ss += (Xc ** 2).sum(0)
        pos += n
        print(f"[fit] loaded {pos}/{fit_end}", flush=True)
    mu = s / fit_end
    sd = np.sqrt(np.maximum(ss / fit_end - mu ** 2, 0.0)) + 1e-6
    for a in range(0, fit_end, 400_000):
        b = min(a + 400_000, fit_end)
        X[a:b] = ((X[a:b].astype(np.float64) - mu) / sd).astype(np.float32)
    return X, y, mu.astype(np.float32), sd.astype(np.float32)


def load_valid(data, fit_end, crosses, mu, sd, chunk=300_000):
    """Load valid rows [fit_end, TOTAL) in chunks, standardised."""
    n_val = TOTAL_ROWS - fit_end
    X = None
    y = np.empty(n_val, dtype=np.float32)
    pos = 0
    while pos < n_val:
        n = min(chunk, n_val - pos)
        Xc, yc = load_smoke_frame(data, n, crosses=crosses,
                                  offset=fit_end + pos)
        if X is None:
            X = np.empty((n_val, Xc.shape[1]), dtype=np.float32)
        X[pos:pos + n] = ((np.asarray(Xc, dtype=np.float64) - mu) / sd
                          ).astype(np.float32)
        y[pos:pos + n] = np.asarray(yc, dtype=np.float32)
        pos += n
        print(f"[valid] loaded {pos}/{n_val}", flush=True)
    return X, y


def predict(model, X, bs=8192):
    model.eval()
    with torch.no_grad():
        pv = torch.cat([model(torch.as_tensor(X[i:i + bs]))
                        for i in range(0, len(X), bs)])
    return torch.sigmoid(pv).numpy().astype(np.float32)


def run(args) -> dict:
    torch.manual_seed(args.seed)
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    rng = np.random.default_rng(args.seed)
    t_start = time.time()
    fit_end = FOLDS[args.fold]
    crosses = not args.no_crosses
    x_fit, y_fit, mu, sd = load_fit(args.data, fit_end, crosses)
    x_val, y_val = load_valid(args.data, fit_end, crosses, mu, sd)
    n_fit = len(x_fit)
    print(f"[{args.tag}] fold {args.fold} fit {n_fit} val {len(x_val)} "
          f"pos {y_fit.mean():.4f} mode={args.mode} hidden={args.hidden} "
          f"dropout={args.dropout} lr={args.lr} epochs={args.epochs} "
          f"seed={args.seed} crosses={crosses}", flush=True)
    model = DCNv2(in_dim=x_fit.shape[1], cross_layers=args.cross_layers,
                  cross_rank=args.cross_rank, hidden=args.hidden,
                  dropout=args.dropout, mode=args.mode)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    fixed = args.take_epoch >= 0
    n_epochs = (args.take_epoch + 1) if fixed else args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
    best_auc, best_epoch, best_preds, hist = -1.0, -1, None, []
    fixed_preds, fixed_auc = None, None
    for ep in range(n_epochs):
        t0 = time.time()
        model.train()
        perm = rng.permutation(n_fit)
        losses = []
        for i in range(0, n_fit, args.batch):
            idx = perm[i:i + args.batch]
            xb = torch.as_tensor(x_fit[idx]); yb = torch.as_tensor(y_fit[idx])
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        sched.step()
        preds = predict(model, x_val)
        auc = float(roc_auc_score(y_val, preds))
        hist.append(round(auc, 4))
        if auc > best_auc:
            best_auc, best_epoch, best_preds = auc, ep, preds
        if fixed and ep == args.take_epoch:
            fixed_preds, fixed_auc = preds, auc
        print(f"[{args.tag}] epoch {ep}: BCE {np.mean(losses):.4f} "
              f"val AUC {auc:.4f} ({time.time()-t0:.0f}s)", flush=True)
    os.makedirs("preds", exist_ok=True); os.makedirs("ckpts", exist_ok=True)
    out = f"preds/dcn_{args.fold}_{args.tag}.npy"
    if fixed:
        np.save(out, fixed_preds)
        save_auc, save_epoch = fixed_auc, args.take_epoch
    else:
        np.save(out, best_preds)
        save_auc, save_epoch = best_auc, best_epoch
    ypath = f"preds/y_{args.fold}.npy"
    if not os.path.exists(ypath):
        np.save(ypath, y_val)
    rec = {"tag": args.tag, "fold": args.fold, "fit_end": fit_end,
           "mode": args.mode, "hidden": args.hidden, "dropout": args.dropout,
           "lr": args.lr, "epochs": n_epochs, "batch": args.batch,
           "seed": args.seed, "crosses": crosses,
           "cross_layers": args.cross_layers, "cross_rank": args.cross_rank,
           "in_dim": int(x_fit.shape[1]), "val_auc_hist": hist,
           "epoch_protocol": "fixed" if fixed else "oracle",
           "best_epoch": save_epoch, "solo_auc": round(save_auc, 5),
           "oracle_epoch": best_epoch, "oracle_auc": round(best_auc, 5),
           "preds_file": out, "elapsed_s": round(time.time() - t_start, 1)}
    with open("results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[{args.tag}] {'FIXED' if fixed else 'BEST'} fold {args.fold} "
          f"AUC {save_auc:.5f} epoch {save_epoch} | oracle {best_auc:.5f} "
          f"epoch {best_epoch} | hist {hist}", flush=True)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--fold", required=True, choices=list(FOLDS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="deep-only",
                    choices=["parallel", "stacked", "cross-only", "deep-only"])
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--take-epoch", type=int, default=-1,
                    help="fixed-epoch protocol: train exactly this many "
                         "epochs (index+1) and save THAT epoch's preds, "
                         "no selection on the valid rows. -1 = oracle "
                         "(best epoch on valid, the pre-2026-11-24-13:40 "
                         "default; inflates the solo by ~+0.0002)")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--no-crosses", action="store_true")
    ap.add_argument("--cross-layers", type=int, default=2)
    ap.add_argument("--cross-rank", type=int, default=16)
    run(ap.parse_args())
