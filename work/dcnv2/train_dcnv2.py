"""DCN-v2 training driver for the ShareChat RecSys DCN-v2 path (phase 2).

Architecture (README spec):
  - Input: smoke.load_smoke_frame (scalar numerics + per-pair embedding
    geometry; crosses=True appends 49 off-diagonal dot+cos crosses).
  - Standardise with fit-window statistics only.
  - Cross network: L layers, x_{l+1} = x0 * (W_l x_l + b_l) + x_l,
    low-rank W_l = U_l @ V_l (rank r; r<=0 or r>=d means full-rank).
  - Deep tower (parallel, default): MLP hidden --hidden, dropout.
  - Head: concat [cross_out, deep_out] -> linear -> logit.
    Modes: parallel (default), stacked (deep on cross_out), cross-only,
    deep-only (ablations).
  - BCE loss, Adam lr 1e-3, cosine schedule, batch 1024, epochs 6,
    best-epoch checkpoint to ckpts/, val preds to preds/, one JSON line
    per run appended to results.jsonl.
  - Sandbox: first N rows in time order, fit first 80%, val last 20%.
"""
from __future__ import annotations
import argparse, json, os, sys, time, types
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

# smoke.py imports retrieval_model at top level (only used in its own
# main()); that module lives in the retrieval path, not here. Stub it
# so load_smoke_frame can be imported cleanly.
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
        deep_in = in_dim
        self.deep = nn.Sequential(
            nn.Linear(deep_in, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
        )
        if mode == "cross-only":
            head_in = in_dim
        elif mode == "deep-only":
            head_in = hidden
        elif mode == "stacked":
            head_in = hidden
        else:  # parallel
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


def run(args) -> dict:
    torch.manual_seed(args.seed)
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    rng = np.random.default_rng(args.seed)
    t_start = time.time()
    x, y = load_smoke_frame(args.data, args.rows, crosses=args.crosses)
    n_fit = int(0.8 * len(x))
    x_fit, y_fit = x[:n_fit], y[:n_fit]
    x_val, y_val = x[n_fit:], y[n_fit:]
    mu, sd = x_fit.mean(0), x_fit.std(0) + 1e-6
    x_fit = ((x_fit - mu) / sd).astype(np.float32)
    x_val = ((x_val - mu) / sd).astype(np.float32)
    print(f"[{args.tag}] loaded {x.shape} fit {len(x_fit)} val {len(x_val)} "
          f"pos {y.mean():.4f} mode={args.mode} cross_layers={args.cross_layers} "
          f"cross_rank={args.cross_rank} hidden={args.hidden} dropout={args.dropout}",
          flush=True)
    model = DCNv2(in_dim=x.shape[1], cross_layers=args.cross_layers,
                  cross_rank=args.cross_rank, hidden=args.hidden,
                  dropout=args.dropout, mode=args.mode)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best_auc, best_state, best_preds, hist = -1.0, None, None, []
    for ep in range(args.epochs):
        t0 = time.time()
        model.train()
        perm = rng.permutation(n_fit)
        losses = []
        for i in range(0, n_fit, args.batch):
            idx = perm[i:i + args.batch]
            xb = torch.as_tensor(x_fit[idx]); yb = torch.as_tensor(y_fit[idx])
            logit = model(xb)
            loss = F.binary_cross_entropy_with_logits(logit, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = torch.cat([model(torch.as_tensor(x_val[i:i+8192]))
                            for i in range(0, len(x_val), 8192)])
            preds = torch.sigmoid(pv).numpy()
        auc = float(roc_auc_score(y_val, preds))
        hist.append(round(auc, 4))
        if auc > best_auc:
            best_auc, best_preds = auc, preds
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"[{args.tag}] epoch {ep}: BCE {np.mean(losses):.4f} val AUC {auc:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    os.makedirs("ckpts", exist_ok=True); os.makedirs("preds", exist_ok=True)
    if best_state is not None:
        torch.save(best_state, f"ckpts/ckpt_{args.tag}.pt")
    if best_preds is not None:
        np.savez_compressed(f"preds/preds_{args.tag}.npz", preds=best_preds, y=y_val)
    rec = {"tag": args.tag, "rows": args.rows, "crosses": bool(args.crosses),
           "cross_layers": args.cross_layers, "cross_rank": args.cross_rank,
           "hidden": args.hidden, "dropout": args.dropout, "lr": args.lr,
           "epochs": args.epochs, "batch": args.batch, "seed": args.seed,
           "mode": args.mode, "in_dim": int(x.shape[1]),
           "val_auc_hist": hist, "best_val_auc": round(best_auc, 4),
           "elapsed_s": round(time.time() - t_start, 1)}
    with open("results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[{args.tag}] BEST val AUC {best_auc:.4f} | hist {hist}", flush=True)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--rows", type=int, default=60000)
    ap.add_argument("--crosses", action="store_true")
    ap.add_argument("--cross-layers", type=int, default=3)
    ap.add_argument("--cross-rank", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="parallel",
                    choices=["parallel", "stacked", "cross-only", "deep-only"])
    run(ap.parse_args())
