"""Iterative CPU training driver for the retrieval path.

Each run is one logged iteration: config -> per-epoch val AUC -> best
checkpoint + a JSON line in results.jsonl (the iteration ledger).
Design rules for this path: CPU only, bank = fit window only, all
statistics from the fit window, seeds fixed.

Usage:
  python train.py --tag it1 --rows 60000 --bank 24000 --k 50 \
      --epochs 6 --queries-per-epoch 24000 [--warm-mlp] [--raw-emb] \
      [--id-emb] [--tabr]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from retrieval_model import RetrievalModel, build_bank, predict
from smoke import load_smoke_frame


def load_ids(data: str, rows: int, n_fit: int):
    """Author (feature23) + item (feature18) codes. Vocabularies are
    built from the FIT window only; unseen values map to code 0."""
    import polars as pl
    df = (pl.scan_parquet(data).select(["feature23", "feature18"])
          .limit(rows).collect())
    cols = []
    vocabs = []
    for name in ("feature23", "feature18"):
        vals = df[name].cast(pl.Utf8).to_list()
        vocab = {v: i + 1 for i, v in enumerate(dict.fromkeys(vals[:n_fit]))}
        cols.append(np.array([vocab.get(v, 0) for v in vals],
                             dtype=np.int64))
        vocabs.append(len(vocab) + 1)
    return np.stack(cols, axis=1), vocabs


def compute_knn_feat(x_fit, y_fit, x_val, top_n: int = 40, k: int = 500,
                     chunk: int = 128):
    """kNN target-mean feature (Home Credit copy, it9).

    Space: top-`top_n` features by |Pearson corr| with the label,
    computed on the FIT window only (inputs already standardised with
    fit-window stats). Fit rows: leave-one-out mean label of the k
    nearest OTHER fit rows. Val rows: mean label of the k nearest fit
    rows. Fit-window only everywhere; row-independent at predict time.
    Returns (fit_feat, val_feat) as float32 columns in [0, 1].
    """
    # Disk cache: the full compute takes ~144s and detached runs kept
    # being killed mid-compute (it9 deaths x4, log stopping partway with
    # no traceback, while a foreground run completes cleanly). Cache by
    # exact shape/k/top_n so a relaunch skips the vulnerable phase.
    # Cache key assumes the same upstream view (rows/crosses/drop-ids);
    # it is only written/loaded inside this path's own workdir.
    import os
    cache = (f"ckpts/knnfeat_cache_{len(x_fit)}_{len(x_val)}_{k}_"
             f"{top_n}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        if z["kf"].shape == (len(x_fit),) and z["kv"].shape == (len(x_val),):
            print(f"  knn-feat: loaded cache {cache}", flush=True)
            return z["kf"].astype(np.float32), z["kv"].astype(np.float32)
    corr = np.array([abs(np.corrcoef(x_fit[:, j], y_fit)[0, 1])
                     if x_fit[:, j].std() > 0 else 0.0
                     for j in range(x_fit.shape[1])])
    top = np.argsort(-corr)[:min(top_n, x_fit.shape[1])]
    F = x_fit[:, top].astype(np.float32)
    V = x_val[:, top].astype(np.float32)
    f_sq = (F * F).sum(axis=1)

    def knn_mean(Q, Q_sq, loo_offset: int):
        out = np.empty(len(Q), dtype=np.float32)
        kk = min(k + loo_offset, len(F))
        for ci, i in enumerate(range(0, len(Q), chunk)):
            if ci % 40 == 0:
                print(f"  knn-feat progress: rows {i}/{len(Q)} "
                      f"(loo={loo_offset})", flush=True)
            qb = Q[i:i + chunk]
            d2 = (Q_sq[i:i + chunk, None] + f_sq[None, :]
                  - 2.0 * (qb @ F.T))
            idx = np.argpartition(d2, kk - 1, axis=1)[:, :kk]
            if loo_offset:
                # drop the query row itself (distance ~0, same index)
                keep = idx != np.arange(i, i + len(qb))[:, None]
                idx = np.where(keep, idx, -1)
                vals = np.where(idx >= 0, y_fit[np.clip(idx, 0, None)], 0.0)
                cnt = (idx >= 0).sum(axis=1)
                out[i:i + len(qb)] = (vals.sum(axis=1)
                                      / np.maximum(cnt, 1)).astype(np.float32)
            else:
                out[i:i + len(qb)] = y_fit[idx].mean(axis=1).astype(np.float32)
            del d2, idx
        return out

    fit_feat = knn_mean(F, f_sq, loo_offset=1)
    v_sq = (V * V).sum(axis=1)
    val_feat = knn_mean(V, v_sq, loo_offset=0)
    try:
        os.makedirs("ckpts", exist_ok=True)
        np.savez_compressed(cache, kf=fit_feat, kv=val_feat)
    except Exception:
        pass
    return fit_feat, val_feat


def compute_ple_bins(x_fit, x_val, n_bins: int = 16):
    """Quantile bins per numeric feature from the FIT window only.
    Returns (bins_fit, bins_val) int64 in [0, n_bins)."""
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    edges = np.quantile(x_fit, qs, axis=0)  # (n_bins-1, d)
    def to_bins(x):
        # searchsorted per column via broadcasting on sorted edges
        b = np.empty(x.shape, dtype=np.int64)
        for j in range(x.shape[1]):
            b[:, j] = np.searchsorted(edges[:, j], x[:, j], side="right")
        return np.clip(b, 0, n_bins - 1)
    return to_bins(x_fit), to_bins(x_val)


def warm_start(model: RetrievalModel, x_fit, y_fit, x_val, y_val,
               epochs: int, lr: float, rng, bpr_w: float = 0.3,
               ids_fit=None, ids_val=None, ple_fit=None, ple_val=None):
    """Supervised pretraining of the encoder: attach a temporary linear
    head on the (unnormalised) penultimate representation and train the
    encoder as a plain MLP classifier (BCE + BPR pair loss). The
    retrieval stage then starts from a metric space where neighbours
    are already label-coherent, instead of random. Returns warm val AUC
    of the MLP itself (a reference number for the leg)."""
    import torch.nn as nn
    import torch.nn.functional as F

    class WarmMLP(nn.Module):
        def __init__(self, model: RetrievalModel, emb_dim: int):
            super().__init__()
            self.model = model
            self.head = nn.Linear(emb_dim, 1)

        def forward(self, xb, ib=None, pb=None):
            z = self.model.rep(xb, ib, pb)  # pre-normalisation representation
            return self.head(z).squeeze(-1), z

    wm = WarmMLP(model, model.encoder.net[-1].out_features)
    params = list(model.encoder.parameters()) + list(wm.head.parameters())
    if len(model.id_embs):
        params += list(model.id_embs.parameters())
    if model.ple_emb is not None:
        params += list(model.ple_emb.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    n = len(x_fit)
    for ep in range(epochs):
        wm.train()
        perm = rng.permutation(n)
        for i in range(0, n, 512):
            idx = perm[i:i + 512]
            xb = torch.as_tensor(x_fit[idx])
            yb = torch.as_tensor(y_fit[idx])
            ib = None if ids_fit is None else torch.as_tensor(ids_fit[idx])
            pb = None if ple_fit is None else torch.as_tensor(ple_fit[idx])
            logit, _ = wm(xb, ib, pb)
            loss = F.binary_cross_entropy_with_logits(logit, yb)
            if bpr_w > 0:
                pos, neg = logit[yb > 0.5], logit[yb < 0.5]
                if len(pos) and len(neg):
                    m = min(len(pos), len(neg))
                    loss = loss + bpr_w * F.softplus(
                        -(pos[:m] - neg[:m])).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"warm epoch {ep + 1}/{epochs} done", flush=True)
    wm.eval()
    with torch.no_grad():
        pv = torch.cat([wm(torch.as_tensor(x_val[i:i + 8192]),
                           None if ids_val is None else torch.as_tensor(
                               ids_val[i:i + 8192]),
                           None if ple_val is None else torch.as_tensor(
                               ple_val[i:i + 8192]))[0]
                        for i in range(0, len(x_val), 8192)]).numpy()
    from sklearn.metrics import roc_auc_score as _auc
    return float(_auc(y_val, pv))


def run(args) -> dict:
    torch.manual_seed(args.seed)
    import os
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    rng = np.random.default_rng(args.seed)

    x, y = load_smoke_frame(args.data, args.rows, crosses=args.crosses,
                            drop_ids=args.drop_id_numerics,
                            offset=args.row_offset)
    n_fit = int(0.8 * len(x))
    x_fit, y_fit = x[:n_fit], y[:n_fit]
    x_val, y_val = x[n_fit:], y[n_fit:]
    mu, sd = x_fit.mean(0), x_fit.std(0) + 1e-6
    x_fit = ((x_fit - mu) / sd).astype(np.float32)
    x_val = ((x_val - mu) / sd).astype(np.float32)

    if args.knn_feat:
        kf_fit, kf_val = compute_knn_feat(x_fit, y_fit, x_val)
        kmu, ksd = float(kf_fit.mean()), float(kf_fit.std()) + 1e-6
        x_fit = np.concatenate(
            [x_fit, ((kf_fit - kmu) / ksd)[:, None].astype(np.float32)],
            axis=1)
        x_val = np.concatenate(
            [x_val, ((kf_val - kmu) / ksd)[:, None].astype(np.float32)],
            axis=1)
        print(f"[{args.tag}] knn-feat appended (k=500, top-40 space); "
              f"fit mean {kmu:.4f}", flush=True)

    ple_fit = ple_val = None
    if getattr(args, "ple_enc", False):
        ple_fit, ple_val = compute_ple_bins(x_fit, x_val,
                                            n_bins=args.ple_bins)
        print(f"[{args.tag}] ple-enc: {args.ple_bins} quantile bins x "
              f"{x_fit.shape[1]} numerics (fit-window edges), shared "
              f"emb dim {args.ple_dim}, mean-pooled", flush=True)

    ids = ids_fit = ids_val = None
    id_tables = None
    if args.id_emb:
        ids, vocabs = load_ids(args.data, args.rows, n_fit)
        ids_fit, ids_val = ids[:n_fit], ids[n_fit:]
        id_tables = [(vocabs[0], 16), (vocabs[1], 16)]
    model = RetrievalModel(in_dim=x_fit.shape[1], emb_dim=args.emb_dim,
                           hidden=getattr(args, "hidden", 256),
                           k=args.k, tabr_refine=args.tabr, mode=args.mode,
                           id_tables=id_tables,
                           ple_bins=(args.ple_bins if getattr(args, "ple_enc", False) else 0),
                           ple_dim=args.ple_dim)
    with torch.no_grad():
        model.log_temp.fill_(float(np.log(args.tau_init)))
    warm_auc = None
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from))
        print(f"[{args.tag}] initialised from {args.init_from} "
              f"(warm stage skipped)", flush=True)
    elif args.warm_epochs > 0:
        warm_auc = warm_start(model, x_fit, y_fit, x_val, y_val,
                              args.warm_epochs, args.lr, rng,
                              ids_fit=ids_fit, ids_val=ids_val,
                              ple_fit=ple_fit, ple_val=ple_val)
        print(f"[{args.tag}] warm-start MLP val AUC {warm_auc:.4f}",
              flush=True)
        import os
        os.makedirs("ckpts", exist_ok=True)
        torch.save(model.state_dict(), f"ckpts/warm_{args.tag}.pt")
    if args.freeze_encoder and (args.warm_epochs > 0 or args.init_from):
        for p in model.encoder.parameters():
            p.requires_grad_(False)
        print(f"[{args.tag}] encoder frozen after warm start "
              f"(head-only retrieval training)", flush=True)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs)
    bank_rows = rng.choice(n_fit, size=min(args.bank, n_fit),
                           replace=False)
    bank_pos = {int(r): i for i, r in enumerate(bank_rows)}

    best_auc, best_state, best_preds = -1.0, None, None
    hist = []
    bank_ids = None if ids_fit is None else ids_fit[bank_rows]
    bank_ple = None if ple_fit is None else ple_fit[bank_rows]
    for ep in range(args.epochs):
        t0 = time.time()
        bank = build_bank(model, x_fit[bank_rows], y_fit[bank_rows],
                          ids=bank_ids, ple=bank_ple)
        model.train()
        q = rng.choice(n_fit, size=min(args.queries_per_epoch, n_fit),
                       replace=False)
        losses = []
        for i in range(0, len(q), 512):
            idx = q[i:i + 512]
            xb = torch.as_tensor(x_fit[idx])
            yb = torch.as_tensor(y_fit[idx])
            ib = None if ids_fit is None else torch.as_tensor(ids_fit[idx])
            pb = None if ple_fit is None else torch.as_tensor(ple_fit[idx])
            excl = torch.tensor([bank_pos.get(int(j), -1) for j in idx])
            p = model(xb, bank, exclude_idx=excl,
                      ids=ib, ple=pb).clamp(1e-6, 1 - 1e-6)
            loss = torch.nn.functional.binary_cross_entropy(p, yb)
            if args.bpr > 0:
                lg = torch.log(p / (1 - p))
                pos, neg = lg[yb > 0.5], lg[yb < 0.5]
                if len(pos) and len(neg):
                    m = min(len(pos), len(neg))
                    loss = loss + args.bpr * torch.nn.functional.softplus(
                        -(pos[:m] - neg[:m])).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(float(loss))
        sched.step()
        bank = build_bank(model, x_fit[bank_rows], y_fit[bank_rows],
                          ids=bank_ids, ple=bank_ple)
        val_preds = predict(model, x_val, bank, ids=ids_val, ple=ple_val)
        auc = float(roc_auc_score(y_val, val_preds))
        hist.append(round(auc, 4))
        if auc > best_auc:
            best_auc = auc
            best_preds = val_preds
            best_state = {k2: v.detach().clone()
                          for k2, v in model.state_dict().items()}
        print(f"[{args.tag}] epoch {ep}: BCE {np.mean(losses):.4f} "
              f"val AUC {auc:.4f} ({time.time()-t0:.0f}s)", flush=True)

    if best_state is not None:
        torch.save(best_state, f"ckpts/ckpt_{args.tag}.pt")
    if best_preds is not None:
        import os
        os.makedirs("preds", exist_ok=True)
        np.savez_compressed(f"preds/preds_{args.tag}.npz",
                            preds=best_preds, y=y_val)
    rec = {"tag": args.tag, "rows": args.rows, "bank": int(len(bank_rows)),
           "k": args.k, "epochs": args.epochs, "emb_dim": args.emb_dim,
           "lr": args.lr, "tabr": args.tabr, "mode": args.mode,
           "warm_epochs": args.warm_epochs,
           "warm_mlp_auc": None if warm_auc is None else round(warm_auc, 4),
           "tau_init": args.tau_init, "bpr": args.bpr,
           "id_emb": bool(args.id_emb), "crosses": bool(args.crosses),
           "freeze_encoder": bool(args.freeze_encoder),
           "drop_id_numerics": bool(args.drop_id_numerics),
           "knn_feat": bool(args.knn_feat),
           "ple_enc": bool(getattr(args, "ple_enc", False)),
           "ple_bins": int(args.ple_bins) if getattr(args, "ple_enc", False) else 0,
           "ple_dim": int(args.ple_dim) if getattr(args, "ple_enc", False) else 0,
           "hidden": int(getattr(args, "hidden", 256)),
           "val_auc_hist": hist, "best_val_auc": round(best_auc, 4)}
    with open("results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[{args.tag}] BEST val AUC {best_auc:.4f} | hist {hist}",
          flush=True)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../../data/raw/train.parquet")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--rows", type=int, default=60000)
    ap.add_argument("--row-offset", type=int, default=0)
    ap.add_argument("--bank", type=int, default=24000)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--queries-per-epoch", type=int, default=24000)
    ap.add_argument("--emb-dim", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tabr", action="store_true")
    ap.add_argument("--mode", default="nca",
                    choices=["nca", "tabr", "avg"])
    ap.add_argument("--warm-epochs", type=int, default=0)
    ap.add_argument("--id-emb", action="store_true")
    ap.add_argument("--crosses", action="store_true")
    ap.add_argument("--freeze-encoder", action="store_true")
    ap.add_argument("--drop-id-numerics", action="store_true")
    ap.add_argument("--knn-feat", action="store_true")
    ap.add_argument("--ple-enc", action="store_true")
    ap.add_argument("--ple-bins", type=int, default=16)
    ap.add_argument("--ple-dim", type=int, default=8)
    ap.add_argument("--init-from", default=None)
    ap.add_argument("--tau-init", type=float, default=1.0)
    ap.add_argument("--bpr", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    run(ap.parse_args())
