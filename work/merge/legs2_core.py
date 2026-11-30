"""merge-2 legs: DCN-v2 and TabR ported onto the merge fold contract, on the SAME prepared arrays as TabM / transformer.

Inputs: tf_data._prepare output cached on the merge volume (/vol/tf/prep/<part>_<F>_15ea1dd4d7): the exact rows, labels,
fold split and fit-window statistics the TabM c5 and transformer legs use. From it each row gets
  * the ~800 numeric + engineered columns (raw numerics, 49 user x video dot/cos/latent crosses, norms, rates, lags),
    mapped through the fold's fit-window quantile edges (32 bins) to a uniform score, centred and scaled to unit variance
    (NaN -> 0), plus a missing flag for every column with > 1 % NaN in the fit window.
  Muse's sandbox surface was standardised numerics + embedding geometry + crosses; the columns here are a superset of
  it and the scaling is quantile instead of z-score (heavy-tailed counters). No raw embedding dims, no categoricals,
  no IDs, no request_id: same as both Muse recipes.

Models (recipes copied from the Muse paths, not re-tuned):
  dcn   work/blend/train_fold.py champion (it6): DCN-v2 deep-only, hidden 128, dropout 0.1, Adam lr 1e-3, cosine over
        6 epochs, batch 1024. Muse's fixed epoch = index 5 (the 6th).
  tabr  work/retrieval champion (it22 warm0): RetrievalModel(mode="tabr", emb 64, hidden 256, k 50), AdamW lr 1e-3
        wd 1e-4, cosine over 6 epochs, batch 512, BCE + 0.3 BPR, no warm start; bank = a random half of the fit rows
        (fit-window only, frozen per epoch, rebuilt each epoch), queries = every fit row once per epoch.
Every epoch's validation predictions and weights are saved; the epoch used for the leg is chosen once per leg, the
same for every fold (no per-fold oracle).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- inputs
def quantile_inputs(X, edges, miss_idx, dev, chunk=100_000):
    """X: (n, d) float32 raw values (NaN allowed); edges: (d, B+1) fit-window quantile edges (non-decreasing).
    Returns a float32 device tensor (n, d + len(miss_idx)): (cdf - 0.5) * sqrt(12), NaN -> 0, then missing flags."""
    n, d = X.shape
    E = torch.as_tensor(np.ascontiguousarray(edges), dtype=torch.float32, device=dev)          # (d, B+1)
    B = E.shape[1] - 1
    mi = torch.as_tensor(np.asarray(miss_idx, dtype=np.int64), device=dev)
    out = torch.empty((n, d + len(mi)), dtype=torch.float32, device=dev)
    for s in range(0, n, chunk):
        x = torch.as_tensor(np.asarray(X[s:s + chunk], dtype=np.float32), device=dev)
        nan = torch.isnan(x)
        xt = torch.where(nan, torch.zeros_like(x), x).T.contiguous()                             # (d, c)
        idx = torch.searchsorted(E, xt, right=True)                                              # 0..B+1
        i = (idx - 1).clamp(0, B - 1)
        lo, hi = E.gather(1, i), E.gather(1, i + 1)
        w = hi - lo
        frac = torch.where(w > 0, (xt - lo) / torch.where(w > 0, w, torch.ones_like(w)), torch.zeros_like(w))
        t = ((i.float() + frac.clamp(0, 1)) / B).clamp(0, 1)
        z = ((t - 0.5) * 3.4641016).T
        z = torch.where(nan, torch.zeros_like(z), z)
        out[s:s + len(x), :d] = z
        if len(mi):
            out[s:s + len(x), d:] = nan[:, mi].float()
    return out


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


# ----------------------------------------------------------------------------- DCN (verbatim from work/blend/train_fold.py)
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
        h = xl @ self.V.T @ self.U.T if self.rank else xl @ self.W.T
        return x0 * (h + self.b) + xl


class DCNv2(nn.Module):
    def __init__(self, in_dim, cross_layers=2, cross_rank=16, hidden=128, dropout=0.1, mode="deep-only"):
        super().__init__()
        self.mode = mode
        self.cross = nn.ModuleList([CrossLayer(in_dim, cross_rank) for _ in range(cross_layers)])
        self.deep = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout))
        head_in = in_dim if mode == "cross-only" else hidden if mode in ("deep-only", "stacked") else in_dim + hidden
        self.head = nn.Linear(head_in, 1)

    def forward(self, x):
        if self.mode == "deep-only":
            return self.head(self.deep(x)).squeeze(-1)
        xl = x
        for layer in self.cross:
            xl = layer(x, xl)
        if self.mode == "cross-only":
            return self.head(xl).squeeze(-1)
        if self.mode == "stacked":
            return self.head(self.deep(xl)).squeeze(-1)
        return self.head(torch.cat([xl, self.deep(x)], dim=1)).squeeze(-1)


# ----------------------------------------------------------------------------- TabR bank on the GPU
class DevBank:
    """Frozen bank of fit-row embeddings + labels on the training device (retrieval_model.Bank keeps them on the CPU).
    topk = exact nearest neighbours by squared distance of L2-normalised embeddings, scanned in large slices."""

    def __init__(self, z, y):
        self.z, self.y = z.detach(), y.detach().float()

    def __len__(self):
        return self.z.shape[0]

    @torch.no_grad()
    def topk(self, zq, k, slice_rows=131_072):
        kk = min(k, len(self)); bd = bi = None
        for s in range(0, len(self), slice_rows):
            d2 = (2.0 - 2.0 * (zq @ self.z[s:s + slice_rows].T)).clamp_min(0.0)
            d, i = torch.topk(d2, k=min(kk, d2.shape[1]), largest=False)
            i = i + s
            if bd is None:
                bd, bi = d, i
            else:
                bd, bi = torch.cat([bd, d], 1), torch.cat([bi, i], 1)
                bd, o = torch.topk(bd, k=kk, largest=False); bi = bi.gather(1, o)
        return bi


@torch.no_grad()
def build_bank(model, Xb, yb, chunk=16_384):
    model.eval()
    z = torch.cat([model.encode(Xb[s:s + chunk]) for s in range(0, len(Xb), chunk)])
    model.train()
    return DevBank(z, yb)


@torch.no_grad()
def predict_tabr(model, X, idx, bank, chunk=4096):
    model.eval()
    out = [model(X[idx[s:s + chunk]], bank).float() for s in range(0, len(idx), chunk)]
    model.train()
    return torch.cat(out).cpu().numpy()


@torch.no_grad()
def predict_dcn(model, X, idx, chunk=65_536):
    model.eval()
    out = [torch.sigmoid(model(X[idx[s:s + chunk]])).float() for s in range(0, len(idx), chunk)]
    model.train()
    return torch.cat(out).cpu().numpy()


# ----------------------------------------------------------------------------- one seed, all epochs, resumable
def run_seed(leg, cfg, X, y, fit, va, seed, dev, log, ckpt_load, ckpt_save, on_epoch):
    """Train `leg` on rows `fit`; after every epoch score rows `va` (if any) and call on_epoch(ep, preds, state_dict).
    X, y: device tensors over all rows; fit, va: device index tensors. Resumes from ckpt_load() (per-epoch state)."""
    from retrieval_model import RetrievalModel
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    n_fit = len(fit); E = cfg["epochs"]
    if leg == "dcn":
        model = DCNv2(X.shape[1], cfg["cross_layers"], cfg["cross_rank"], cfg["hidden"], cfg["dropout"], cfg["mode"]).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    else:
        model = RetrievalModel(in_dim=X.shape[1], emb_dim=cfg["emb_dim"], hidden=cfg["hidden"], k=cfg["k"],
                               dropout=cfg["dropout"], mode="tabr").to(dev)
        with torch.no_grad():
            model.log_temp.fill_(float(np.log(cfg["tau_init"])))
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=E)
    start = 0; hist = []
    if leg == "tabr":   # bank rows: a random half of the fit rows, fixed for the whole run (Muse: bank = n_fit / 2)
        g0 = torch.Generator(device="cpu"); g0.manual_seed(10_000 + seed)
        bank_rows = fit.cpu()[torch.randperm(n_fit, generator=g0)[: int(cfg["bank_frac"] * n_fit)]].to(dev)
    st = ckpt_load()
    if st is not None:
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        gen.set_state(st["gen"].cpu()); start = st["epoch"] + 1; hist = st["hist"]
        torch.set_rng_state(st["rng"].cpu())                       # dropout draws come from the global generators
        if dev == "cuda":
            torch.cuda.set_rng_state(st["cuda_rng"].cpu())
        log(f"{leg} seed {seed}: resumed after epoch {st['epoch']}")
    bs = cfg["batch"]
    for ep in range(start, E):
        model.train(); perm = fit[torch.randperm(n_fit, generator=gen, device=dev)]; losses = []
        if leg == "tabr":
            bank = build_bank(model, X[bank_rows], y[bank_rows])
        for s in range(0, n_fit, bs):
            b = perm[s:s + bs]; xb, yb = X[b], y[b]
            if leg == "dcn":
                loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            else:
                p = model(xb, bank).clamp(1e-6, 1 - 1e-6)
                loss = F.binary_cross_entropy(p, yb)
                if cfg["bpr"] > 0:
                    lg = torch.log(p / (1 - p)); pos, neg = lg[yb > 0.5], lg[yb < 0.5]
                    m = min(len(pos), len(neg))
                    if m:
                        loss = loss + cfg["bpr"] * F.softplus(-(pos[:m] - neg[:m])).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(loss.detach())
        sched.step()
        pv = None
        if len(va):
            if leg == "dcn":
                pv = predict_dcn(model, X, va)
            else:
                bank = build_bank(model, X[bank_rows], y[bank_rows]); pv = predict_tabr(model, X, va, bank)
        a = auc(y[va].cpu().numpy(), pv) if pv is not None else None
        hist.append(dict(epoch=ep, loss=float(torch.stack(losses).mean()), auc=a))
        log(f"{leg} seed {seed} epoch {ep}: loss {hist[-1]['loss']:.4f} auc {a}")
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        extra = {"bank_rows": bank_rows.cpu()} if leg == "tabr" else {}
        on_epoch(ep, pv, sd, extra)
        ckpt_save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                       gen=gen.get_state(), rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state() if dev == "cuda" else None, epoch=ep, hist=hist))
    return hist


DCN_CFG = dict(epochs=6, batch=1024, lr=1e-3, hidden=128, dropout=0.1, mode="deep-only", cross_layers=2, cross_rank=16)
TABR_CFG = dict(epochs=6, batch=512, lr=1e-3, emb_dim=64, hidden=256, k=50, dropout=0.1, tau_init=1.0, bpr=0.3,
                bank_frac=0.5)
