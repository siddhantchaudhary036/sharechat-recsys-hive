"""TabR local sandbox (CPU). One file: inputs, two architectures, training loop, CLI.

Baseline arm "base" = the merge-2 TabR leg (work/merge/legs2_core.py TABR_CFG + retrieval_model.RetrievalModel
mode="tabr") re-implemented here so every improvement is a config flag:
  enc        "quantile" (fixed (cdf-0.5)*sqrt(12) map, legs2 quantile_inputs) | "ple" (TabM's learned piecewise-linear
             numeric embeddings on the same fit-window quantile edges, nn-pipeline PLE)
  arch       "muse" (MLP encoder -> L2-normalised emb; MHA over neighbour emb + label emb; MLP head)
             | "paper" (TabR, Gorishniy et al. 2023: d_main encoder, W_K keys, softmax(-||k-k_i||^2),
               value = W_Y(y_i) + T(k - k_i), residual context, predictor block, LN-ReLU-Linear head)
  self_excl  drop the query row from its own neighbour list during training (paper does this)
  bank_frac  fraction of fit rows in the candidate bank (merge-2 used 0.5; paper uses all)
  refresh    re-embed the bank every `refresh` optimizer steps (0 = once per epoch, as merge-2)

COMPLIANCE: the bank holds fit-window (train) rows only, frozen at prediction time; a validation/test row's
prediction is a pure function of (its own row, frozen bank) - no other eval rows, no batch/slate context, no
request_id (never loaded). `--check` runs the batch-independence test from retrieval_model.py's contract.
"""
import argparse, hashlib, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PREP = os.path.join(ROOT, "out", "tabr", "prep")
PRED = os.path.join(ROOT, "out", "tabr", "preds")
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

BASE = dict(enc="quantile", arch="muse", self_excl=False, bank_frac=0.5, refresh=0,
            cand_frac=1.0, eval_eps=(),
            epochs=6, batch=512, lr=1e-3, wd=1e-4, bpr=0.3, dropout=0.1,
            k=50, emb_dim=64, hidden=256,                      # muse arch
            d_ple=8,                                           # ple enc
            d_main=128, d_block=256, n_enc=0, n_pred=1, ctx_drop=0.0, dropout1=0.0, sched="cos",  # paper arch
            emb=False, cats=False, d_embproj=16, d_cat=8,      # TabM's other inputs (raw embedding vectors, cats)
            rstats=False, causal=False, min_hist=2000)         # retrieval stats into predictor; past-only train ctx


# ----------------------------------------------------------------------------- inputs
def quantile_map(X, edges):
    """(cdf - 0.5) * sqrt(12) on fit-window quantile edges, NaN -> 0 (legs2_core.quantile_inputs, CPU numpy)."""
    B = edges.shape[1] - 1; out = np.empty(X.shape, np.float32)
    for j in range(X.shape[1]):
        x = X[:, j]; e = edges[j]; nan = np.isnan(x)
        i = np.clip(np.searchsorted(e, np.where(nan, 0, x), side="right") - 1, 0, B - 1)
        lo, hi = e[i], e[i + 1]; w = hi - lo
        frac = np.where(w > 0, (np.where(nan, 0, x) - lo) / np.where(w > 0, w, 1), 0)
        z = (np.clip((i + np.clip(frac, 0, 1)) / B, 0, 1) - 0.5) * 3.4641016
        out[:, j] = np.where(nan, 0, z)
    return out


class PLE(nn.Module):
    """nn-pipeline TabM PLE: piecewise-linear bins on fixed quantile edges -> per-feature linear(d) -> ReLU."""
    def __init__(self, edges, d):
        super().__init__()
        e = torch.tensor(edges, dtype=torch.float32)
        self.register_buffer("left", e[:, :-1]); self.register_buffer("width", (e[:, 1:] - e[:, :-1]).clamp_min(1e-6))
        nf, nb = self.left.shape
        self.w = nn.Parameter(torch.randn(nf, nb, d) / math.sqrt(nb)); self.b = nn.Parameter(torch.zeros(nf, d))

    def forward(self, x):
        nanm = torch.isnan(x); x = torch.nan_to_num(x, 0.0)
        z = ((x.unsqueeze(-1) - self.left) / self.width).clamp(0, 1).masked_fill(nanm.unsqueeze(-1), 0.0)
        return torch.relu(torch.einsum("bft,ftd->bfd", z, self.w) + self.b).flatten(1)


class Inputs(nn.Module):
    """Row -> flat input vector. quantile: precomputed map (identity here) + miss flags; ple: learned PLE + flags.
    xr columns: [n_feat raw numerics | 448 z-scored raw embedding dims | 14 emb-null flags | 16 cat indices]
    (the last three blocks exist only when the fold has extras; used only with cfg emb / cats)."""
    def __init__(self, cfg, edges, miss_idx, n_feat, card=None):
        super().__init__()
        self.enc, self.nf = cfg["enc"], n_feat
        self.use_emb, self.use_cats = cfg["emb"], cfg["cats"]
        self.register_buffer("miss", torch.as_tensor(miss_idx, dtype=torch.long))
        if self.enc == "ple":
            self.ple = PLE(edges, cfg["d_ple"]); self.out_dim = n_feat * cfg["d_ple"] + len(miss_idx)
        else:
            self.out_dim = n_feat + len(miss_idx)
        if self.use_emb:                                # nn-pipeline TabM: per-vector projection 32 -> d + ReLU
            de = cfg["d_embproj"]
            self.ew = nn.Parameter(torch.randn(14, 32, de) / math.sqrt(32)); self.eb = nn.Parameter(torch.zeros(14, de))
            self.out_dim += 14 * de + 14
        if self.use_cats:
            self.cemb = nn.ModuleList([nn.Embedding(K, cfg["d_cat"]) for K in card])
            self.out_dim += len(card) * cfg["d_cat"]

    def forward(self, xr, xq):
        """xr: raw (NaN) rows (+ extras), xq: quantile-mapped numerics (same rows)."""
        num = xr[:, :self.nf]
        parts = [self.ple(num) if self.enc == "ple" else xq, torch.isnan(num[:, self.miss]).float()]
        o = self.nf
        if self.use_emb:
            ev = xr[:, o:o + 448].reshape(-1, 14, 32)
            parts += [torch.relu(torch.einsum("bvd,vde->bve", ev, self.ew) + self.eb).flatten(1), xr[:, o + 448:o + 462]]
        if self.use_cats:
            c = xr[:, o + 462:o + 462 + len(self.cemb)].long()
            parts += [e(c[:, i]) for i, e in enumerate(self.cemb)]
        return torch.cat(parts, 1)


# ----------------------------------------------------------------------------- architectures
class MuseTabR(nn.Module):
    """retrieval_model.RetrievalModel(mode="tabr"): returns logits; keys = L2-normalised encoder output."""
    def __init__(self, cfg, inp):
        super().__init__()
        self.inp = inp; h, e, p = cfg["hidden"], cfg["emb_dim"], cfg["dropout"]
        self.net = nn.Sequential(nn.Linear(inp.out_dim, h), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(h, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, e))
        self.log_temp = nn.Parameter(torch.tensor(0.0))     # unused in tabr mode (kept for parity)
        self.label_emb = nn.Embedding(2, e)
        self.attn = nn.MultiheadAttention(e, num_heads=4, batch_first=True)
        self.head = nn.Sequential(nn.Linear(e, h), nn.GELU(), nn.Linear(h, 1))
        self.k = cfg["k"]

    def key(self, xr, xq):
        return F.normalize(self.net(self.inp(xr, xq)), dim=-1)

    def forward(self, xr, xq, bank, excl=None, sub=None, qpos=None):
        zq = self.key(xr, xq)
        idx = bank.topk(zq, self.k, excl, sub)
        neigh = bank.z[idx] + self.label_emb(bank.y[idx].long())
        ctx, _ = self.attn(zq.unsqueeze(1), neigh, neigh)
        return self.head(zq + ctx.squeeze(1)).squeeze(-1)


class NbrDropout(nn.Module):
    """Dropout on (B, m, d) with one mask per (row, feature) shared across the m neighbours: CPU RNG is the
    bottleneck at B*m*d draws (bernoulli_ was 27% of step time), this draws B*d."""
    def __init__(self, p):
        super().__init__(); self.p = p

    def forward(self, x):
        if not self.training or self.p <= 0:
            return x
        keep = (torch.rand(x.shape[0], 1, x.shape[2], device=x.device) > self.p).to(x.dtype) / (1 - self.p)
        return x * keep


class Block(nn.Module):
    def __init__(self, d, db, p, norm=True, p1=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(d) if norm else nn.Identity()
        self.f = nn.Sequential(nn.Linear(d, db), nn.ReLU(), nn.Dropout(p), nn.Linear(db, d), nn.Dropout(p1))

    def forward(self, x):
        return x + self.f(self.norm(x))


class PaperTabR(nn.Module):
    """TabR (Gorishniy et al. 2023, Fig. 1/Eq. 3-5). Encoder E = Linear + n_enc blocks; key k = W_K(LN(x~));
    sim = -||k - k_i||^2 (top `k` candidates); value = W_Y(y_i) + T(k - k_i), T = Linear-ReLU-Drop-Linear(no bias);
    x~ + sum softmax(sim) * value -> n_pred blocks -> LN -> ReLU -> Linear. Bank keys are frozen between refreshes
    (no grad into neighbour keys; the query side and T, W_Y, W_K, predictor all get gradients)."""
    def __init__(self, cfg, inp):
        super().__init__()
        self.inp = inp; d, db, p = cfg["d_main"], cfg["d_block"], cfg["dropout"]
        self.lin = nn.Linear(inp.out_dim, d)
        self.enc = nn.ModuleList([Block(d, db, p, norm=i > 0, p1=cfg["dropout1"]) for i in range(cfg["n_enc"])])
        self.kn = nn.LayerNorm(d) if cfg["n_enc"] > 0 else nn.Identity()
        self.WK = nn.Linear(d, d)
        self.WY = nn.Embedding(2, d); nn.init.uniform_(self.WY.weight, -1.0, 1.0)
        self.T = nn.Sequential(nn.Linear(d, db), nn.ReLU(), NbrDropout(p), nn.Linear(db, d, bias=False))
        self.ctx_drop = nn.Dropout(cfg["ctx_drop"])
        self.pred = nn.ModuleList([Block(d, db, p, p1=cfg["dropout1"]) for _ in range(cfg["n_pred"])])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 1))
        self.k = cfg["k"]
        self.rs = nn.Linear(5, d) if cfg["rstats"] else None

    def encode(self, xr, xq):
        x = self.lin(self.inp(xr, xq))
        for b in self.enc:
            x = b(x)
        return x, self.WK(self.kn(x))

    def key(self, xr, xq):
        return self.encode(xr, xq)[1]

    def forward(self, xr, xq, bank, excl=None, sub=None, qpos=None):
        x, k = self.encode(xr, xq)
        idx = bank.topk(k, self.k, excl, sub, qpos)
        kn = bank.z[idx]                                            # (B, m, d), frozen
        sim = -((k.unsqueeze(1) - kn) ** 2).sum(-1)
        w0 = torch.softmax(sim, dim=1); w = self.ctx_drop(w0)
        yn = bank.y[idx]
        v = self.WY(yn.long()) + self.T(k.unsqueeze(1) - kn)
        x = x + (w.unsqueeze(-1) * v).sum(1)
        if self.rs is not None:                                     # retrieval confidence summary of the context
            ent = -(w0 * torch.log(w0 + 1e-12)).sum(1) / math.log(w0.shape[1])
            st = torch.stack([ent, (w0 * yn).sum(1), yn.mean(1), torch.log1p(-sim.max(1).values),
                              torch.log1p(-sim.mean(1))], 1)
            x = x + self.rs(st)
        for b in self.pred:
            x = b(x)
        return self.out(x).squeeze(-1)


class Bank:
    """Frozen candidate keys + labels. topk by squared L2 distance; `excl` = each query's own bank position (-1 none).
    sub: optional candidate subset (ModernNCA stochastic sampling, training only); returned indices are bank rows.
    f64: search in float64 (used by the batch-independence check: float32 BLAS rounding depends on batch shape)."""
    f64 = False

    def __init__(self, z, y, rows=None, min_hist=0):
        self.z, self.y, self.rows, self.min_hist = z.detach(), y, rows, min_hist
        self.sq = (self.z ** 2).sum(1)

    @torch.no_grad()
    def topk(self, zq, k, excl=None, sub=None, qpos=None):
        Z, sq = (self.z, self.sq) if sub is None else (self.z[sub], self.sq[sub])
        q = zq.detach()
        if self.f64:
            Z, sq, q = Z.double(), sq.double(), q.double()
        d2 = torch.addmm(sq.unsqueeze(0).expand(len(q), -1), q, Z.T, beta=1.0, alpha=-2.0)   # + ||zq||^2 (const/row)
        if excl is not None:
            if sub is not None:
                inv = torch.full((len(self.z),), -1, dtype=torch.long, device=sub.device); inv[sub] = torch.arange(len(sub), device=sub.device)
                excl = torch.where(excl >= 0, inv[excl.clamp_min(0)], excl)
            r = torch.nonzero(excl >= 0).squeeze(1)
            if len(r):
                d2[r, excl[r]] = float("inf")
        if qpos is not None:     # causal training context: a query (with enough history) sees only earlier rows
            br = self.rows if sub is None else self.rows[sub]
            fut = (br.unsqueeze(0) >= qpos.unsqueeze(1)) & (qpos >= self.min_hist).unsqueeze(1)
            d2.masked_fill_(fut, float("inf"))
        idx = torch.topk(d2, k=min(k, d2.shape[1]), largest=False, sorted=False).indices
        return idx if sub is None else sub[idx]


# ----------------------------------------------------------------------------- train / eval
@torch.no_grad()
def embed(model, Xr, Xq, rows, chunk=2048):
    model.eval()
    z = torch.cat([model.key(Xr[rows[s:s + chunk]], Xq[rows[s:s + chunk]]) for s in range(0, len(rows), chunk)])
    model.train()
    return z


@torch.no_grad()
def predict(model, Xr, Xq, rows, bank, chunk=2048):
    model.eval()
    out = torch.cat([model(Xr[rows[s:s + chunk]], Xq[rows[s:s + chunk]], bank) for s in range(0, len(rows), chunk)])
    model.train()
    return torch.sigmoid(out).cpu().numpy()


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def load_fold(fold):
    d = os.path.join(PREP, fold); meta = json.load(open(os.path.join(d, "meta.json")))
    X = np.load(os.path.join(d, "X.npy")); y = np.load(os.path.join(d, "y.npy"))
    edges = np.load(os.path.join(d, "edges.npy")); mi = np.load(os.path.join(d, "miss_idx.npy"))
    qp = os.path.join(d, "Xq.npy")
    if not os.path.exists(qp):
        np.save(qp, quantile_map(X, edges))
    Xq = np.load(qp)
    if os.path.exists(os.path.join(d, "cats.npy")):
        X = np.hstack([X, np.load(os.path.join(d, "emb.npy")), np.load(os.path.join(d, "embnull.npy")),
                       np.load(os.path.join(d, "cats.npy")).astype(np.float32)])
    return meta, torch.from_numpy(X), torch.from_numpy(Xq), torch.from_numpy(y), edges, mi


def run(cfg, fold, seed, log=print):
    meta, Xr, Xq, y, edges, mi = load_fold(fold)
    NF, NV = meta["NF"], meta["NV"]
    torch.manual_seed(seed); np.random.seed(seed)
    inp = Inputs(cfg, edges, mi, Xq.shape[1], meta.get("card"))
    model = (PaperTabR if cfg["arch"] == "paper" else MuseTabR)(cfg, inp)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    E, bs = cfg["epochs"], cfg["batch"]
    steps_ep = math.ceil(NF / bs)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=E) if cfg["sched"] == "cos"
             else torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 1.0))
    g = torch.Generator(); g.manual_seed(10_000 + seed)
    nb = int(round(cfg["bank_frac"] * NF))
    bank_rows = torch.arange(NF) if nb >= NF else torch.sort(torch.randperm(NF, generator=g)[:nb]).values
    pos = torch.full((NF,), -1, dtype=torch.long); pos[bank_rows] = torch.arange(len(bank_rows))
    yb = y[bank_rows]; va = torch.arange(NF, NF + NV); yv = y[NF:].numpy()
    hist = []; t0 = time.time(); pv = None
    for ep in range(E):
        perm = torch.randperm(NF, generator=g); losses = []
        for st in range(steps_ep):
            if st == 0 or (cfg["refresh"] and st % cfg["refresh"] == 0):
                bank = Bank(embed(model, Xr, Xq, bank_rows), yb, bank_rows, cfg["min_hist"])
            b = perm[st * bs:(st + 1) * bs]
            excl = pos[b] if cfg["self_excl"] else None
            sub = (torch.nonzero(torch.rand(len(bank_rows), generator=g) < cfg["cand_frac"]).squeeze(1)
                   if cfg["cand_frac"] < 1 else None)
            lg = model(Xr[b], Xq[b], bank, excl, sub, b if cfg["causal"] else None)
            yy = y[b]
            loss = F.binary_cross_entropy_with_logits(lg, yy)
            if cfg["bpr"] > 0:
                lp, ln = lg[yy > 0.5], lg[yy < 0.5]; m = min(len(lp), len(ln))
                if m:
                    loss = loss + cfg["bpr"] * F.softplus(-(lp[:m] - ln[:m])).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss.detach()))
        sched.step()
        a = None
        if ep in cfg["eval_eps"] or ep == E - 1:
            bank = Bank(embed(model, Xr, Xq, bank_rows), yb)
            pv = predict(model, Xr, Xq, va, bank)
            a = auc(yv, pv)
        hist.append(dict(epoch=ep, loss=float(np.mean(losses)), auc=a, t=round(time.time() - t0)))
        log(f"  {fold} s{seed} ep{ep}: loss {hist[-1]['loss']:.4f} auc {a} ({hist[-1]['t']}s)")
    return hist, pv, model, bank, (Xr, Xq, va)


def check_batch_independence(model, Xr, Xq, rows, bank, n=256):
    Bank.f64 = True; rows = rows[:n]; alone = predict(model, Xr, Xq, rows, bank, chunk=1)
    perm = torch.randperm(n); shuf = np.empty(n); shuf[perm.numpy()] = predict(model, Xr, Xq, rows[perm], bank, chunk=97)
    Bank.f64 = False
    return float(np.abs(alone - shuf).max())


def cfg_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--folds", default="K1,V1,K3,V2")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--set", nargs="*", default=[], help="key=value overrides on BASE (json values)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = dict(BASE)
    for kv in a.set:
        k, v = kv.split("=", 1); assert k in cfg, k
        try:
            cfg[k] = json.loads(v)
            if isinstance(cfg[k], list):
                cfg[k] = tuple(cfg[k])
        except json.JSONDecodeError:
            cfg[k] = v
    h = cfg_hash(cfg); os.makedirs(RES, exist_ok=True); os.makedirs(PRED, exist_ok=True)
    print(f"arm {a.arm} cfg {h}: {json.dumps({k: v for k, v in cfg.items() if v != BASE[k]})}", flush=True)
    for fold in a.folds.split(","):
        for seed in [int(s) for s in a.seeds.split(",")]:
            out = os.path.join(RES, f"{a.arm}__{fold}__s{seed}.json")
            if os.path.exists(out):
                print("  skip (done)", out); continue
            hist, pv, model, bank, (Xr, Xq, va) = run(cfg, fold, seed, log=lambda s: print(s, flush=True))
            pp = os.path.join(PRED, f"{a.arm}__{fold}__s{seed}.npy"); np.save(pp, pv.astype(np.float32))
            res = dict(arm=a.arm, fold=fold, seed=seed, cfg=cfg, cfg_hash=h, hist=hist, last=hist[-1]["auc"],
                       best=max(x["auc"] for x in hist if x["auc"] is not None), pred_sha=hashlib.sha256(pv.astype(np.float32).tobytes()).hexdigest()[:12])
            if a.check:
                res["batch_indep_maxdiff"] = check_batch_independence(model, Xr, Xq, va, bank)
                print("  batch independence max |diff|:", res["batch_indep_maxdiff"])
            json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
