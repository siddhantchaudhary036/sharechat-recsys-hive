"""tabr path, reopened (Siddhant 25 Nov 02:40): the 4 research ideas as flags on the fixed TabR (A3 = Muse arch + PLE +
self-exclusion + all-fit-rows bank, 50% sampled per training batch).

  resid      XGB offset: logit = z_off(row) + f(row, context); neighbour value carries the residual r = y - sigmoid(z_off)
             instead of the label. z_off for fit rows = 5-block OOF XGB, for valid/test rows = XGB fit on all fit rows
             (both trained in-container on the same 795 inputs). Final layer zero-init, so training starts at XGB.
  past_gap   training queries see only bank rows older than t_q - g, g ~ U(0, past_gap) hours (strict past if that
             leaves < min_hist candidates; no mask if the query itself has < min_hist older rows). Eval queries are
             all later than the fit window, so their context is past-only anyway.
  gap_emb    time gap query - neighbour (hours, signed log) embedded into each neighbour's value.
  cf         two extra contexts retrieved in FIXED spaces: user side (7 user vectors) and video side (7 video vectors),
             each PCA-32 on a fit-window sample, L2-normalised; top-cf_k by cosine; MHA from the query key.
  key_feats  the retrieval key uses only the top-K features by in-container XGB gain; a separate body MLP on ALL
             features feeds the head.

Compliance: every bank is fit-window train rows only (labels, OOF residuals, fixed keys, times); the query side uses only
the row's own features, own timestamp and own XGB offset (a train-only model). request_id is never read.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from tabr_local import Inputs


def mlp(din, h, dout, p):
    return nn.Sequential(nn.Linear(din, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h), nn.GELU(), nn.Dropout(p),
                         nn.Linear(h, dout))


class ExtBank:
    """Frozen bank over fit rows (position == row index, rows in time order). Holds learned keys z, labels y, and the
    per-row aux: tms (hours), resid, cf keys. topk masks self (excl), sampled subsets (sub) and the past cut (cut =
    max allowed row index, exclusive, per query)."""
    f64 = False

    def __init__(self, z, y, aux):
        self.z, self.y, self.aux = z.detach(), y, aux
        self.sq = (self.z ** 2).sum(1)

    @torch.no_grad()
    def _topk(self, q, Z, sq, k, excl, sub, cut):
        rows = torch.arange(len(Z), device=Z.device) if sub is None else sub
        Zs, sqs = (Z, sq) if sub is None else (Z[sub], sq[sub])
        if self.f64:
            Zs, sqs, q = Zs.double(), sqs.double(), q.double()
        d2 = torch.addmm(sqs.unsqueeze(0).expand(len(q), -1), q.detach(), Zs.T, beta=1.0, alpha=-2.0)
        if excl is not None:
            d2.masked_fill_(rows.unsqueeze(0) == excl.unsqueeze(1), float("inf"))
        if cut is not None:
            d2.masked_fill_(rows.unsqueeze(0) >= cut.unsqueeze(1), float("inf"))
        idx = torch.topk(d2, k=min(k, d2.shape[1]), largest=False, sorted=False).indices
        return rows[idx]

    def topk(self, zq, k, excl=None, sub=None, cut=None):
        return self._topk(zq, self.z, self.sq, k, excl, sub, cut)

    def topk_cf(self, side, qk, k, excl=None, sub=None, cut=None):
        Z = self.aux[side]; sq = self.aux[side + "_sq"]
        return self._topk(qk, Z, sq, k, excl, sub, cut)


class ExtTabR(nn.Module):
    def __init__(self, cfg, edges, miss_idx, n_feat, key_idx=None):
        super().__init__()
        e, h, p = cfg["emb_dim"], cfg["hidden"], cfg["dropout"]
        self.cfg, self.k = cfg, cfg["k"]
        self.inp = Inputs(cfg, edges, miss_idx, n_feat)
        if key_idx is not None:
            import numpy as np
            ki = np.asarray(key_idx)
            mk = np.flatnonzero(np.isin(np.asarray(miss_idx), ki))
            miss_sub = np.searchsorted(ki, np.asarray(miss_idx)[mk])
            self.register_buffer("key_idx", torch.as_tensor(ki, dtype=torch.long))
            self.inp_key = Inputs(cfg, edges[ki], miss_sub, len(ki))
            self.keynet = mlp(self.inp_key.out_dim, h, e, p)
            self.body = mlp(self.inp.out_dim, h, e, p)
        else:
            self.key_idx = None
            self.keynet = mlp(self.inp.out_dim, h, e, p)
        self.resid = cfg["resid"]
        self.yval = nn.Linear(1, e) if self.resid else nn.Embedding(2, e)
        self.gap = nn.Linear(2, e) if cfg["gap_emb"] else None
        self.attn = nn.MultiheadAttention(e, num_heads=4, batch_first=True)
        self.cf = cfg["cf"]
        if self.cf:
            self.cf_proj = nn.ModuleDict({s: nn.Linear(32, e) for s in ("u", "v")})
            self.cf_y = nn.ModuleDict({s: (nn.Linear(1, e) if self.resid else nn.Embedding(2, e)) for s in ("u", "v")})
            self.cf_attn = nn.ModuleDict({s: nn.MultiheadAttention(e, num_heads=4, batch_first=True) for s in ("u", "v")})
        self.head = nn.Sequential(nn.Linear(e, h), nn.GELU(), nn.Linear(h, 1))
        if self.resid and cfg.get("resid_zero_init", True):   # start exactly at the XGB offset (B1: learned ~0, see LOG)
            nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def key(self, x):
        if self.key_idx is not None:
            xk = x[:, self.key_idx]
            return F.normalize(self.keynet(self.inp_key(xk, xk)), dim=-1)
        return F.normalize(self.keynet(self.inp(x, x)), dim=-1)

    def _yv(self, mod, bank, idx):
        if self.resid:
            return mod(bank.aux["resid"][idx].unsqueeze(-1))
        return mod(bank.y[idx].long())

    def forward(self, x, qa, bank, excl=None, sub=None, cut=None):
        """x: query rows (raw features); qa: dict of query aux (tms hours, zoff, cf keys u/v)."""
        zq = self.key(x)
        hq = F.normalize(self.body(self.inp(x, x)), dim=-1) if self.key_idx is not None else zq
        idx = bank.topk(zq, self.k, excl, sub, cut)
        neigh = bank.z[idx] + self._yv(self.yval, bank, idx)
        if self.gap is not None:
            g = qa["tms"].unsqueeze(1) - bank.aux["tms"][idx]                       # hours, + = neighbour older
            neigh = neigh + self.gap(torch.stack([torch.sign(g) * torch.log1p(g.abs()) / 4, (g > 0).float()], -1))
        ctx, _ = self.attn(zq.unsqueeze(1), neigh, neigh)
        s = hq + ctx.squeeze(1)
        if self.cf:
            for side in ("u", "v"):
                i2 = bank.topk_cf(side, qa[side], self.cfg["cf_k"], excl, sub, cut)
                n2 = self.cf_proj[side](bank.aux[side][i2]) + self._yv(self.cf_y[side], bank, i2)
                c2, _ = self.cf_attn[side](zq.unsqueeze(1), n2, n2)
                s = s + c2.squeeze(1)
        out = self.head(s).squeeze(-1)
        return out + qa["zoff"] if self.resid else out
