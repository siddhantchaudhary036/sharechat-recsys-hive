# Architecture-angle drop-in modules for work/nn-pipeline/nn_modal.py::_build_model (Claude Code, nn-research, 2026-11-23).
# Each block is OFF by default behind a cfg knob; shapes are smoke-tested on CPU by running this file.
# Nothing here reads request_id or any cross-row/test statistic: every module is a function of one row plus
# parameters/statistics fit on train rows only.
import math
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------------------------------------------
# A. TabM-faithful numeric front end: PLE "version B" (rtdl_num_embeddings) = linear term + zero-init PLE term,
#    no activation (TabM example uses activation=False, version='B', n_bins=48, d_embedding=16).
#    center/scale: per-feature median and IQR from _prepare's 200k fit-window sample; RealMLP smooth clip to (-3,3).
# ---------------------------------------------------------------------------------------------------------------
class PLEB(nn.Module):
    def __init__(s, edges, d, center, scale, activation=False):
        super().__init__()
        e = torch.as_tensor(edges, dtype=torch.float32)
        s.register_buffer("left", e[:, :-1]); s.register_buffer("width", (e[:, 1:] - e[:, :-1]).clamp_min(1e-6))
        s.register_buffer("center", torch.as_tensor(center, dtype=torch.float32))
        s.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32).clamp_min(1e-6))
        nf, nb = s.left.shape
        r = d ** -0.5
        s.w0 = nn.Parameter(torch.empty(nf, d).uniform_(-r, r)); s.b0 = nn.Parameter(torch.empty(nf, d).uniform_(-r, r))
        s.w = nn.Parameter(torch.zeros(nf, nb, d))          # zero init: starts as a pure linear embedding
        s.act = activation

    def forward(s, x):                                       # x (B, F) raw -> (B, F, d)
        nanm = torch.isnan(x); x = torch.nan_to_num(x, 0.0)
        xs = (x - s.center) / s.scale
        xs = (xs / torch.sqrt(1 + (xs / 3) ** 2)).masked_fill(nanm, 0.0)
        z = ((x.unsqueeze(-1) - s.left) / s.width).clamp(0, 1).masked_fill(nanm.unsqueeze(-1), 0.0)
        out = xs.unsqueeze(-1) * s.w0 + s.b0 + torch.einsum("bft,ftd->bfd", z, s.w)
        return torch.relu(out) if s.act else out


def tabm_first_adapter(k, chunks, init="normal"):
    """TabM start_scaling_init with chunks: ONE random scalar per (member, feature-chunk), N(0,1) ('normal', used
    when non-trivial embeddings precede the backbone) or +-1 ('random-signs'). Our v0 draws +-1 per input DIM."""
    cols = []
    for c in chunks:
        v = torch.randn(k, 1) if init == "normal" else torch.where(torch.rand(k, 1) < 0.5, -1.0, 1.0)
        cols.append(v.expand(k, c))
    return torch.cat(cols, 1)


# ---------------------------------------------------------------------------------------------------------------
# B. Author-regime conditioning. reg: (B,) long, 0 = author null/rare, 1 = other author, 2 = top author (fit window).
# ---------------------------------------------------------------------------------------------------------------
class RegimeScale(nn.Module):
    """RealMLP 'scaling layer' indexed by regime: one learnable scale per (regime, feature), init 1 (identity).
    Put its parameter in its own AdamW group: lr x6 (RealMLP), weight_decay 0."""
    def __init__(s, nf, n_reg=3):
        super().__init__(); s.g = nn.Parameter(torch.ones(n_reg, nf))

    def forward(s, tok, reg):                                # tok (B, F, d)
        return tok * s.g[reg].unsqueeze(-1)


class GateNU(nn.Module):
    """PEPNet Gate Neural Unit: 2*sigmoid(W2 relu(W1 c)). W2 zero-init -> gate == 1 at init."""
    def __init__(s, din, dout, hidden=64):
        super().__init__(); s.l1 = nn.Linear(din, hidden); s.l2 = nn.Linear(hidden, dout)
        nn.init.zeros_(s.l2.weight); nn.init.zeros_(s.l2.bias)

    def forward(s, c):
        return 2 * torch.sigmoid(s.l2(torch.relu(s.l1(c))))


# ---------------------------------------------------------------------------------------------------------------
# C. Explicit user x video interactions over the 14 pre-trained vectors (e: standardized emb, (B, 14, 32)).
# ---------------------------------------------------------------------------------------------------------------
class PairBilinear(nn.Module):
    """Low-rank bilinear (FiBiNet/GMF family) for all 7x7 user-video pairs: h_ij = (P_i u_i) * (Q_j v_j) in R^r.
    Output (B, 49*r). u^T P_i^T Q_j v summed over r is a learned rank-r bilinear form; keeping the r coordinates
    lets the MLP weight them (GMF). Engineered exact dots stay in the PLE block."""
    def __init__(s, r=8):
        super().__init__()
        s.P = nn.Parameter(torch.randn(7, 32, r) / math.sqrt(32)); s.Q = nn.Parameter(torch.randn(7, 32, r) / math.sqrt(32))
        s.ln = nn.LayerNorm(49 * r)

    def forward(s, e):
        pu = torch.einsum("bid,idr->bir", e[:, :7], s.P); pv = torch.einsum("bjd,jdr->bjr", e[:, 7:], s.Q)
        return s.ln((pu.unsqueeze(2) * pv.unsqueeze(1)).flatten(1))


def dlrm_dots(P):
    """DLRM / Wukong-FMB style: all pairwise dots among the 14 projected vectors (pre-ReLU projections, (B,14,d))."""
    Z = torch.bmm(P, P.transpose(1, 2)) / math.sqrt(P.shape[-1])
    iu = torch.triu_indices(P.shape[1], P.shape[1], 1, device=P.device)
    return Z[:, iu[0], iu[1]]                                # (B, 91)


class TokenAttention(nn.Module):
    """FT-Transformer-lite over a SMALL token set: 14 vector tokens + bias-scalar tokens + regime token + CLS.
    Returns CLS and mean-pooled token states (B, 2*d)."""
    def __init__(s, d=32, n_layers=2, heads=4, d_ple=8, n_scalar=14, n_reg=3):
        super().__init__()
        s.vp = nn.Parameter(torch.randn(14, 32, d) / math.sqrt(32)); s.vb = nn.Parameter(torch.zeros(14, d))
        s.sp = nn.Parameter(torch.randn(n_scalar, d_ple, d) / math.sqrt(d_ple))
        s.reg = nn.Embedding(n_reg, d); s.cls = nn.Parameter(torch.zeros(1, 1, d))
        s.tt = nn.Parameter(torch.zeros(1, 14 + n_scalar + 2, d))     # learned token-type/position embedding
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, n_layers)

    def forward(s, e, scal_tok, reg):                        # e (B,14,32), scal_tok (B,n_scalar,d_ple), reg (B,)
        tv = torch.einsum("bvd,vde->bve", e, s.vp) + s.vb
        ts = torch.einsum("bfd,fde->bfe", scal_tok, s.sp)
        t = torch.cat([s.cls.expand(len(e), -1, -1), tv, ts, s.reg(reg).unsqueeze(1)], 1) + s.tt
        h = s.enc(t)
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)


class GatedCross(nn.Module):
    """GDCN gated cross layers (CIKM'23): c_{l+1} = x0 * (W c_l + b) * sigmoid(Wg c_l) + c_l, on a COMPACT x0."""
    def __init__(s, d, n_layers=3):
        super().__init__()
        s.W = nn.ModuleList([nn.Linear(d, d) for _ in range(n_layers)])
        s.G = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n_layers)])
        for w in s.W:
            nn.init.zeros_(w.bias)

    def forward(s, x0):
        c = x0
        for W, G in zip(s.W, s.G):
            c = x0 * W(c) * torch.sigmoid(G(c)) + c
        return c


class BilinearFusionHead(nn.Module):
    """FinalMLP multi-head bilinear fusion of two member-wise streams hA (B,k,da), hB (B,k,db) -> logits (B,k).
    W zero-init: starts as the sum of two linear heads."""
    def __init__(s, k, da, db, heads=8):
        super().__init__(); s.h = heads
        s.wa = nn.Parameter(torch.randn(k, da) / math.sqrt(da)); s.wb = nn.Parameter(torch.randn(k, db) / math.sqrt(db))
        s.W = nn.Parameter(torch.zeros(k, heads, da // heads, db // heads)); s.b = nn.Parameter(torch.zeros(k))

    def forward(s, hA, hB):
        B, k, _ = hA.shape
        bil = torch.einsum("bkhi,khij,bkhj->bk", hA.view(B, k, s.h, -1), s.W, hB.view(B, k, s.h, -1))
        return (hA * s.wa).sum(-1) + (hB * s.wb).sum(-1) + bil + s.b


if __name__ == "__main__":                                   # CPU shape smoke test
    torch.manual_seed(0)
    B, F, nb, d, k = 64, 795, 16, 8, 16
    edges = torch.sort(torch.randn(F, nb + 1), 1).values
    x = torch.randn(B, F); x[0, :5] = float("nan")
    ple = PLEB(edges, d, torch.zeros(F), torch.ones(F)); tok = ple(x); assert tok.shape == (B, F, d)
    reg = torch.randint(0, 3, (B,)); tok = RegimeScale(F)(tok, reg)
    e = torch.randn(B, 14, 32)
    pb = PairBilinear(8)(e); assert pb.shape == (B, 392)
    ew = torch.randn(14, 32, 16) / math.sqrt(32); P = torch.einsum("bvd,vde->bve", e, ew); assert dlrm_dots(P).shape == (B, 91)
    ta = TokenAttention(32, d_ple=d)(e, tok[:, :14], reg); assert ta.shape == (B, 64)
    gc = GatedCross(256)(torch.randn(B, 256)); assert gc.shape == (B, 256)
    g = GateNU(24, 512)(torch.randn(B, 24)); assert torch.allclose(g, torch.ones_like(g))
    r = tabm_first_adapter(k, [d] * F + [32]); assert r.shape == (k, F * d + 32)
    head = BilinearFusionHead(k, 512, 256)(torch.randn(B, k, 512), torch.randn(B, k, 256)); assert head.shape == (B, k)
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
    ema = AveragedModel(ple, multi_avg_fn=get_ema_multi_avg_fn(0.998)); ema.update_parameters(ple)
    print("all shapes ok")
