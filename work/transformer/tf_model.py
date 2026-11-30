# transformer path: tokenized Transformer + contrastive self-supervision (Lu & Volkovs, RecSys Challenge 2023, 1st).
# Pure torch (no Modal) so it can be smoke-tested on CPU. Inputs are the dict produced by tf_data._prepare.
#
# One row -> m tokens (~80, Layer 6 had m = 80 features):
#   [CLS] | 14 embedding-vector tokens (feature26..32 user, feature40..46 video; 32-d -> d, learned null token)
#         | numeric-group tokens: each numeric column is binned on fit-window quantiles (PLE or one-hot bin),
#           embedded to d_f, and a group of related columns is projected jointly to one d-dim token
#         | 16 categorical tokens (one embedding table per column)
# Every token is computed from the row itself; attention runs only across one row's tokens, so inference is
# row-independent (the in-batch contrastive negatives exist only in the training loss).
import math
import re
import torch
import torch.nn as nn
import torch.nn.functional as Fn


# ---------------------------------------------------------------------------------------------------------------
# token groups
# ---------------------------------------------------------------------------------------------------------------
def make_groups(names, group_size=16, raw_groups=None, drop=()):
    """Map numeric input columns (tf_data names, in order) to tokens. Returns (groups, labels):
    groups[t] = list of column indices of token t. Raw featureK columns: consecutive runs of `group_size` in column
    order (the masked columns come in families, so neighbours are related). Engineered columns: one token per user
    vector for its 7x3 crosses with the video vectors, one for norms, one per counter-rate family, time, and
    `group_size` chunks for the rest (lag diffs, optional blocks).
    raw_groups (optional): list of lists of raw column names (eda_tokens.py correlation clusters, fit on K1's fit
    window); raw columns are then tokenized by cluster, and any raw column not in a cluster falls back to chunks."""
    gid = {n: i for i, g in enumerate(raw_groups or []) for n in g}
    pats = [re.compile(x[3:]) for x in (drop or ()) if x.startswith("re:")]   # "re:<regex>" drops every match
    drop = {n for n in (drop or ()) if not n.startswith("re:")} | {n for n in names if any(p.match(n) for p in pats)}
    keyed = []
    for j, n in enumerate(names):
        if n in drop:
            continue
        m = re.match(r"(dot|cos|lat)_(\d+)_(\d+)$", n)
        if re.match(r"feature\d+$", n):
            k = f"rawc{gid[n]}" if n in gid else "raw"
        elif n in ("age57_d", "age58_d", "age59_d", "d58_59_s"):
            k = "time"
        elif m:
            k = f"cross_u{m.group(2)}"
        elif n.startswith("norm_"):
            k = "norms"
        elif n.startswith("rate_"):
            k = "rate_" + n.split("_")[-1]
        else:
            k = "eng_" + n.split("_")[0]          # lag, uu, vv, had, sid ...
        keyed.append((k, j))
    order, buckets = [], {}
    for k, j in keyed:
        if k not in buckets:
            buckets[k] = []; order.append(k)
        buckets[k].append(j)
    groups, labels = [], []
    for k in order:
        cols = buckets[k]
        chunk = group_size if (k == "raw" or k.startswith("eng_")) else len(cols)   # clusters stay whole (EDA caps at 24)
        for s in range(0, len(cols), chunk):
            groups.append(cols[s:s + chunk]); labels.append(f"{k}{s // chunk if chunk < len(cols) else ''}")
    return groups, labels


# ---------------------------------------------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------------------------------------------
class NumTokenizer(nn.Module):
    """Per-column bin encoding -> d_f, then per-group projection of the concatenated column codes -> d.
    enc='ple': piecewise-linear encoding on quantile edges (verified best encoding for TabM here, 32 bins);
    enc='bin': Layer 6's Embed(Bin(x)) -- one learned vector per (column, quantile bin).
    NaN -> a learned per-column vector (missingness is its own 'bin')."""

    def __init__(s, edges, groups, d, d_f=8, enc="ple"):
        super().__init__()
        e = torch.as_tensor(edges, dtype=torch.float32)                 # (F, T+1)
        s.enc = enc
        s.register_buffer("left", e[:, :-1].contiguous())
        s.register_buffer("width", (e[:, 1:] - e[:, :-1]).clamp_min(1e-6).contiguous())
        s.register_buffer("inner", e[:, 1:-1].contiguous())             # interior edges for bucketize
        F_, T = s.left.shape
        s.w = nn.Parameter(torch.randn(F_, T, d_f) / math.sqrt(T if enc == "ple" else 1.0))
        s.b = nn.Parameter(torch.zeros(F_, d_f))
        s.nan = nn.Parameter(torch.randn(F_, d_f) * 0.02)
        gmax = max(len(g) for g in groups)
        idx = torch.full((len(groups), gmax), F_, dtype=torch.long)    # F_ = padding column (zeros)
        for t, g in enumerate(groups):
            idx[t, :len(g)] = torch.as_tensor(g)
        s.register_buffer("gidx", idx)
        s.proj = nn.Parameter(torch.randn(len(groups), gmax * d_f, d) / math.sqrt(gmax * d_f))
        s.pbias = nn.Parameter(torch.zeros(len(groups), d))
        s.d_f, s.gmax, s.n_tok = d_f, gmax, len(groups)

    def forward(s, x):                                                    # x (B, F) float with NaN
        nanm = torch.isnan(x); x0 = torch.nan_to_num(x, 0.0)
        if s.enc == "ple":
            # z (B, F, T) is the largest tensor of a step (B 16384: 1.7 GB fp32). It needs no grad (inputs and edges
            # are constants), so it is built in place: one buffer instead of three (the out-of-place version hit the
            # Windows commit limit -> access violation in local runs), and cast once to the autocast dtype the einsum
            # would cast it to anyway (same numbers, half the bytes kept for backward).
            z = (x0.unsqueeze(-1) - s.left).div_(s.width).clamp_(0, 1)
            dt = x.device.type
            if torch.is_autocast_enabled(dt):
                z = z.to(torch.get_autocast_dtype(dt))
            h = torch.einsum("bft,ftd->bfd", z, s.w) + s.b
        else:
            # bin index per column: count of interior edges <= x (columns have different edges -> compare)
            bi = (x0.unsqueeze(-1) >= s.inner).sum(-1)                    # (B, F) in [0, T-1]
            h = s.w[torch.arange(s.w.shape[0], device=x.device), bi] + s.b
        h = torch.where(nanm.unsqueeze(-1), s.nan.to(h.dtype), torch.relu(h))
        h = torch.cat([h, h.new_zeros(h.shape[0], 1, s.d_f)], 1)          # padding column
        g = h.index_select(1, s.gidx.flatten()).view(h.shape[0], s.n_tok, s.gmax * s.d_f)   # (B, n_tok, gmax*d_f)
        return torch.einsum("bgi,gid->bgd", g, s.proj) + s.pbias


class Block(nn.Module):
    """Pre-norm Transformer block on scaled_dot_product_attention (flash attention on GPU; torch's
    nn.TransformerEncoderLayer measured ~15x slower than SDPA on this CPU).
    Dropout: pa on attention weights, pf inside the FFN, pr on both residual branches (Layer 6: one p everywhere;
    FT-Transformer defaults: attention 0.2, FFN 0.1, residual 0 -- set through TokenTransformer.set_dropout).
    prenorm=False drops the first LayerNorm (FT-Transformer does this in block 1: "necessary for good performance").
    cls_only: queries only the CLS token (FT-T package trick for the last block): the CLS output is the same, the
    other tokens' outputs are never used, so the last block costs ~1/T of its attention/FFN work."""

    def __init__(s, d, heads, ff, p, attn_dropout=True, prenorm=True, cls_only=False, n_cls=1, ptffn_tokens=0,
                 attn_mask=None):
        super().__init__()
        s.h, s.attn_dropout, s.prenorm, s.cls_only, s.n_cls = heads, attn_dropout, prenorm, cls_only, n_cls
        s.pa = s.pf = s.pr = p
        s.n1 = nn.LayerNorm(d) if prenorm else nn.Identity()
        s.n2 = nn.LayerNorm(d)
        s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.ptffn = ptffn_tokens > 0
        if s.ptffn:           # RankMixer per-token FFN: every token has its own FFN weights (heterogeneous tokens)
            T = ptffn_tokens; a1, a2 = 1 / math.sqrt(d), 1 / math.sqrt(ff)
            s.w1 = nn.Parameter(torch.empty(T, d, ff).uniform_(-a1, a1)); s.b1 = nn.Parameter(torch.empty(T, ff).uniform_(-a1, a1))
            s.w2 = nn.Parameter(torch.empty(T, ff, d).uniform_(-a2, a2)); s.b2 = nn.Parameter(torch.empty(T, d).uniform_(-a2, a2))
        else:
            s.f1, s.f2 = nn.Linear(d, ff), nn.Linear(ff, d)
        if attn_mask is not None:
            s.register_buffer("mask", attn_mask, persistent=False)
        else:
            s.mask = None

    def _ffn(s, z):
        if not s.ptffn:
            return s.f2(Fn.dropout(Fn.gelu(s.f1(z)), s.pf, s.training))
        T = z.shape[1]
        f = Fn.gelu(torch.einsum("btd,tdf->btf", z, s.w1[:T].to(z.dtype)) + s.b1[:T].to(z.dtype))
        f = Fn.dropout(f, s.pf, s.training)
        return torch.einsum("btf,tfd->btd", f, s.w2[:T].to(z.dtype)) + s.b2[:T].to(z.dtype)

    def forward(s, x):
        B, T, d = x.shape; dh = d // s.h; m = s.mask
        h = s.n1(x)
        if s.cls_only:                       # the n_cls readout tokens come first
            W, b = s.qkv.weight, s.qkv.bias; c = s.n_cls
            q = Fn.linear(h[:, :c], W[:d], b[:d]).view(B, c, s.h, dh).transpose(1, 2)
            k, v = Fn.linear(h, W[d:], b[d:]).view(B, T, 2, s.h, dh).permute(2, 0, 3, 1, 4)
            x, Tq = x[:, :c], c
            m = m[:c] if m is not None else None
        else:
            q, k, v = s.qkv(h).view(B, T, 3, s.h, dh).permute(2, 0, 3, 1, 4); Tq = T
        a = Fn.scaled_dot_product_attention(q, k, v, attn_mask=m,
                                            dropout_p=s.pa if (s.training and s.attn_dropout) else 0.0)
        x = x + Fn.dropout(s.o(a.transpose(1, 2).reshape(B, Tq, d)), s.pr, s.training)
        return x + Fn.dropout(s._ffn(s.n2(x)), s.pr, s.training)


class TokenTransformer(nn.Module):
    def __init__(s, D, cfg):
        super().__init__()
        d = cfg["d"]
        s.groups, s.labels = make_groups(D["names"], cfg["group_size"], cfg.get("raw_groups"), cfg.get("drop_cols"))
        s.num = NumTokenizer(D["edges"], s.groups, d, cfg["d_f"], cfg["num_enc"])
        s.ew = nn.Parameter(torch.randn(14, 32, d) / math.sqrt(32)); s.eb = nn.Parameter(torch.zeros(14, d))
        s.enull = nn.Parameter(torch.randn(14, d) * 0.02)
        card = list(D["card"])
        s.register_buffer("coff", torch.as_tensor([0] + card[:-1]).cumsum(0))
        s.cemb = nn.Embedding(sum(card), d)
        s.n_cat = len(card)
        # n_cls > 1: k readout (CLS) tokens, each with its own head; members cannot see each other (attention mask), the
        # prediction is the mean of member probabilities -> a cheap internal ensemble (TabM's lever) on one backbone
        s.k = int(cfg.get("n_cls", 1))
        # be_k > 1: TabM-mini on tokens (BatchEnsemble, Wen 2020 / Gorishniy 2025): member i multiplies every token by
        # its own learned adapter r_i (m, d), init random +-1 per (member, token, channel) (TabM's first-adapter init);
        # the whole transformer is shared, so each row runs as be_k sequences; one head per member, mean probability.
        s.bk = int(cfg.get("be_k", 1))
        assert s.k == 1 or s.bk == 1, "n_cls and be_k are exclusive"
        s.nh = max(s.k, s.bk)                                             # number of member heads
        # sup_aug > 0: supervised training with Layer 6's embedding-perturbation augmentation (sec. 2.3.2; their
        # "+augmentation" row): a fraction sup_aug of training rows gets token masking at the fixed per-token rates
        # ep_p ~ U(ep_rate); eval is never augmented
        s.sup_aug = float(cfg.get("sup_aug", 0.0))
        s.cls = nn.Parameter(torch.randn(1, s.k, d) * 0.02)
        s.m = s.k + 14 + s.num.n_tok + s.n_cat                            # tokens per row incl. CLS
        s.pos = nn.Parameter(torch.randn(1, s.m, d) * 0.02)               # token-type embedding
        if s.bk > 1:
            s.ber = nn.Parameter(torch.where(torch.rand(s.bk, s.m, d) < 0.5, -1.0, 1.0))
        L = cfg["layers"]
        mask = None
        if s.k > 1:                          # True = may attend: every query sees all feature tokens + only itself
            mask = torch.ones(s.m, s.m, dtype=torch.bool); mask[:, :s.k] = False
            mask[torch.arange(s.k), torch.arange(s.k)] = True
        pt = s.m if cfg.get("ptffn") else 0
        s.blocks = nn.ModuleList([Block(d, cfg["heads"], cfg["ff"], cfg["dropout"], cfg["attn_dropout"],
                                        prenorm=(i > 0 or cfg.get("first_prenorm", True)),
                                        cls_only=(i == L - 1 and cfg.get("cls_last", True)), n_cls=s.k,
                                        ptffn_tokens=pt, attn_mask=mask) for i in range(L)])
        s.norm = nn.LayerNorm(d)
        s.head = nn.Sequential(nn.Linear(d, cfg["head_hidden"]), nn.GELU(), nn.Dropout(cfg["dropout"]),
                               nn.Linear(cfg["head_hidden"], 1))
        with torch.no_grad():                                             # start at the base rate, not p = 0.5
            s.head[-1].bias.fill_(math.log(cfg["prior"] / (1 - cfg["prior"])))
        if s.nh > 1:                         # one head per member (separate weights), batched with einsum
            hh = cfg["head_hidden"]; a1, a2 = 1 / math.sqrt(d), 1 / math.sqrt(hh); k = s.nh
            s.mh1 = nn.Parameter(torch.empty(k, d, hh).uniform_(-a1, a1)); s.mb1 = nn.Parameter(torch.zeros(k, hh))
            s.mh2 = nn.Parameter(torch.empty(k, hh).uniform_(-a2, a2))
            s.mb2 = nn.Parameter(torch.full((k,), math.log(cfg["prior"] / (1 - cfg["prior"]))))
            s.mdrop = nn.Dropout(cfg["dropout"])
        s.proj = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, cfg["proj_dim"]))   # SimCLR head (eq. 7)
        # Embedding perturbation: per-token masking rate p_j ~ U(lo, hi), fixed per token (CLS never masked)
        lo, hi = cfg["ep_rate"]
        pj = torch.empty(s.m).uniform_(lo, hi); pj[:s.k] = 0.0
        s.register_buffer("ep_p", pj)

    def set_dropout(s, p, split=None):
        """p: head dropout (and every block dropout when split is None, Layer 6 style). split: dict(attn, ffn, res)
        fixed block dropouts (FT-Transformer style), unchanged across phases."""
        for mod in s.modules():
            if isinstance(mod, nn.Dropout):
                mod.p = p
            elif isinstance(mod, Block):
                mod.pa, mod.pf, mod.pr = (split["attn"], split["ffn"], split["res"]) if split else (p, p, p)

    def tokens(s, x, emb, embnull, cats):
        ev = emb.view(-1, 14, 32)
        te = torch.einsum("bvd,vde->bve", ev, s.ew) + s.eb
        te = torch.where(embnull.unsqueeze(-1) > 0.5, s.enull.to(te.dtype), te)
        tn = s.num(x)
        tc = s.cemb(cats + s.coff)
        t = torch.cat([s.cls.expand(len(x), -1, -1).to(te.dtype), te, tn.to(te.dtype), tc.to(te.dtype)], 1)   # CLS first
        return t + s.pos

    def encode(s, t, ep_mask=None):
        """t: (B, m, d) tokens. ep_mask (B,) bool: rows that get embedding perturbation. Returns CLS state (B, d)."""
        if ep_mask is not None:                                           # no .any(): avoids a host sync per step
            keep = (torch.rand_like(t) >= s.ep_p.view(1, -1, 1)).to(t.dtype)
            t = torch.where(ep_mask.view(-1, 1, 1), t * keep, t)
        for blk in s.blocks:
            t = blk(t)
        return s.norm(t[:, 0]) if s.k == 1 else s.norm(t[:, :s.k])        # (B, d) or (B, k, d)

    def forward(s, x, emb, embnull, cats):           # logits (B,) or member logits (B, k) (n_cls or be_k > 1)
        t = s.tokens(x, emb, embnull, cats)
        epm = (torch.rand(t.shape[0], device=t.device) < s.sup_aug) if (s.training and s.sup_aug > 0) else None
        if s.bk > 1:                                                      # (B, m, d) -> (B*k, m, d), member-minor
            B = t.shape[0]
            h = s.encode((t.unsqueeze(1) * s.ber.to(t.dtype)).reshape(B * s.bk, s.m, -1),
                         None if epm is None else epm.repeat_interleave(s.bk)).view(B, s.bk, -1)
        else:
            h = s.encode(t, epm)
        if s.nh == 1:
            return s.head(h).squeeze(-1)
        z = s.mdrop(Fn.gelu(torch.einsum("bkd,kdh->bkh", h, s.mh1.to(h.dtype)) + s.mb1.to(h.dtype)))
        return (z * s.mh2.to(z.dtype)).sum(-1) + s.mb2.to(z.dtype)


# ---------------------------------------------------------------------------------------------------------------
# augmentations (Layer 6 sec. 2.3.2) and losses
# ---------------------------------------------------------------------------------------------------------------
def feature_corrupt(G, fit_gpu, xb, eb, nb, cb, rows, rate, gen):
    """Feature corruption: for each row in `rows` (bool mask), a fraction r ~ U(rate) of its features is replaced by
    the value of the same feature in an independent random FIT row (= a draw from the feature's train marginal).
    'Features' = numeric columns, categorical columns and whole embedding vectors."""
    B, Fx = xb.shape; dev = xb.device
    r = torch.empty(B, 1, device=dev).uniform_(*rate, generator=gen) * rows.view(-1, 1).float()
    nfit = len(fit_gpu)
    def donors(k):
        return fit_gpu[torch.randint(nfit, (B, k), device=dev, generator=gen)]
    m = torch.rand(B, Fx, device=dev, generator=gen) < r
    xs = G["X"][donors(Fx), torch.arange(Fx, device=dev)]
    xb = torch.where(m, xs, xb)
    Cn = cb.shape[1]
    mc = torch.rand(B, Cn, device=dev, generator=gen) < r
    cb = torch.where(mc, G["C"][donors(Cn), torch.arange(Cn, device=dev)], cb)
    me = torch.rand(B, 14, device=dev, generator=gen) < r
    de = donors(14)
    e3 = eb.view(B, 14, 32)
    eb = torch.where(me.unsqueeze(-1), G["E"].view(-1, 14, 32)[de, torch.arange(14, device=dev)], e3).reshape(B, -1)
    nb = torch.where(me, G["N"][de, torch.arange(14, device=dev)], nb)
    return xb, eb, nb, cb


def nt_xent(z1, z2, tau):
    """SimCLR / InfoNCE over 2B views (eq. 8): positive = the other view of the same row, negatives = 2B-2 others."""
    z = Fn.normalize(torch.cat([z1, z2], 0).float(), dim=1)
    sim = z @ z.t() / tau
    n = len(z1)
    sim.fill_diagonal_(float("-inf"))
    tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return Fn.cross_entropy(sim, tgt)


def sample_ops(B, ops, dev, gen):
    """Per-row augmentation operator for one view. ops: subset of 'fc','ep','mp' (mp = dropout only)."""
    k = torch.randint(len(ops), (B,), device=dev, generator=gen)
    return {o: (k == i) for i, o in enumerate(ops)}


def make_view(model, G, fit_gpu, batch, ops, cfg, gen):
    """One augmented view -> CLS state. Model perturbation (dropout) is always on in train mode."""
    xb, eb, nb, cb = batch
    sel = sample_ops(len(xb), ops, xb.device, gen)
    if "fc" in sel:
        xb, eb, nb, cb = feature_corrupt(G, fit_gpu, xb, eb, nb, cb, sel["fc"], cfg["fc_rate"], gen)
    t = model.tokens(xb, eb, nb, cb)
    return model.encode(t, sel.get("ep"))
