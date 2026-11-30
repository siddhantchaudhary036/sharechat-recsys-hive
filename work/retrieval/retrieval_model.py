"""Retrieval model for the ShareChat RecSys hive — ModernNCA-style head
with an optional TabR-style attention variant.

PURPOSE
    A non-parametric leg for the ensemble: for each row, embed it, find
    its nearest neighbours in a FROZEN bank of TRAIN rows, and predict
    from a distance-weighted average of the neighbours' labels
    (ModernNCA) — optionally refined by a TabR-style attention block
    over neighbour (feature, label) embeddings. The hypothesis (PATHS.md,
    dreaming pass #4): this view has low rank correlation with the
    parametric legs (XGB / TabM) and therefore adds blend value even at
    a modest solo AUC.

COMPLIANCE INVARIANTS (see research/retrieval-legality.md)
    * The bank contains TRAIN rows only. Inside CV it is built from the
      fold's fit window ONLY — never from validation rows (that would be
      the v2 target-encoding leak in a new costume).
    * The bank is frozen before any test prediction and is read-only at
      predict time. No test row ever enters it; no test statistics are
      used anywhere (normalisation stats come from the fit window).
    * Prediction is a pure function of (row, frozen bank): independent
      of batch composition, row order, slate, and request_id (which is
      never a feature). `check_batch_independence` proves it.
    * All blending with other legs is probability averaging only.

HOW TO RUN
    Smoke (CPU, small subsample):  python smoke.py
    Full runs are launched by the owning path's runner under the hive's
    compute rules (COMPUTE.md — note the SERIALIZATION RULE: one GPU job
    at a time, queued; single-GPU-efficient code only).

SCALE NOTES
    Exact kNN over the full 1.5M-row bank is O(bank) per query. The
    design keeps the bank behind `Bank` so a full run can swap in a
    FAISS index and/or a pruned prototype bank (ModernNCA shows a
    selected subset keeps accuracy) without touching the model code.
    Smoke tests use exact search on a subsampled bank.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """MLP encoder: row features -> L2-normalised embedding."""

    def __init__(self, in_dim: int, emb_dim: int = 64, hidden: int = 256,
                 dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class Bank:
    """Frozen store of train-row embeddings + labels. Read-only."""

    def __init__(self, embeddings: torch.Tensor, labels: torch.Tensor):
        assert embeddings.shape[0] == labels.shape[0]
        self.z = embeddings.detach()
        self.y = labels.detach().float()

    def __len__(self) -> int:
        return self.z.shape[0]

    @torch.no_grad()
    def topk(self, zq: torch.Tensor, k: int):
        """Exact top-k INDICES by squared Euclidean distance (embeddings
        are L2-normalised, so this is monotone in cosine distance).
        Indices only: callers recompute distances outside no_grad so
        gradients can flow into the query embeddings — computing the
        distances here once froze the encoder (smoke test, 2026-11-23:
        AUC pinned at 0.7086 for 3 epochs, only tau trained).
        Embeddings are L2-normalised, so d2 = 2 - 2 * zq.z^T (BLAS
        matmul — much faster than cdist on CPU). The bank is scanned
        in slices so the similarity matrix never materialises whole:
        at bank=96k x chunk=8192 the full matrix is 3.1 GB and OOM'd
        the it6 run; slices of 8192 bank rows keep it ~256 MB."""
        kk = min(k, len(self))
        best_d, best_i = None, None
        for s in range(0, len(self), 8192):
            d2 = (2.0 - 2.0 * (zq @ self.z[s:s + 8192].T)).clamp_min(0.0)
            d, i = torch.topk(d2, k=min(kk, d2.shape[1]), largest=False)
            i = i + s
            if best_d is None:
                best_d, best_i = d, i
            else:
                best_d = torch.cat([best_d, d], dim=1)
                best_i = torch.cat([best_i, i], dim=1)
                d, order = torch.topk(best_d, k=kk, largest=False)
                best_d, best_i = d, best_i.gather(1, order)
        return best_i


class RetrievalModel(nn.Module):
    """ModernNCA head (+ optional TabR-style attention refinement).

    forward(x, bank) -> probability for each query row.
    During training the caller passes query rows drawn from the fit
    window and a bank built from the SAME window with self-matches
    masked by `exclude_self` (query row indices within the bank).
    """

    def __init__(self, in_dim: int, emb_dim: int = 64, hidden: int = 256,
                 k: int = 50, dropout: float = 0.1, tabr_refine: bool = False,
                 mode: str = "nca",
                 id_tables: list[tuple[int, int]] | None = None,
                 ple_bins: int = 0, ple_dim: int = 8):
        """mode: "nca" = neighbour-label average is the prediction
        (ModernNCA); "tabr" = attention-context MLP head is the ONLY
        prediction (TabR proper — retrieval is an input, not the
        output); "avg" = 50/50 probability average of the two.
        id_tables: [(vocab, dim), ...] learned embeddings for ID
        columns (author, item), concatenated to the numeric input
        before the encoder — code 0 is the unseen/unknown bucket."""
        super().__init__()
        self.id_embs = nn.ModuleList(
            [nn.Embedding(v, d) for v, d in (id_tables or [])])
        id_dim = sum(d for _, d in (id_tables or []))
        # PLE (it10): shared quantile-bin embedding. ple is an (n, d)
        # int array of bin indices (fit-window quantiles); each feature's
        # bin is embedded via ONE shared table, mean-pooled across
        # features, and concatenated to the standardised row vector.
        self.ple_bins = int(ple_bins or 0)
        self.ple_dim = int(ple_dim) if self.ple_bins else 0
        self.ple_emb = (nn.Embedding(self.ple_bins, self.ple_dim)
                        if self.ple_bins else None)
        self.encoder = Encoder(in_dim + id_dim + self.ple_dim, emb_dim, hidden, dropout)
        self.log_temp = nn.Parameter(torch.tensor(0.0))  # tau = exp(log_temp)
        self.k = k
        self.mode = mode
        self.tabr_refine = tabr_refine or mode in ("tabr", "avg")
        if self.tabr_refine:
            # TabR-style: attend over neighbour [feature-emb ; label-emb]
            # and add the context to the query representation, then a
            # small head. Label embedding is a learned 2 x emb table.
            self.label_emb = nn.Embedding(2, emb_dim)
            self.attn = nn.MultiheadAttention(emb_dim, num_heads=4,
                                              batch_first=True)
            self.head = nn.Sequential(
                nn.Linear(emb_dim, hidden), nn.GELU(),
                nn.Linear(hidden, 1))

    def rep(self, x: torch.Tensor,
            ids: torch.Tensor | None = None,
            ple: torch.Tensor | None = None) -> torch.Tensor:
        """Pre-normalisation representation (encoder output before the
        L2 norm), with ID embeddings concatenated when present."""
        h = x
        if ids is not None and len(self.id_embs):
            h = torch.cat([h] + [emb(ids[:, i])
                                 for i, emb in enumerate(self.id_embs)],
                          dim=1)
        if ple is not None and self.ple_emb is not None:
            pooled = self.ple_emb(ple.long()).mean(dim=1)
            h = torch.cat([h, pooled], dim=1)
        return self.encoder.net(h)

    def encode(self, x: torch.Tensor,
               ids: torch.Tensor | None = None,
               ple: torch.Tensor | None = None) -> torch.Tensor:
        return F.normalize(self.rep(x, ids, ple), dim=-1)

    def retrieval_prob(self, zq: torch.Tensor, bank: Bank,
                       exclude_idx: torch.Tensor | None = None) -> torch.Tensor:
        idx = bank.topk(zq, self.k + (1 if exclude_idx is not None else 0))
        z_neigh = bank.z[idx]  # frozen bank embeddings (no grad needed)
        # Distances recomputed WITH grad: gradient flows into zq.
        d2 = (zq.unsqueeze(1) - z_neigh).pow(2).sum(dim=-1)
        if exclude_idx is not None:
            # Mask the query row's own bank entry (distance -> +inf).
            self_hit = idx == exclude_idx.unsqueeze(1)
            d2 = d2.masked_fill(self_hit, float("inf"))
            d2, order = torch.topk(d2, k=self.k, largest=False)
            idx = idx.gather(1, order)
        w = torch.softmax(-d2 / self.log_temp.exp(), dim=1)
        return (w * bank.y[idx]).sum(dim=1)

    def forward(self, x: torch.Tensor, bank: Bank,
                exclude_idx: torch.Tensor | None = None,
                ids: torch.Tensor | None = None,
                ple: torch.Tensor | None = None) -> torch.Tensor:
        zq = self.encode(x, ids, ple)
        if self.mode == "nca":
            return self.retrieval_prob(zq, bank, exclude_idx)
        # TabR: neighbours' feature embeddings + label embeddings form
        # the context; the head sees query + context.
        idx = bank.topk(zq, self.k)
        neigh = bank.z[idx] + self.label_emb(bank.y[idx].long())
        ctx, _ = self.attn(zq.unsqueeze(1), neigh, neigh)
        logit = self.head(zq + ctx.squeeze(1)).squeeze(-1)
        p_tabr = torch.sigmoid(logit)
        if self.mode == "tabr":
            return p_tabr
        p_ret = self.retrieval_prob(zq, bank, exclude_idx)
        return 0.5 * (p_ret + p_tabr)


@torch.no_grad()
def build_bank(model: RetrievalModel, x: np.ndarray, y: np.ndarray,
               ids: np.ndarray | None = None,
               ple: np.ndarray | None = None,
               device: str = "cpu", chunk: int = 8192) -> Bank:
    """Embed fit-window rows into a frozen Bank. CALLER'S CONTRACT:
    x/y must be fit-window (train) rows only — inside CV, never the
    fold's validation rows; at final fit, train rows only, never test."""
    model.eval()
    zs = []
    for i in range(0, len(x), chunk):
        xb = torch.as_tensor(x[i:i + chunk], dtype=torch.float32,
                             device=device)
        ib = None if ids is None else torch.as_tensor(
            ids[i:i + chunk], dtype=torch.long, device=device)
        pb = None if ple is None else torch.as_tensor(
            ple[i:i + chunk], dtype=torch.long, device=device)
        zs.append(model.encode(xb, ib, pb).cpu())
    return Bank(torch.cat(zs), torch.as_tensor(y, dtype=torch.float32))


@torch.no_grad()
def predict(model: RetrievalModel, x: np.ndarray, bank: Bank,
            ids: np.ndarray | None = None,
            ple: np.ndarray | None = None,
            device: str = "cpu", chunk: int = 8192) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), chunk):
        xb = torch.as_tensor(x[i:i + chunk], dtype=torch.float32,
                             device=device)
        ib = None if ids is None else torch.as_tensor(
            ids[i:i + chunk], dtype=torch.long, device=device)
        pb = None if ple is None else torch.as_tensor(
            ple[i:i + chunk], dtype=torch.long, device=device)
        out.append(model(xb, bank, ids=ib, ple=pb).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def check_batch_independence(model: RetrievalModel, x: np.ndarray,
                             bank: Bank, device: str = "cpu",
                             n: int = 128, seed: int = 0) -> float:
    """Max |p_alone - p_in_shuffled_batch| over n rows. Must be ~0:
    proof that no batch/slate information leaks into predictions."""
    rng = np.random.default_rng(seed)
    xs = x[:n]
    alone = predict(model, xs, bank, device)
    perm = rng.permutation(n)
    batched = np.empty(n)
    batched[perm] = predict(model, xs[perm], bank, device)
    return float(np.max(np.abs(alone - batched)))
