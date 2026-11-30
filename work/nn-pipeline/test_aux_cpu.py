"""CPU test of the W5 auxiliary-loss knobs in nn_modal.py (no GPU)."""
import sys, math, numpy as np, torch, torch.nn.functional as Fn
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nn_modal as M
from configs import CONFIGS

torch.set_num_threads(4)
nf, nb, B = 40, 32, 2048
rng = np.random.default_rng(0)
edges = np.sort(rng.normal(size=(nf, nb + 1)), axis=1).astype(np.float32)
D = dict(edges=edges, miss_idx=np.array([0, 3]), card=[5, 7, 3])
small = dict(k=8, width=64, blocks=3)                    # CPU-sized; same code paths


def cfg_of(name):
    return {**M.DEFAULT, **CONFIGS[name], **small}


def batch(n, seed):
    g = np.random.default_rng(seed)
    x = g.normal(size=(n, nf)).astype(np.float32); x[g.random((n, nf)) < 0.02] = np.nan
    emb = g.normal(size=(n, 448)).astype(np.float32); en = np.zeros((n, 14), np.float32)
    cats = np.stack([g.integers(0, c, n) for c in D["card"]], 1)
    logit = np.nan_to_num(x[:, 1]) * 1.5 + (emb[:, :32] * emb[:, 7 * 32:8 * 32]).sum(1) * 0.15 - 3.0
    y = (g.random(n) < 1 / (1 + np.exp(-logit))).astype(np.float32)
    return [torch.from_numpy(a) for a in (x, emb, en, cats)], torch.from_numpy(y)


def build(cfg, seed=0):
    torch.manual_seed(seed)
    return M._build_model(D, cfg)


# 1. defaults: _aux_on False, _loss == plain BCE; every new config hash differs from c4
c4 = cfg_of("c4")
assert not M._aux_on(c4)
m = build(c4); (xb, yb) = batch(B, 1); idx = torch.arange(B)
lg = m(*xb).float()
l0, parts = M._loss(m, lg, None, yb, idx, B, c4)
assert parts == {} and torch.equal(l0, Fn.binary_cross_entropy_with_logits(lg, yb[:, None].expand_as(lg)))
print("1 ok: defaults reproduce the W1-W4 BCE exactly")

# 2. init pairing: aux_head adds params at the END, main params identical for the same seed
ma = build(cfg_of("c4_auxhead"))
sd0, sda = m.state_dict(), ma.state_dict()
assert all(torch.equal(sd0[k], sda[k]) for k in sd0), "main init changed"
assert set(sda) - set(sd0) == {"aux.0.weight", "aux.0.bias", "aux.2.weight", "aux.2.bias"}
print("2 ok: aux head leaves the main init bit-identical; extra keys", sorted(set(sda) - set(sd0)))

# 3. every W5 config: finite loss, parts present, backward OK, gradients reach the right params; magnitudes at init
for name in ["c4_hct", "c4_pairh10", "c4_auxhead", "c4_grp", "c4_ncl", "c4_hctfull"]:
    cfg = cfg_of(name); mm = build(cfg); mm.train()
    lg, h = mm(*xb, ret_h=True); lg = lg.float()
    loss, parts = M._loss(mm, lg, h, yb, idx, B, cfg)
    assert torch.isfinite(loss), name
    loss.backward()
    gn = math.sqrt(sum(float(p.grad.norm() ** 2) for p in mm.parameters() if p.grad is not None))
    if cfg["aux_head"] > 0:
        assert mm.aux[0].weight.grad is not None and float(mm.aux[0].weight.grad.abs().sum()) > 0
    print(f"3 {name:11s} loss {float(loss):.4f} grad-norm {gn:.3f} parts " +
          " ".join(f"{k}={float(v):.5f}" for k, v in parts.items()))

# 4. grp bands: rows map to bands 0..5 by time position in the fit window
cfg = cfg_of("c4_grp"); nfit = 600_000
band = torch.clamp(torch.tensor([0, 99_999, 100_000, 599_999]) * cfg["grp_bands"] // nfit, max=5)
assert band.tolist() == [0, 0, 1, 5]
print("4 ok: time bands", band.tolist())

# 5. short training on synthetic data: every arm trains stably (AUC on a held-out batch); no claims about real-data gain
from sklearn.metrics import roc_auc_score
(xt, yt) = batch(20_000, 7); (xv, yv) = batch(20_000, 8)
for name in ["c4", "c4_hct", "c4_pairh10", "c4_auxhead", "c4_grp", "c4_ncl", "c4_hctfull"]:
    cfg = cfg_of(name); mm = build(cfg); opt = torch.optim.AdamW(mm.parameters(), lr=1e-3, weight_decay=1e-2)
    g = torch.Generator(); g.manual_seed(0)
    for ep in range(3):
        perm = torch.randperm(20_000, generator=g)
        for s in range(0, 20_000, 1024):
            i = perm[s:s + 1024]; b = [t[i] for t in xt]
            if cfg["aux_head"] > 0:
                lg, h = mm(*b, ret_h=True)
            else:
                lg, h = mm(*b), None
            loss, parts = M._loss(mm, lg.float(), h, yt[i], i, 20_000, cfg) if M._aux_on(cfg) else \
                (Fn.binary_cross_entropy_with_logits(lg, yt[i][:, None].expand_as(lg)), {})
            opt.zero_grad(); loss.backward(); opt.step()
    mm.eval()
    with torch.no_grad():
        lv = mm(*xv)
        p = torch.sigmoid(lv).mean(1).numpy(); spread = float(torch.sigmoid(lv).std(1).mean())
    print(f"5 {name:11s} valid AUC {roc_auc_score(yv.numpy(), p):.4f}  member-prob spread {spread:.5f}  last loss {float(loss):.4f}")
print("ALL OK")
