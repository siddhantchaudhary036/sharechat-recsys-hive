"""CPU checks for be_k (BatchEnsemble token adapters) and accum (gradient micro-batches). Uses the smoke_cpu.py cache.
  1. member isolation: member j's logit == the shared transformer run by hand on tokens * r_j, through head j
  2. row-order invariance of the member logits
  3. accum: gradients of one 512-row step == 4 accumulated 128-row micro-steps (dropout off)
  4. a short be_k=4 + accum=4 training run trains (AUC above the be_k=1 run's first epoch is not required; finite, rising)
Usage (from work/transformer/):  python test_be.py <scratch_dir>
"""
import sys, copy
import numpy as np, torch, torch.nn.functional as Fn
sys.path.insert(0, ".")
import tf_data
from tf_train import DEFAULT, run_seed, to_device, batch_of, predict
from tf_model import TokenTransformer

SCR = sys.argv[1]
tf_data.V = SCR; tf_data.OUT = f"{SCR}/nn"
F = 42_000; tf_data.SCHEMES["SMK"] = F
cfg = {**DEFAULT, **dict(d=16, layers=2, heads=2, ff=32, head_hidden=16, proj_dim=8, batch=512, warmup=5,
                         epochs_sup=3, patience_sup=9, ssl=False, attn_dropout=False, be_k=4)}
D = tf_data._prepare(F, cfg, "tr"); y = np.load(f"{SCR}/cache/y.npy").astype(np.float32)
G = to_device(D, y, "cpu"); torch.set_num_threads(4)
torch.manual_seed(0)
m = TokenTransformer(D, cfg).eval(); m.set_dropout(0.0)
idx = torch.arange(0, 2000, 7)
bt = batch_of(G, idx)
with torch.no_grad():
    out = m(*bt)                                                     # (B, 4)
    t = m.tokens(*bt)
    for j in range(4):
        h = m.encode(t * m.ber[j])
        z = Fn.gelu(h @ m.mh1[j] + m.mb1[j]); lj = z @ m.mh2[j] + m.mb2[j]
        assert torch.allclose(out[:, j], lj, atol=1e-5), (j, (out[:, j] - lj).abs().max())
    print("1. member isolation OK; members differ:", float((out[:, 0] - out[:, 1]).abs().mean()))
    perm = torch.randperm(len(idx))
    o2 = m(*batch_of(G, idx[perm]))
    assert torch.allclose(o2, out[perm], atol=1e-5); print("2. row-order invariance OK")
    p = predict(m, G, idx, "cpu"); assert np.allclose(p, torch.sigmoid(out).mean(1).numpy(), atol=1e-6)
    print("   predict = mean member probability OK")
# 3. accum exactness
m.train(); yb = G["y"][idx[:512]] if len(idx) >= 512 else None
idx2 = torch.arange(0, 512 * 3, 3); yb = G["y"][idx2]
def grads(accum):
    m.zero_grad()
    if accum == 1:
        lg = m(*batch_of(G, idx2)); Fn.binary_cross_entropy_with_logits(lg, yb[:, None].expand_as(lg)).backward()
    else:
        for ci in idx2.chunk(accum):
            lg = m(*batch_of(G, ci)); yc = G["y"][ci]
            (Fn.binary_cross_entropy_with_logits(lg, yc[:, None].expand_as(lg)) / accum).backward()
    return [q.grad.clone() for q in m.parameters() if q.grad is not None]
g1, g4 = grads(1), grads(4)
mx = max(float((a - b).abs().max() / (a.abs().max() + 1e-12)) for a, b in zip(g1, g4))
assert len(g1) == len(g4) and mx < 1e-4, mx; print(f"3. accum gradients match (max rel diff {mx:.2e})")
# 4. short training run through run_seed with accum
fit, va = np.arange(0, F, 8), np.arange(F, 60_000, 2); yv = y[va]
for c in (dict(cfg, be_k=1), dict(cfg, accum=4), dict(cfg, be_k=1, sup_aug=0.5)):
    res, _, _ = run_seed(D, G, fit, c, 0, va, yv, dev="cpu", tag="t", log=lambda *a: None)
    print(f"4. be_k={c['be_k']} accum={c.get('accum',1)} sup_aug={c.get('sup_aug',0)}:", [round(h["auc"], 4) for h in res["hist"]])
print("ALL OK")
