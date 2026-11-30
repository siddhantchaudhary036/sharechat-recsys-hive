"""CPU test of NN2 "PairTower" (arch="pairtower") in nn_modal.py.

  python test_pairtower_cpu.py <dir with cache/ + nn/cache/ from test_kaggle_local.py>

A. synthetic: rank-Gauss vs an exact numpy reference (incl. tied quantiles and NaN), shapes, gate starts at 1, InfoNCE vs a
   naive loop (logQ + same-item / same-user masks), finite gradients reaching every parameter, defaults untouched.
B. tiny real slice: prep (ids, logQ, per-vector embedding scale), train 2 epochs with InfoNCE + checkpoint resume,
   saved weights reproduce the predictions, train_fold runs c5 + 2 PairTower arms in one process (prep reuse).
"""
import os, sys, json, math, shutil, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
T = os.path.abspath(sys.argv[1])
os.environ.update(NN_LOCAL="1", NN_V=T, NN_RAW=f"{T}/raw", NN_OUT=f"{T}/nn", NN_XCACHE=f"{T}/nn/cache",
                  NN_SCHEMES=json.dumps({"V2": 20000, "FULL": None}))
import torch, torch.nn.functional as Fn
from scipy.special import erfinv
import nn_modal as M
from configs import CONFIGS
from sklearn.metrics import roc_auc_score

torch.set_num_threads(4)
SMALL = dict(width=64, pt_tw=64, pt_heads=4, pt_hd=16, epochs=2, seeds=[0], warmup=10)


def cfg_of(name, **kw):
    return {**M.DEFAULT, **CONFIGS[name], **SMALL, **kw}


# ---------------------------------------------------------------- A. synthetic
rng = np.random.default_rng(0)
names = [f"feature{i}" for i in [2, 3, 33, 34, 35, 36, 37, 38, 39, 47, 48, 49, 50, 51, 52, 53, 313, 314, 400, 622, 700]] + ["age57_d"]
nf, nb, B = len(names), 64, 512
Xfit = rng.normal(size=(5000, nf)).astype(np.float32)
Xfit[:, 1] = np.where(rng.random(5000) < 0.5, 0.0, np.abs(Xfit[:, 1]))          # column 1: 50% point mass at 0
edges = np.quantile(Xfit, np.linspace(0, 1, nb + 1), axis=0).T.astype(np.float32)
D = dict(edges=edges, miss_idx=np.array([0, 4]), card=[5, 7], names=names)
cfg = cfg_of("pt_l01")
torch.manual_seed(0)
model = M._build_model(D, cfg)

# A1 rank-Gauss
x = rng.normal(size=(B, nf)).astype(np.float32); x[:, 1] = np.where(rng.random(B) < 0.5, 0.0, np.abs(x[:, 1]))
x[3, 5] = np.nan
z = model.rg(torch.from_numpy(x)).numpy()
lev = np.linspace(0, 1, nb + 1)
for j in [0, 2, 7]:
    cdf = np.clip(np.interp(x[:, j], edges[j], lev), 1e-3, 1 - 1e-3)
    ref = math.sqrt(2) * erfinv(2 * cdf - 1); ok = ~np.isnan(x[:, j])
    assert np.allclose(z[ok, j], ref[ok], atol=2e-4), (j, np.abs(z[ok, j] - ref[ok]).max())
zero = x[:, 1] == 0
n_tied = int((edges[1] == 0).sum())                     # tied edges at the point mass -> middle of the CDF jump
mid = ((n_tied - 1) / 2) / nb
assert np.allclose(z[zero, 1], math.sqrt(2) * erfinv(2 * mid - 1), atol=1e-4), (z[zero, 1][:3], n_tied)
assert z[3, 5] == 0.0 and np.isfinite(z).all()
o = np.argsort(x[:, 1]); assert (np.diff(z[o, 1]) >= -1e-6).all(), "rank-Gauss must be monotone"
print(f"A1 rank-Gauss: matches numpy (max err < 2e-4), point mass at 0 ({n_tied} tied edges) -> {z[zero, 1][0]:.3f}, NaN -> 0")

# A2 shapes, gate == 1 at init, normalised tower outputs
xb = torch.from_numpy(x); eb = torch.randn(B, 448); en = torch.zeros(B, 14); en[:5, 3] = 1; eb[:5, 96:128] = 0
cb = torch.stack([torch.randint(0, c, (B,)) for c in D["card"]], 1)
out, (zu, zv) = model(xb, eb, en, cb, ret_h=True)
assert out.shape == (B, 1) and zu.shape == zv.shape == (B, cfg["pt_heads"] * cfg["pt_hd"])
assert torch.allclose(zu.norm(dim=1), torch.ones(B), atol=1e-5) and torch.allclose(zv.norm(dim=1), torch.ones(B), atol=1e-5)
assert float(model.gate.weight.abs().max()) == 0 and float(model.gate.bias.abs().max()) == 0
assert model.r[30 - 26, 46 - 40].eq(1).all() and model.r[0, 1].eq(0.1).all()
print(f"A2 shapes ok: logit {tuple(out.shape)}, towers {tuple(zu.shape)}, params {sum(p.numel() for p in model.parameters()):,}")

# A3 InfoNCE vs a naive loop
n = 64
yb = (torch.rand(n) < 0.4).float(); idx = torch.arange(n)
Gs = dict(item=torch.randint(0, 20, (n,)), user=torch.randint(0, 30, (n,)), lq_item=torch.randn(n), lq_user=torch.randn(n))
Gs["item"][5] = -1; Gs["item"][6] = -1                          # nulls never count as "same item"
a, b = Fn.normalize(torch.randn(n, 16), dim=1), Fn.normalize(torch.randn(n, 16), dim=1)
got = float(M._nce(a, b, yb, idx, Gs, 0.07))
tot = 0.0; P = [i for i in range(n) if yb[i] > 0.5]
for dirn in ("ui", "iu"):
    for i in P:
        lg, tgt = [], None
        for j in range(n):
            if j != i and ((Gs["item"][i] == Gs["item"][j] and Gs["item"][i] >= 0) or Gs["user"][i] == Gs["user"][j]):
                continue
            s = float(a[i] @ b[j] if dirn == "ui" else b[i] @ a[j]) / 0.07 - float((Gs["lq_item"] if dirn == "ui" else Gs["lq_user"])[j])
            if j == i:
                tgt = len(lg)
            lg.append(s)
        lg = np.array(lg); tot += -(lg[tgt] - (lg.max() + np.log(np.exp(lg - lg.max()).sum()))) / len(P)
ref = tot / (2 * math.log(n))
assert abs(got - ref) < 1e-4, (got, ref)
Gs1 = dict(Gs, item=torch.zeros(n, dtype=torch.long))           # one item everywhere -> only the target survives -> 0
assert abs(float(M._nce(a, b, yb, idx, Gs1, 0.07))) < 1e-6
print(f"A3 InfoNCE == naive loop ({got:.5f} vs {ref:.5f}); all-same-item batch -> 0")

# A4 gradients through the full loss reach every parameter
model.train()
yb = (torch.rand(B) < 0.35).float(); Gb = dict(item=torch.randint(0, 50, (B,)), user=torch.randint(0, 200, (B,)),
                                              lq_item=torch.full((B,), -3.0), lq_user=torch.full((B,), -5.0))
lg, h = model(xb, eb, en, cb, ret_h=True)
loss, parts = M._loss(model, lg.float(), h, yb, torch.arange(B), B, cfg, Gb)
loss.backward()
missing = [nm for nm, p in model.named_parameters() if p.grad is None]
assert not missing, missing
assert all(torch.isfinite(p.grad).all() for p in model.parameters()) and "nce" in parts
print(f"A4 loss {float(loss):.4f} (bce {float(parts['bce']):.4f}, nce {float(parts['nce']):.4f}); grads finite on all params")

# A5 defaults untouched
c5 = {**M.DEFAULT, **CONFIGS["c5"]}
assert not M._aux_on(c5) and not M._wants_h(c5) and not M._aux_on(cfg_of("pt_l0")) and M._aux_on(cfg) and M._wants_h(cfg)
print("A5 c5 / pt_l0 stay on the plain-BCE path; pt_l01 turns InfoNCE on")

# ---------------------------------------------------------------- B. tiny real slice
y = np.load(f"{T}/cache/y.npy").astype(np.float32)
F = 20000
cfg = cfg_of("pt_l01")
Dr = M._prepare(F, cfg, "tr")
for k in ("item", "user", "lq_item", "lq_user"):
    assert k in Dr and len(Dr[k]) == len(y) and np.isfinite(Dr[k] if k.startswith("lq") else 0).all()
null = np.load(f"{T}/cache/tr_embnull.npy").astype(bool)
E3 = Dr["Emb"].reshape(len(y), 14, 32)
assert np.abs(E3[null]).max() == 0, "null vectors must stay exactly 0 under emb_scale=vec"
rms = [float(np.sqrt((E3[:F][~null[:F, v], v] ** 2).mean())) for v in range(14) if (~null[:F, v]).any()]
assert all(abs(r - 1) < 0.05 for r in rms), rms
print(f"B1 prep: {Dr['X'].shape[1]} numeric inputs, edges {Dr['edges'].shape}, item/user logQ ok, null vectors 0, "
      f"per-vector RMS {min(rms):.3f}..{max(rms):.3f}")
G = M._to_gpu(Dr, y)
fit, va = np.arange(F), np.arange(F, len(y))
ck = f"{T}/nn/pt_resume.pt"
for p in [ck] + [ck.replace(".pt", f"_ep{e}.npy") for e in (1, 2)]:
    if os.path.exists(p):
        os.remove(p)
ra, pa, ma = M._run_seed(Dr, G, fit, cfg, 0, 2, va, y[va], tag="pt straight")
assert "l_nce" in ra["hist"][0] and all(np.isfinite(h["loss"]) for h in ra["hist"])
_, _, _ = M._run_seed(Dr, G, fit, cfg, 0, 1, va, y[va], tag="pt part1", ckpt=ck)
rb, pb, mb = M._run_seed(Dr, G, fit, cfg, 0, 2, va, y[va], tag="pt resumed", ckpt=ck)
assert np.array_equal(pa, pb), f"resume not bit-identical: {np.abs(pa - pb).max()}"
assert os.path.exists(ck.replace(".pt", "_ep2.npy"))
print(f"B2 train: auc by epoch {[round(h['auc'], 4) for h in ra['hist']]}, l_nce {[round(h['l_nce'], 3) for h in ra['hist']]}; resume bit-identical")
wp = f"{T}/nn/pt_model.pt"
M._save_weights(wp, mb, Dr, cfg)
ml, meta = M._load_weights(wp, "cpu")
pl = M._predict(ml, G, torch.from_numpy(va))
pm = M._predict(mb, G, torch.from_numpy(va))
a1, a2 = roc_auc_score(y[va], pm), roc_auc_score(y[va], pl)
assert abs(a1 - a2) < 2e-4 and np.abs(pl - pm).max() < 2e-3, (a1, a2, np.abs(pl - pm).max())
print(f"B3 saved weights: {os.path.getsize(wp) / 1e6:.1f} MB, reload auc {a2:.5f} vs trained {a1:.5f}, max |dp| {np.abs(pl - pm).max():.1e}")

# B4 train_fold integration: c5, then two PairTower arms sharing one prepared fold
M._PREP.clear()
shutil.rmtree(f"{T}/nn/results/PTT", ignore_errors=True); shutil.rmtree(f"{T}/nn/ckpt/PTT", ignore_errors=True)
small_c5 = dict(k=4, width=64, epochs=1, seeds=[0], warmup=10)
for nm, over in (("c5", small_c5), ("pt_l0", dict(SMALL, epochs=1)), ("pt_l01", dict(SMALL, epochs=1))):
    r = M.train_fold({**CONFIGS[nm], **over, "name": nm, "wave": "PTT", "fold": "V2"})
    assert r["status"] == "ok", r.get("error")
    ck_dir = f"{T}/nn/ckpt/PTT/{nm}__V2"
    assert any(f.endswith("_model.pt") for _, _, fs in os.walk(ck_dir) for f in fs), "weights not saved"
    print(f"B4 train_fold {nm}: auc {r['auc']:.4f} n_inputs {r['n_inputs']} minutes {r['minutes']:.2f}")
print("ALL OK")
