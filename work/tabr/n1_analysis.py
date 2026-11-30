"""N1 analysis (CPU, free): train/serve skew of the neighbour aggregates, where N1-XGB wins/loses on V2, blend weights.
Inputs: out/tabr/n1/V2/{user,video}.npy (N x 62: for k in (10,100): 30 neighbour means + mean sim), n1_va / ctrl_va.
Output: work/tabr/results/n1_analysis.json + printout."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
F, CUT = 1_150_000, 1_343_819
y = np.load(ROOT / "out/sid/y.npy").astype(np.int8); N = len(y); yv = y[F:]
gain = json.load(open(ROOT / "out/registry/n1_xgb/v2/n1.json"))["top_gain"]
base = json.load(open(Path(r"~/AppData/Local/Temp/claude/a8e85003227cc401/1a756e8c-b74e-4690-b838-fb5e6747b6a7/scratchpad/1771ead8__V2.json")))["top_gain"]
TOP = list(base)[:30]
cols = [f"{s}_k{k}_{c}" for s in ("user", "video") for k in (10, 100) for c in TOP + ["sim"]]
A = np.concatenate([np.load(ROOT / f"out/tabr/n1/V2/{s}.npy", mmap_mode="r") for s in ("user", "video")], 1)
assert A.shape[1] == len(cols), (A.shape, len(cols))
out = {}
rng = np.random.default_rng(0); fs = np.sort(rng.choice(F, 300_000, replace=False))
late = np.arange(F - 200_000, F)                              # last ~10 h of the fit window

# 1. similarity level (closeness of neighbours): fit vs late-fit vs valid
for s in ("user", "video"):
    for k in (10, 100):
        j = cols.index(f"{s}_k{k}_sim"); a = A[:, j]
        out[f"sim_{s}_k{k}"] = dict(fit=float(a[fs].mean()), late_fit=float(a[late].mean()), valid=float(a[F:].mean()),
                                   valid_h1=float(a[F:CUT].mean()), valid_h2=float(a[CUT:].mean()))
        print(f"mean sim {s} k{k}: fit {a[fs].mean():.4f} late-fit {a[late].mean():.4f} valid {a[F:].mean():.4f}")

# 2. univariate AUC of each n1 column on fit rows vs valid rows (skew of informativeness)
rows = []
for j, c in enumerate(cols):
    a = np.nan_to_num(A[:, j])
    af, av = roc_auc_score(y[fs], a[fs]), roc_auc_score(yv, a[F:])
    rows.append((c, abs(af - .5), abs(av - .5), gain.get("n1_" + c, 0.0)))
rows.sort(key=lambda r: -r[3])
print("\ncol | |AUC-.5| fit | valid | gain share")
for r in rows[:12]:
    print(f"{r[0]:32s} {r[1]:.4f} {r[2]:.4f} {r[3]:.4f}")
out["univariate"] = [dict(col=r[0], fit=r[1], valid=r[2], gain=r[3]) for r in rows]
drop = np.mean([r[1] - r[2] for r in rows]); out["mean_univariate_drop"] = float(drop)
print(f"mean |AUC-.5| fit - valid over 124 cols: {drop:+.4f}")
# control: same comparison for the raw own-row columns (does informativeness drop fit->valid anyway?)
M = json.load(open(ROOT / "out/sid/eda_artifacts.json"))["NUM_COLS"]; X = np.load(ROOT / "out/sid/tr_num.npy", mmap_mode="r")
own = []
for c in TOP:
    if c in M:
        a = np.nan_to_num(np.asarray(X[:, M.index(c)], dtype=np.float64))
        own.append((c, abs(roc_auc_score(y[fs], a[fs]) - .5), abs(roc_auc_score(yv, a[F:]) - .5)))
print(f"own-row raw top cols: mean |AUC-.5| fit - valid {np.mean([o[1]-o[2] for o in own]):+.4f} (n={len(own)})")
out["own_univariate_drop"] = float(np.mean([o[1] - o[2] for o in own]))

# 3. where N1 wins / loses on V2
pn = np.load(ROOT / "out/tabr/n1/V2/n1_va.npy").astype(np.float64); pc = np.load(ROOT / "out/tabr/n1/V2/ctrl_va.npy").astype(np.float64)
t = np.load(ROOT / "out/sid/tr_tms.npy").astype(np.float64) / 3.6e6; hv = t[F:] - t[F - 1]
seg = {}
for lo, hi in ((0, 2), (2, 4), (4, 6), (6, 9), (9, 14)):
    m = (hv >= lo) & (hv < hi)
    if m.sum() > 1000 and 0 < yv[m].mean() < 1:
        seg[f"h{lo}-{hi}"] = dict(n=int(m.sum()), d=float(roc_auc_score(yv[m], pn[m]) - roc_auc_score(yv[m], pc[m])))
simv = A[F:, cols.index("video_k10_sim")]
for q0, q1 in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.0)):
    lo, hi = np.quantile(simv, [q0, q1]); m = (simv >= lo) & (simv <= hi)
    seg[f"video_sim_q{q0:.1f}-{q1:.1f}"] = dict(n=int(m.sum()), d=float(roc_auc_score(yv[m], pn[m]) - roc_auc_score(yv[m], pc[m])))
print("\nN1 - ctrl AUC by segment:"); [print(f"  {k:22s} n={v['n']:7d} {v['d']:+.5f}") for k, v in seg.items()]
out["segments"] = seg
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
out["corr_logit_n1_ctrl"] = float(np.corrcoef(lg(pn), lg(pc))[0, 1]); print("logit corr N1 vs ctrl", out["corr_logit_n1_ctrl"])
(ROOT / "work/tabr/results/n1_analysis.json").write_text(json.dumps(out, indent=1))

# 4. neighbour time gap, fit vs valid queries (sample of 3000 each, video space, top-10, same +-4 h rule as the run)
import torch
E = np.load(ROOT / "out/sid/tr_emb.npy", mmap_mode="r")
Av = np.nan_to_num(np.asarray(E[:, 224:448], dtype=np.float32)); smp = np.random.default_rng(0).choice(F, 200_000, replace=False)
mu = Av[smp].mean(0); _, _, vt = np.linalg.svd(Av[smp] - mu, full_matrices=False)
Z = (Av - mu) @ vt[:32].T; Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8; Zb = torch.tensor(Z[:F]); tb = torch.tensor(t[:F])
gap = {}
for name, q in (("fit", np.sort(rng.choice(F, 3000, replace=False))), ("valid", np.sort(rng.choice(np.arange(F, N), 3000, replace=False)))):
    ds = []
    for c in range(0, len(q), 200):
        qq = q[c:c + 200]; sim = torch.tensor(Z[qq]) @ Zb.T; tq = torch.tensor(t[qq])
        sim[(tb[None, :] >= tq[:, None] - 4) & (tb[None, :] <= tq[:, None] + 4)] = -9
        idx = torch.topk(sim, 10, dim=1).indices; ds.append((tq[:, None] - tb[idx]).numpy())   # + = neighbour older
    d = np.concatenate(ds)
    gap[name] = dict(median_abs_h=float(np.median(np.abs(d))), frac_future=float((d < 0).mean()), p10_abs_h=float(np.quantile(np.abs(d), .1)))
    print(f"neighbour time gap {name}: median |dt| {gap[name]['median_abs_h']:.1f} h, p10 {gap[name]['p10_abs_h']:.1f} h, future {gap[name]['frac_future']:.2f}")
out["time_gap"] = gap
(ROOT / "work/tabr/results/n1_analysis.json").write_text(json.dumps(out, indent=1))
