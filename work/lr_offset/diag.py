"""Why does the LR offset hurt? (CPU, free). On V2 rows:
- slope of the champion XGB logit on the LR logit s (how much of s does the champion actually 'use'?);
- corr(trees-only part of lrm, s): negative = the trees spend capacity undoing the offset;
- post-hoc offset scale c: logit = trees + c*s, c picked on V2 half 1, scored on half 2 (diagnostic only, trees were
  fit with c = 1, so this understates what a c-scaled offset would do if trained that way);
- tails: lrm - ctrl AUC within |s| deciles; top gain of the offset booster vs control."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]; S, CUT = 1_150_000, 1_343_819; M = CUT - S
y = np.load(ROOT / "out/sid/y.npy").astype(np.int8); yv = y[S:]; ya, yb = y[S:CUT], y[CUT:]
lg = lambda p: np.log(np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7) / (1 - np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)))
s_all = np.load(ROOT / "out/lr_offset/V2/lr.npz")["s"].astype(np.float64); s = s_all[S:]
zc = lg(np.load(ROOT / "out/sid/blend_preds/results__CV__1771ead8__V2_va.npy")); zl = lg(np.load(ROOT / "out/lr_offset/V2/lrm_va.npy"))
t = zl - s; out = {}
A = np.vstack([s, np.ones_like(s)]).T
out["slope_ctrl_on_s"] = float(np.linalg.lstsq(A, zc, rcond=None)[0][0]); out["corr_ctrl_s"] = float(np.corrcoef(zc, s)[0, 1])
out["corr_trees_s"] = float(np.corrcoef(t, s)[0, 1]); out["slope_trees_on_s"] = float(np.linalg.lstsq(A, t, rcond=None)[0][0])
out["std_s"], out["std_trees"], out["std_ctrl"] = float(s.std()), float(t.std()), float(zc.std())
out["corr_lrm_ctrl"] = float(np.corrcoef(zl, zc)[0, 1])
# fit-side: champion is not available on fit rows; report the LR offset spread on fit vs valid
out["s_fit_mean_std"] = [float(s_all[:S].mean()), float(s_all[:S].std())]; out["s_v2_mean_std"] = [float(s.mean()), float(s.std())]
sc = {}
for c in (0.0, 0.25, 0.5, 0.75, 1.0):
    z = t + c * s; sc[c] = dict(h1=float(roc_auc_score(ya, z[:M])), h2=float(roc_auc_score(yb, z[M:])))
cb = max(sc, key=lambda c: sc[c]["h1"]); out["scale"] = sc; out["scale_pick_h1"] = cb
out["ctrl_h2"] = float(roc_auc_score(yb, zc[M:])); out["lrm_h2"] = sc[1.0]["h2"]
dec = {}; q = np.quantile(np.abs(s - np.median(s)), np.linspace(0, 1, 11))
qs = np.quantile(s, np.linspace(0, 1, 11))
for i in range(10):
    m = (s >= qs[i]) & (s <= qs[i + 1])
    dec[f"s_d{i}"] = dict(n=int(m.sum()), rate=float(yv[m].mean()), s_mean=float(s[m].mean()),
                          d=float(roc_auc_score(yv[m], zl[m]) - roc_auc_score(yv[m], zc[m])),
                          calib_ctrl=float((1 / (1 + np.exp(-zc[m]))).mean()), calib_lrm=float((1 / (1 + np.exp(-zl[m]))).mean()))
out["s_deciles"] = dec
g = json.load(open(ROOT / "out/lr_offset/V2/s0.json"))["top_gain"]
out["lrm_top_gain"] = dict(list(g.items())[:15])
out["lrm_gain_on_dots_biases"] = float(sum(v for k, v in g.items() if k.startswith("xdot_") or k in [f"feature{i}" for i in list(range(33, 40)) + list(range(47, 54))]))
print(json.dumps(out, indent=1))
(ROOT / "work/lr_offset/results/diag.json").write_text(json.dumps(out, indent=1))
