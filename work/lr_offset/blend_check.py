"""V2 verdict for the LR-offset leg (CPU, free). Same protocol as work/tabr/v2arm_check.py:
Caruana picks weights on V2 rows [1.15M, 1,343,819), scores on [1,343,819, N).
Reports: solo V2 AUC vs control 1771ead8 (0.84100), paired seeds, corr with xgb, and the blend gain for
  base4 + lrm (added), base4 with xgb SWAPPED for lrm (does the offset leg replace the champion XGB?),
  pool (every legs.json leg with V2 preds) + lrm, pool swap.
Also: where the offset leg wins/loses (hour after fit end, offset-logit quintile, top author vs rest).
Usage: python blend_check.py out/lr_offset/V2   (dir with lrm_va.npy, s0_va.npy, s1_va.npy, lrm.json)"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work/tabr"))
D = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "out/lr_offset/V2")
SPEC = json.loads((ROOT / "work/merge/legs.json").read_text())
y = np.load(ROOT / "out/sid/y.npy").astype(np.int8); S = 1_150_000; CUT = 1_343_819; M = CUT - S
ya, yb, yv = y[S:CUT], y[CUT:], y[S:]


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def caruana(preds, yy, steps=60):                       # copy of work/tabr/v2arm_check.caruana
    cnt = {l: 0 for l in preds}
    b = max(preds, key=lambda l: roc_auc_score(yy, preds[l])); cnt[b] = 1; cur = preds[b].copy(); k = 1; hist = []
    for _ in range(steps):
        cand = {l: roc_auc_score(yy, (cur * k + preds[l]) / (k + 1)) for l in preds}
        l = max(cand, key=cand.get); cur = (cur * k + preds[l]) / (k + 1); k += 1; hist.append((l, cand[l]))
    run = {l: 0 for l in preds}; run[b] = 1; best, best_cnt = roc_auc_score(yy, preds[b]), dict(run)
    for l, a in hist:
        run[l] += 1
        if a > best + 1e-7: best, best_cnt = a, dict(run)
    return best_cnt


def leg(name):
    zs, ws = [], []
    for pat, w in SPEC[name]["fold"]:
        for p in sorted(ROOT.glob(pat.format(f="V2"))): zs.append(logit(np.load(p))); ws.append(w)
    return sum(w * z for w, z in zip(ws, zs)) / sum(ws) if zs else None


def blend(P):
    cnt = caruana({l: p[:M] for l, p in P.items()}, ya); t = sum(cnt.values()); w = {l: c / t for l, c in cnt.items() if c}
    return float(roc_auc_score(yb, sum(w[l] * P[l][M:] for l in w))), w


z = logit(np.load(D / "lrm_va.npy")); seeds = [roc_auc_score(yv, logit(np.load(D / f"s{s}_va.npy"))) for s in (0, 1)]
L = {k: leg(k) for k in SPEC}; L = {k: v for k, v in L.items() if v is not None}
ctrl = L["xgb"]; out = dict(solo=float(roc_auc_score(yv, z)), seeds=[float(s) for s in seeds],
                            ctrl=float(roc_auc_score(yv, ctrl)), corr_xgb=float(np.corrcoef(z, ctrl)[0, 1]))
out["d_solo"] = out["solo"] - out["ctrl"]
# halves (the blend protocol's score half alone, so solo and blend deltas are on the same rows)
out["solo_h2"] = float(roc_auc_score(yb, z[M:])); out["ctrl_h2"] = float(roc_auc_score(yb, ctrl[M:]))
print(f"solo V2 {out['solo']:.5f} (seeds {seeds[0]:.5f} {seeds[1]:.5f}) vs ctrl {out['ctrl']:.5f}: {out['d_solo']:+.5f} | "
      f"half2 {out['solo_h2'] - out['ctrl_h2']:+.5f} | corr(logit) with xgb {out['corr_xgb']:.4f}")
base4 = {k: L[k] for k in ("xgb", "cb", "nn", "tf")}
runs = {"base4": base4, "base4+lrm": {**base4, "lrm": z}, "base4 swap": {**{k: v for k, v in base4.items() if k != "xgb"}, "lrm": z},
        "pool": dict(L), "pool+lrm": {**L, "lrm": z}, "pool swap": {**{k: v for k, v in L.items() if k != "xgb"}, "lrm": z}}
out["blend"] = {}
for k, P in runs.items():
    a, w = blend(P); out["blend"][k] = dict(auc=a, w=w)
    print(f"{k:11s} {a:.6f}  " + " ".join(f"{l}={v:.2f}" for l, v in sorted(w.items(), key=lambda x: -x[1])))
for k, ref in (("base4+lrm", "base4"), ("base4 swap", "base4"), ("pool+lrm", "pool"), ("pool swap", "pool")):
    out["blend"][k]["d"] = out["blend"][k]["auc"] - out["blend"][ref]["auc"]; print(f"  {k} - {ref}: {out['blend'][k]['d']:+.6f}")
# segments: where does the offset leg win / lose vs the control?
t = np.load(ROOT / "out/sid/tr_tms.npy").astype(np.float64) / 3.6e6; hv = t[S:] - t[S - 1]
s_off = np.load(ROOT / "out/lr_offset/lr_logit_tr.npy")[S:]
seg = {}
for lo, hi in ((0, 2), (2, 4), (4, 6), (6, 9), (9, 14)):
    m = (hv >= lo) & (hv < hi)
    if m.sum() > 1000: seg[f"h{lo}-{hi}"] = dict(n=int(m.sum()), d=float(roc_auc_score(yv[m], z[m]) - roc_auc_score(yv[m], ctrl[m])))
qs = np.quantile(s_off, [0, .2, .4, .6, .8, 1])
for i in range(5):
    m = (s_off >= qs[i]) & (s_off <= qs[i + 1])
    seg[f"offset_q{i}"] = dict(n=int(m.sum()), rate=float(yv[m].mean()), d=float(roc_auc_score(yv[m], z[m]) - roc_auc_score(yv[m], ctrl[m])))
out["segments"] = seg; print("lrm - ctrl by segment:"); [print(f"  {k:10s} n={v['n']:7d} {v['d']:+.5f}") for k, v in seg.items()]
(ROOT / "work/lr_offset/results").mkdir(parents=True, exist_ok=True)
(ROOT / "work/lr_offset/results/blend_check.json").write_text(json.dumps(out, indent=1))
