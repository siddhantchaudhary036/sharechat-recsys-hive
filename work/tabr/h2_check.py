"""Screen gate for the fixed TabR leg (tabr2): honest H2 Caruana = select weights on K3-fold preds rows [1.0M, 1.15M),
score on V2-fold preds rows [1.15M, N). Same Caruana as work/merge/caruana.py (copied, not imported: that script runs
on import). Legs from work/merge/legs.json + tabr2 = logit bag of the screen's seeds at the fixed epoch 5.
Gate (declared before the result): base4 + tabr2 must beat base4 by >= +0.0002 on H2 to continue to 4 folds x 6 seeds.
Usage: python h2_check.py [epoch=5]
"""
import glob, json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
EP = int(sys.argv[1]) if len(sys.argv) > 1 else 5
START = {"K3": 1_000_000, "V2": 1_150_000}
y = np.load(ROOT / "out/sid/y.npy").astype(np.int8); N = len(y)
SPEC = json.loads((ROOT / "work/merge/legs.json").read_text())


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def load(leg, f):
    if leg == "tabr2":
        files = sorted(glob.glob(str(ROOT / f"out/tabr/screen/A3/{f}/s*_ep{EP}_va.npy")))
        assert files, f"tabr2 {f}: no preds"; return np.mean([logit(np.load(p)) for p in files], 0), len(files)
    zs, ws = [], []
    for pat, w in SPEC[leg]["fold"]:
        for p in sorted(ROOT.glob(pat.format(f=f))): zs.append(logit(np.load(p))); ws.append(w)
    assert zs, (leg, f); return sum(w * z for w, z in zip(ws, zs)) / sum(ws), len(zs)


def caruana(preds, yy, steps=60):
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


LEGS = ["xgb", "cb", "nn", "tf", "dcn", "dcn2", "tabr", "tabr2"]
P, nfiles = {}, {}
for f in START:
    P[f] = {}
    for l in LEGS:
        P[f][l], nfiles[(l, f)] = load(l, f); assert len(P[f][l]) == N - START[f], (l, f, len(P[f][l]))
print("tabr2 seeds per fold:", {f: nfiles[("tabr2", f)] for f in START}, "epoch", EP)
for f in START:
    print(f"{f} solo: " + " ".join(f"{l} {roc_auc_score(y[START[f]:], P[f][l]):.5f}" for l in LEGS))
print("V2 logit corr tabr2 vs: " + " ".join(f"{l} {np.corrcoef(P['V2']['tabr2'], P['V2'][l])[0,1]:.4f}" for l in LEGS[:-1]))

sel = {l: p[:150_000] for l, p in P["K3"].items()}; ys = y[1_000_000:1_150_000]
ev = P["V2"]; ye = y[1_150_000:]
res = {}
for name, legs in {"base4": ["xgb", "cb", "nn", "tf"], "base4+tabr": ["xgb", "cb", "nn", "tf", "tabr"],
                   "base4+tabr2": ["xgb", "cb", "nn", "tf", "tabr2"],
                   "7leg_old": ["xgb", "cb", "nn", "tf", "dcn", "dcn2", "tabr"],
                   "7leg_tabr2": ["xgb", "cb", "nn", "tf", "dcn", "dcn2", "tabr2"]}.items():
    cnt = caruana({l: sel[l] for l in legs}, ys); tot = sum(cnt.values()); w = {l: cnt[l] / tot for l in legs}
    a = roc_auc_score(ye, sum(w[l] * ev[l] for l in legs if w[l] > 0))
    res[name] = dict(auc=a, w=w)
    print(f"H2 {name:12s} {a:.5f}  w " + " ".join(f"{l}={w[l]:.2f}" for l in legs if w[l] > 0))
g = res["base4+tabr2"]["auc"] - res["base4"]["auc"]
print(f"GATE base4+tabr2 vs base4: {g:+.5f} -> {'PASS' if g >= 0.0002 else 'FAIL'} (bar +0.0002); "
      f"7leg_tabr2 vs 7leg_old {res['7leg_tabr2']['auc'] - res['7leg_old']['auc']:+.5f}")
json.dump(dict(epoch=EP, res=res, gate=g), open(ROOT / "work/tabr/results/h2_check.json", "w"), indent=1)
