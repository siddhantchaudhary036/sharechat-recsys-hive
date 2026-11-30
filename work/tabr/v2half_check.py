"""V2-only protocol version (Siddhant 00:45): Caruana picks weights on V2 rows [1.15M, 1,343,819), scores on
[1,343,819, N). Otherwise identical to h2_check.py. Original docstring:
Screen gate for the fixed TabR leg (tabr2): honest H2 Caruana = select weights on K3-fold preds rows [1.0M, 1.15M),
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
P = {l: load(l, "V2")[0] for l in LEGS}
M = 1_343_819 - START["V2"]; ya, yb = y[START["V2"]:1_343_819], y[1_343_819:]
res = {}
for name, L in {"base4": LEGS[:4], "base4+tabr": LEGS[:4] + ["tabr"], "base4+tabr2": LEGS[:4] + ["tabr2"]}.items():
    cnt = caruana({l: P[l][:M] for l in L}, ya); tot = sum(cnt.values()); w = {l: cnt[l] / tot for l in L}
    a = roc_auc_score(yb, sum(w[l] * P[l][M:] for l in L if w[l] > 0)); res[name] = dict(auc=a, w=w)
    print(f"V2-half {name:12s} {a:.5f}  w " + " ".join(f"{l}={w[l]:.2f}" for l in L if w[l] > 0))
print(f"base4+tabr2 vs base4: {res['base4+tabr2']['auc'] - res['base4']['auc']:+.5f} (keep bar +0.0003)")
json.dump(dict(epoch=EP, res=res), open(ROOT / "work/tabr/results/v2half_check.json", "w"), indent=1)
