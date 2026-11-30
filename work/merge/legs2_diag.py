"""merge-2 diagnostics after work/merge/results/caruana_7leg.json exists (CPU only).
1. Leave-one-leg-out on the 7-leg blend: final V2-Caruana weights, the dropped leg removed and the rest renormalised,
   4-fold mean AUC.
2. TabM seeds: on V2 only, swap the 2-seed c5 leg for the 4-seed bag (c5 seeds 0,1 + W10 c5_s23 seeds 2,3, fixed E4)
   and re-run Caruana on V2. Does the stronger TabM take weight from the small legs?
Usage (repo root): python work/merge/legs2_diag.py
"""
import sys, json
import numpy as np
from sklearn.metrics import roc_auc_score as A

LEGS = ["xgb", "cb", "nn", "tf", "dcn", "dcn2", "tabr"]
sys.argv = ["caruana.py", ",".join(LEGS), "unused.json"]
src = open("work/merge/caruana.py").read().split("out = {")[0]          # loaders + caruana(), no run
g = {"__file__": "work/merge/caruana.py"}; exec(src, g)
P, y, blend, caruana, START, logit = g["P"], g["y"], g["blend"], g["caruana"], g["START"], g["logit"]
fw = json.load(open("work/merge/results/caruana_7leg.json"))["final"]["weights"]
fw = {k: v for k, v in fw.items() if v > 0}
res = {"weights": fw}


def mean4(w):
    return float(np.mean([A(y[s:], blend(P[f], w)) for f, s in START.items()]))


base = mean4(fw); res["full"] = base
print(f"7-leg final weights: " + " ".join(f"{k}={v:.3f}" for k, v in fw.items()) + f" | 4-fold mean {base:.5f}")
res["drop"] = {}
for l in fw:
    w = {k: v for k, v in fw.items() if k != l}
    m = mean4(w); res["drop"][l] = m - base; print(f"  drop {l:5s}: {m:.5f} ({m - base:+.5f})")

yv = y[START["V2"]:]
nn4 = (logit(np.load("out/nn/deliver/c5_V2_va.npy")) + logit(np.load("out/merge2/diag/c5_s23__V2_va.npy"))) / 2
p2 = dict(P["V2"]); p4 = dict(P["V2"]); p4["nn"] = nn4
res["tabm_V2"] = {"m2": A(yv, p2["nn"]), "m4": A(yv, nn4)}
print(f"TabM on V2: 2 seeds {res['tabm_V2']['m2']:.5f} | 4 seeds {res['tabm_V2']['m4']:.5f}")
for name, pp in (("TabM 2 seeds", p2), ("TabM 4 seeds", p4)):
    cnt, a = caruana(pp, yv); tot = sum(cnt.values())
    res[name] = {"auc": a, "weights": {l: cnt[l] / tot for l in cnt}}
    print(f"  V2 Caruana with {name}: {a:.5f}  w " + " ".join(f"{l}={cnt[l]/tot:.2f}" for l in cnt if cnt[l]))
json.dump(res, open("work/merge/results/legs2_diag.json", "w"), indent=1, default=float)
print("saved work/merge/results/legs2_diag.json")
