"""V2-only blend of our merge legs with Arsen's v2 legs (Siddhant 2026-11-25: V2 is the only CV).

Rows: V2 valid = train rows [1,150,000, N). Honest check: weights picked on the first half [1.15M, 1,343,819),
scored on the second half [1,343,819, N). Final weights (for the submission) = Caruana on all V2 rows, as before.
Our legs: work/merge/legs.json V2 files. Arsen legs: out/arsen_v2/predictions/<name>_valid.npy (his scripts' own output,
rows = train rows with feature1 >= the V2 cutoff, in file order = rows [1.15M, N)).
Usage (repo root): python work/arsen_port/blend_v2.py -> work/merge/results/caruana_v2_arsen.json
"""
import json, os, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score as A

ROOT = Path(__file__).resolve().parents[2]
sys.argv = ["caruana.py", "xgb,cb,nn,tf", "unused.json"]
src = (ROOT / "work/merge/caruana.py").read_text().split("P = {f:")[0]           # loaders + helpers only
g = {"__file__": str(ROOT / "work/merge/caruana.py")}; exec(src, g)
load, logit, y = g["load"], g["logit"], g["y"]
S, N = 1_150_000, len(y); MID = 1_343_819; yv = y[S:]; a, b = slice(0, MID - S), slice(MID - S, N - S)
OURS = ["xgb", "cb", "nn", "tf"]; ARSEN = ["d3_101", "lgb31ord", "mini101", "miniraw101", "minitop250"]
P = {l: load(l, "V2") for l in OURS}
for n in ARSEN:
    p = np.load(Path(os.environ.get("ARSEN_PRED_DIR", ROOT / "out/arsen_v2/predictions")) / f"{n}_valid.npy"); assert len(p) == N - S, (n, len(p)); P[n] = logit(p)


def blend(w, rows=slice(None)):
    return sum(w[l] * P[l][rows] for l in w if w[l] > 0) / sum(v for v in w.values() if v > 0)


def caruana(legs, rows, steps=60):
    cur, k, cnt = None, 0, {l: 0 for l in legs}; hist = []
    first = max(legs, key=lambda l: A(yv[rows], P[l][rows])); cnt[first] = 1; cur = P[first][rows].copy(); k = 1
    best, best_cnt = A(yv[rows], cur), dict(cnt)
    for _ in range(steps):
        c = {l: A(yv[rows], (cur * k + P[l][rows]) / (k + 1)) for l in legs}; l = max(c, key=c.get)
        cur = (cur * k + P[l][rows]) / (k + 1); k += 1; cnt[l] += 1
        if c[l] > best + 1e-7: best, best_cnt = c[l], dict(cnt)
    t = sum(best_cnt.values()); return {l: v / t for l, v in best_cnt.items()}, best


res = {"solo": {}, "arms": {}}
print(f"V2 rows {N - S:,}: first half {MID - S:,} (pick), second half {N - MID:,} (score)")
print("== solo AUC: all V2 | second half")
for l in P:
    res["solo"][l] = dict(v2=A(yv, P[l]), h2=A(yv[b], P[l][b])); print(f"  {l:11s} {res['solo'][l]['v2']:.5f} | {res['solo'][l]['h2']:.5f}")
cur = json.loads((ROOT / "work/merge/results/caruana_base4.json").read_text())["final"]["weights"]
arms = {"current submitted weights (ours)": {k: v for k, v in cur.items() if v > 0},
        "equal mean Arsen 5 (his recipe, logit)": {l: 1 for l in ARSEN},
        "equal mean all 9": {l: 1 for l in P}}
for name, legs in (("Caruana ours 4", OURS), ("Caruana Arsen 5", ARSEN), ("Caruana ours 4 + Arsen 5", OURS + ARSEN)):
    w, _ = caruana(legs, a); arms[name] = w
print("== arms: AUC on the second half of V2 (weights never saw it)")
base = A(yv[b], blend(arms["current submitted weights (ours)"], b))
for name, w in arms.items():
    u = A(yv[b], blend(w, b)); res["arms"][name] = dict(h2=u, delta_vs_current=u - base, weights=w)
    print(f"  {name:38s} {u:.5f} ({u - base:+.5f})  w " + " ".join(f"{l}={v:.2f}" for l, v in w.items() if v > 0))
wf, af = caruana(OURS + ARSEN, slice(None)); res["final"] = {"weights": {l: wf.get(l, 0.0) for l in OURS + ARSEN}, "v2_in_sample": af}
print(f"== FINAL weights (Caruana on all V2, in-sample {af:.5f}): " + " ".join(f"{l}={v:.3f}" for l, v in wf.items() if v > 0))
(ROOT / "work/merge/results/caruana_v2_arsen.json").write_text(json.dumps(res, indent=1, default=float))
print("saved work/merge/results/caruana_v2_arsen.json")
