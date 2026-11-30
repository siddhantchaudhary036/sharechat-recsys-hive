"""RealMLP blend gate on V2 (rule since 2026-11-25 00:45): Caruana weights picked on the first half of the V2 valid rows
[1.15M, 1,343,819), scored on the second half [1,343,819, N). Keep rule (Siddhant 2026-11-25 02:30): adding RealMLP to our
4 merge legs is kept on ANY positive gain on the second half (was >= +0.0003). Same loaders + Caruana as work/arsen_port/blend_v2.py.
Usage (repo root): python work/realmlp/blend_gate.py <run_name> [<run_name> ...]   (preds in out/realmlp/runs/<run>/va_pred.npy)"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score as A

ROOT = Path(__file__).resolve().parents[2]
runs = sys.argv[1:]
sys.argv = ["caruana.py", "xgb,cb,nn,tf", "unused.json"]
src = (ROOT / "work/merge/caruana.py").read_text().split("P = {f:")[0]           # loaders + helpers only
g = {"__file__": str(ROOT / "work/merge/caruana.py")}; exec(src, g)
load, logit, y = g["load"], g["logit"], g["y"]
S, N = 1_150_000, len(y); MID = 1_343_819; yv = y[S:]; a, b = slice(0, MID - S), slice(MID - S, N - S)
OURS = ["xgb", "cb", "nn", "tf"]
P = {l: load(l, "V2") for l in OURS}
_dirs = {}
for i, r in enumerate(runs):   # a run name (out/realmlp/runs/<run>) or a repo-relative folder holding va_pred.npy
    d = ROOT / r if "/" in r else ROOT / f"out/realmlp/runs/{r}"; runs[i] = r = Path(r).name; _dirs[r] = d
    p = np.load(d / "va_pred.npy"); assert len(p) == N - S, (r, len(p)); P[r] = logit(p)


def blend(w, rows=slice(None)):
    return sum(w[l] * P[l][rows] for l in w if w[l] > 0) / sum(v for v in w.values() if v > 0)


def caruana(legs, rows, steps=60):
    cnt = {l: 0 for l in legs}
    first = max(legs, key=lambda l: A(yv[rows], P[l][rows])); cnt[first] = 1; cur = P[first][rows].copy(); k = 1
    best, best_cnt = A(yv[rows], cur), dict(cnt)
    for _ in range(steps):
        c = {l: A(yv[rows], (cur * k + P[l][rows]) / (k + 1)) for l in legs}; l = max(c, key=c.get)
        cur = (cur * k + P[l][rows]) / (k + 1); k += 1; cnt[l] += 1
        if c[l] > best + 1e-7: best, best_cnt = c[l], dict(cnt)
    t = sum(best_cnt.values()); return {l: v / t for l, v in best_cnt.items()}, best


res = {"solo": {}, "corr": {}, "arms": {}}
print(f"V2 rows {N - S:,}: first half {MID - S:,} (pick weights), second half {N - MID:,} (score)")
print("== solo AUC: all V2 | second half")
for l in P:
    res["solo"][l] = dict(v2=A(yv, P[l]), h2=A(yv[b], P[l][b])); print(f"  {l:14s} {res['solo'][l]['v2']:.5f} | {res['solo'][l]['h2']:.5f}")
for r in runs:
    res["corr"][r] = {l: float(np.corrcoef(P[r], P[l])[0, 1]) for l in OURS}
    print(f"== logit corr {r}: " + " ".join(f"{l} {v:.4f}" for l, v in res["corr"][r].items()))
w0, _ = caruana(OURS, a); base = A(yv[b], blend(w0, b))
res["arms"]["ours4"] = dict(h2=base, weights=w0)
print(f"== Caruana ours 4 (picked on half 1): half-2 AUC {base:.5f}  w " + " ".join(f"{l}={v:.2f}" for l, v in w0.items() if v > 0))
for r in runs:
    w, _ = caruana(OURS + [r], a); u = A(yv[b], blend(w, b)); d = u - base
    res["arms"][f"ours4+{r}"] = dict(h2=u, delta=d, weights=w, keep=bool(d > 0))
    print(f"== Caruana ours 4 + {r}: half-2 AUC {u:.5f} ({d:+.5f})  w " + " ".join(f"{l}={v:.2f}" for l, v in w.items() if v > 0)
          + f"  -> keep (any gain): {'YES' if d > 0 else 'NO'}")
if len(runs) > 1:
    w, _ = caruana(OURS + runs, a); u = A(yv[b], blend(w, b))
    res["arms"]["ours4+all"] = dict(h2=u, delta=u - base, weights=w)
    print(f"== Caruana ours 4 + all RealMLP runs: {u:.5f} ({u - base:+.5f})")
out = ROOT / "work/realmlp/results"; out.mkdir(exist_ok=True)
(out / f"blend_gate_{'_'.join(runs)}.json").write_text(json.dumps(res, indent=1, default=float))
