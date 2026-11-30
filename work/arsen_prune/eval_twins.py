"""Score each drift-pruned Arsen leg (<leg>_pr) against its unpruned twin (<leg>_un, same seed, same chow container):
V2 solo, h1/h2, 8 time blocks, and the SWAP inside TS_A's 22-leg equal probability mean (blend loader = timescreen
blends.py exec'd up to the S1 line, as in segment_audit.py; no files written by it).
Swap = the leg's same-seed member inside its TS_A leg (single leg, or one member of its seed bag) replaced.
  paired delta = TS_A(member := pr) - TS_A(member := un)   [both from this run: hardware-matched]
  vs-file delta = TS_A(member := pr) - TS_A as built (original member from krishna)
  python work/arsen_prune/eval_twins.py      -> work/arsen_prune/results/twins.json
"""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score as A

ROOT = Path(__file__).resolve().parents[2]
# V2-only rebuild of TS_A (= timescreen blends.py B6_swap_ourxgb_for_new, 22 legs); test preds are not loaded (RAM).
import glob, types
src = (ROOT / "work/merge/everything.py").read_text().split("# ---- \"everything\" ensembles")[0]
E = types.ModuleType("ev"); E.__file__ = str(ROOT / "work/merge/everything.py"); exec(compile(src, "everything.py", "exec"), E.__dict__)
yv, S = E.yv, E.S; H = 1_343_819 - S
V = {l: np.asarray(E.load_v2(l), np.float64) for l in ["cb", "nn", "tf"] + E.V2A + list(E.V1A) + ["realmlp"]}
def fam(name, pat_v):
    vs = [v for v in sorted(glob.glob(str(ROOT / pat_v))) if Path(v.replace("_v2.npy", "_test.npy")).exists()]
    V[name] = np.mean([np.load(v).astype(np.float64) for v in vs], 0)
fam("drift_pruned", "out/timescreen/pruned/driftall_s[0-9]*_v2.npy")
for n_ in ("bagcs", "negds", "stablecore", "dart"): fam(n_, f"out/timescreen/chow/{n_}_s*_v2.npy")
SEEDED = {}
for m in ("minitop250", "mini101", "d3_101", "miniraw101") + tuple(E.V1A):
    vs = [V[m]]; ver = "v1" if m in E.V1A else "v2"
    for s_ in (202, 303):
        vp = ROOT / f"out/arsen_{ver}_seeds/{m}/predictions/{m}_s{s_}_valid.npy"; tp = ROOT / f"out/arsen_{ver}_seeds/{m}/predictions/{m}_s{s_}_test.npy"
        if vp.exists() and tp.exists(): vs.append(np.load(vp).astype(np.float64))
    if len(vs) > 1: V[m + "_bag"] = np.mean(vs, 0); SEEDED[m] = len(vs)
legs = [l + "_bag" if l in SEEDED else l for l in ["cb", "nn", "tf"] + E.V2A + list(E.V1A) + ["realmlp", "drift_pruned", "bagcs", "negds", "stablecore", "dart"]]
print("seed bags:", SEEDED)
N = len(yv); blocks = np.array_split(np.arange(N), 8)
base = sum(V[l] for l in legs) / len(legs); a0 = A(yv, base); print(f"TS_A {len(legs)} legs V2 {a0:.5f}")
D = ROOT / "out/arsen_prune"; LEGS = ["corrected_d5", "corrected_d8", "d3_101", "corrected_cat", "lgb31ord"]


def stats(p): return dict(v2=A(yv, p), h1=A(yv[:H], p[:H]), h2=A(yv[H:], p[H:]), blk=[A(yv[b], p[b]) for b in blocks])


def swapped(leg, new, P=None):
    """TS_A with leg's original same-seed member replaced by `new` (probabilities)."""
    P = dict(P or {}); key = leg + "_bag" if leg in SEEDED else leg; n = SEEDED.get(leg, 1)
    cur = P.get(key, V[key]); P[key] = cur + (new - V[leg]) / n
    return P


def blend(P): return sum(P.get(l, V[l]) for l in legs) / len(legs)


res = {"ts_a_v2": a0, "legs": {}}; passing = {}
for leg in LEGS:
    f = {v: D / f"{leg}_{v}/predictions/{leg}_{v}_valid.npy" for v in ("pr", "un")}
    if not f["pr"].exists(): print("missing", leg); continue
    pr = np.load(f["pr"]).astype(np.float64); un = np.load(f["un"]).astype(np.float64) if f["un"].exists() else None
    assert len(pr) == N
    r = {"pr": stats(pr), "orig": stats(V[leg])}
    twin = un if un is not None else V[leg]; r["twin_is"] = "un (chow)" if un is not None else "orig (krishna)"
    if un is not None: r["un"] = stats(un)
    t = stats(twin); d = {k: r["pr"][k] - t[k] for k in ("v2", "h1", "h2")}; db = [x - y for x, y in zip(r["pr"]["blk"], t["blk"])]
    r["solo_delta"] = d; r["solo_blocks_pos"] = int(sum(x > 0 for x in db))
    bp = blend(swapped(leg, pr)); bt = blend(swapped(leg, twin))
    r["swap_paired"] = A(yv, bp) - A(yv, bt); r["swap_vs_file"] = A(yv, bp) - a0
    r["swap_h1"] = A(yv[:H], bp[:H]) - A(yv[:H], bt[:H]); r["swap_h2"] = A(yv[H:], bp[H:]) - A(yv[H:], bt[H:])
    r["swap_blocks_pos"] = int(sum(A(yv[b], bp[b]) > A(yv[b], bt[b]) for b in blocks))
    ok = d["h1"] > 0 and d["h2"] > 0 and r["swap_paired"] > 0 and r["swap_h1"] * r["swap_h2"] > 0 and r["swap_blocks_pos"] >= 6
    r["pass"] = bool(ok); res["legs"][leg] = r
    if ok: passing[leg] = pr
    print(f"{leg:14s} twin={r['twin_is']:15s} pr {r['pr']['v2']:.5f} twin {t['v2']:.5f} orig {r['orig']['v2']:.5f} | "
          f"d h1 {d['h1']:+.5f} h2 {d['h2']:+.5f} blk+ {r['solo_blocks_pos']}/8 | swap {r['swap_paired']:+.6f} "
          f"(h1 {r['swap_h1']:+.6f} h2 {r['swap_h2']:+.6f} blk+ {r['swap_blocks_pos']}/8) vs-file {r['swap_vs_file']:+.6f} "
          f"{'PASS' if ok else 'kill'}")
if passing:
    P = {}
    for leg, pr in passing.items(): P = swapped(leg, pr, P)
    pb = blend(P); res["all_passing"] = dict(legs=list(passing), v2=A(yv, pb), d_vs_file=A(yv, pb) - a0,
                                            h1=A(yv[:H], pb[:H]) - A(yv[:H], base[:H]), h2=A(yv[H:], pb[H:]) - A(yv[H:], base[H:]),
                                            blocks_pos=int(sum(A(yv[b], pb[b]) > A(yv[b], base[b]) for b in blocks)))
    print("all passing swapped:", res["all_passing"])
(ROOT / "work/arsen_prune/results").mkdir(exist_ok=True)
(ROOT / "work/arsen_prune/results/twins.json").write_text(json.dumps(res, indent=1))
