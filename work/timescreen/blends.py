"""Equal-probability blends with the new legs from ideas 3 + 6 (ai-deep-research), plus a per-leg horizon screen.
Reuses work/merge/everything.py's leg loaders (imported, not edited). Missing legs are skipped and reported.

  python work/timescreen/blends.py
Writes out/timescreen/blends/<name>.csv and work/timescreen/results/blends.json.
"""
import hashlib, json, sys, types
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]; OUTD = ROOT / "out/timescreen/blends"; OUTD.mkdir(parents=True, exist_ok=True)
# load everything.py's helpers without running its blend section
src = (ROOT / "work/merge/everything.py").read_text().split("# ---- \"everything\" ensembles")[0]
E = types.ModuleType("ev"); E.__file__ = str(ROOT / "work/merge/everything.py"); exec(compile(src, "everything.py", "exec"), E.__dict__)
IDS, yv, S = E.IDS, E.yv, E.S; H = 1_343_819 - S

base = E.OURS + E.V2A + list(E.V1A) + ["realmlp"]          # S1 minus tabr2 (18 legs)
V = {l: E.load_v2(l) for l in base}; T = {l: E.load_test(l) for l in base}
def add(name, v, t):
    vp, tp = ROOT / v, ROOT / t
    if not (vp.exists() and tp.exists()): print("missing, skipped:", name); return False
    V[name] = np.load(vp).astype(np.float64)
    if tp.suffix == ".npy": T[name] = np.load(tp).astype(np.float64)
    else: d = pd.read_csv(tp); T[name] = d.set_index("id")["watched"].reindex(IDS).to_numpy()
    assert len(V[name]) == len(yv) and len(T[name]) == len(IDS) and np.isfinite(T[name]).all(), name
    return True
add("fe_new", "out/fe_hunt/full/new_v2.npy", "out/fe_hunt/full/new_test.csv")
V["tabr2"], T["tabr2"] = E.load_v2("tabr2"), E.load_test("tabr2")
add("n1", "out/registry/n1_xgb/v2/n1_va.npy", "out/merge/test/n1.csv")
import glob as _g
def fam(name, pat_v):
    """probability mean of every seed file matching pat_v (V2) with its _test twin; registers leg `name`."""
    vs = sorted(_g.glob(str(ROOT / pat_v))); vs = [v for v in vs if Path(v.replace("_v2.npy", "_test.npy")).exists()]
    if not vs: print("missing, skipped:", name); return False
    V[name] = np.mean([np.load(v).astype(np.float64) for v in vs], 0)
    T[name] = np.mean([np.load(v.replace("_v2.npy", "_test.npy")).astype(np.float64) for v in vs], 0)
    print(f"leg {name}: {len(vs)} seeds, V2 {A(yv, V[name]):.5f}"); return True
PR = fam("drift_pruned", "out/timescreen/pruned/driftall_s[0-9]*_v2.npy")
fam("bagcs", "out/timescreen/chow/bagcs_s*_v2.npy"); fam("negds", "out/timescreen/chow/negds_s*_v2.npy")
fam("stablecore", "out/timescreen/chow/stablecore_s*_v2.npy"); fam("dart", "out/timescreen/chow/dart_s*_v2.npy")

# idea 6: seed-averaged Arsen legs (his seed + our extra seeds), probability mean
SEEDED = {}
for m in ("minitop250", "mini101", "d3_101", "miniraw101") + tuple(E.V1A):
    vs, ts = [V[m]], [T[m]]; ver = "v1" if m in E.V1A else "v2"
    for s in (202, 303):
        vp = ROOT / f"out/arsen_{ver}_seeds/{m}/predictions/{m}_s{s}_valid.npy"; tp = ROOT / f"out/arsen_{ver}_seeds/{m}/predictions/{m}_s{s}_test.npy"
        if vp.exists() and tp.exists(): vs.append(np.load(vp).astype(np.float64)); ts.append(np.load(tp).astype(np.float64))
    if len(vs) > 1:
        V[m + "_bag"] = np.mean(vs, 0); T[m + "_bag"] = np.mean(ts, 0); SEEDED[m] = len(vs)
print("seed bags:", SEEDED)

def eqb(ls, P): return sum(P[l] for l in ls) / len(ls)
def bag(ls): return [l + "_bag" if l in SEEDED else l for l in ls]
S1 = base + ["tabr2"] if "tabr2" in V else None
C = {"B0_S1_minus_tabr2": base,
     "B1_B0_plus_fenew": base + ["fe_new"],
     "B2_B1_seedbags": bag(base + ["fe_new"])}
if PR:
    C["B3_B2_plus_pruned"] = bag(base + ["fe_new", "drift_pruned"])
    # Pick-B style hedge: our GBDT legs (xgb, fe_new) replaced by the drift-pruned XGB
    C["H1_pruned_for_ourxgb"] = bag([l for l in base if l != "xgb"] + ["drift_pruned"])
NEWX = [l for l in ("bagcs", "negds", "stablecore", "dart") if l in V]   # dart solo 0.83956 but blend +0.00001 -> kept (Siddhant: keep any positive V2 gain)
if PR and NEWX:
    C["B4_B3_plus_newxgb"] = bag(base + ["fe_new", "drift_pruned"] + NEWX)
    # deep-research Action 6: equal mean over legs with V2 >= 0.8398 only ("add strength, not count")
    C["B5_B4_strong_only"] = [l for l in C["B4_B3_plus_newxgb"] if A(yv, V[l]) >= 0.8398]
    # one leg per XGB family: old xgb / fe_new swapped for the new drift-robust XGB legs
    C["B6_swap_ourxgb_for_new"] = bag([l for l in base if l != "xgb"] + ["drift_pruned"] + NEWX)
if S1: C["ref_S1_all19"] = S1
blocks = np.array_split(np.arange(len(yv)), 8)
ref = eqb(C["B0_S1_minus_tabr2"], V); res = {"seedbags": SEEDED, "cands": {}}
print(f"{'cand':24s} {'n':>3s} {'V2':>8s} {'h1':>8s} {'h2':>8s} {'dB0':>9s} {'blk>0':>5s} {'sp_vsB0':>8s}")
tref = eqb(C["B0_S1_minus_tabr2"], T)
for n, ls in C.items():
    pv, pt = eqb(ls, V), eqb(ls, T)
    d = [A(yv[b], pv[b]) - A(yv[b], ref[b]) for b in blocks]
    r = dict(legs=ls, v2=A(yv, pv), h1=A(yv[:H], pv[:H]), h2=A(yv[H:], pv[H:]), d_vs_B0=A(yv, pv) - A(yv, ref),
             blocks_pos=int(sum(x > 0 for x in d)), sp_vs_B0=float(spearmanr(pt, tref)[0]))
    assert np.isfinite(pt).all() and (pt >= 0).all() and (pt <= 1).all()
    f = OUTD / f"{n}.csv"; pd.DataFrame({"id": IDS, "watched": pt}).to_csv(f, index=False)
    r["file"] = str(f.relative_to(ROOT)); r["sha1"] = hashlib.sha1(f.read_bytes()).hexdigest()[:8]; res["cands"][n] = r
    print(f"{n:24s} {len(ls):3d} {r['v2']:.5f} {r['h1']:.5f} {r['h2']:.5f} {r['d_vs_B0']:+.6f} {r['blocks_pos']:5d} {r['sp_vs_B0']:.5f}")

# horizon screen: per leg AUC minus B0 blend AUC in each hours-after-cut bucket
tms = np.load(ROOT / "out/sid/tr_tms.npy"); hrs = (tms[S:] - tms[S - 1]) / 3.6e6
edges = [0, 2, 4, 6, 9, 14]; bk = [(hrs >= a) & (hrs < b) for a, b in zip(edges[:-1], edges[1:])]
hz = {}
for l in V:
    g = [A(yv[m], V[l][m]) - A(yv[m], ref[m]) for m in bk]
    hz[l] = dict(gaps=[round(x, 5) for x in g], slope_per_h=float(np.polyfit([1, 3, 5, 7.5, 11.5], g, 1)[0]))
print("\nleg horizon gaps vs B0 (0-2,2-4,4-6,6-9,9-14 h) and slope per hour:")
for l, r in sorted(hz.items(), key=lambda t: t[1]["slope_per_h"]): print(f"  {l:22s} {r['gaps']} slope {r['slope_per_h']:+.6f}")
res["horizon"] = hz
(ROOT / "work/timescreen/results/blends.json").write_text(json.dumps(res, indent=1))
