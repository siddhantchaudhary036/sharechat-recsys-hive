"""Score nn_mini arms on V2 (CPU). Reads out/nn_mini/<arm>/predictions/mini_<arm>_s<seed>{,_rec}_valid.npy.
Per variant (2-seed prob-mean bag): solo V2, per-seed AUCs, novel-item AUC (item feature18 unseen in the fit window),
late-V2 (8-13.3 h) AUC, slope per 10 h of (variant - 24-leg equal mean) over 2-h buckets, and the 24-leg equal-mean
delta when the bag is added as a 25th leg and when it replaces minitop250_bag.
Reference: minitop250 s202+s303 (Arsen code, same seeds) and the 3-seed minitop250_bag in the pool.
  python work/nn_mini/score.py -> work/nn_mini/results/score.json
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "out/nn_mini"; RES = ROOT / "work/nn_mini/results"; RES.mkdir(exist_ok=True)
z = np.load(ROOT / "out/blendlab/pool_v2.npz"); P, y, legs = z["P"].astype(np.float64), z["y"].astype(np.int64), list(z["legs"])
n = len(y); eq = P.mean(1); J = legs.index("minitop250_bag")
tms = np.load(ROOT / "out/sid/tr_tms.npy"); S = len(tms) - n; hrs = (tms[S:] - tms[S - 1]) / 3.6e6
eda = json.load(open(ROOT / "out/sid/eda_artifacts.json")); STR = eda["STR_COLS"]
C = np.load(ROOT / "out/sid/tr_codes.npy", mmap_mode="r"); col = np.asarray(C[:, STR.index("feature18")])
seen = np.zeros(col.max() + 2, bool); seen[col[:S][col[:S] >= 0]] = True
v = col[S:]; novel = (v >= 0) & ~seen[np.clip(v, 0, None)]
late = hrs >= 8
edges = [0, 2, 4, 6, 8, 10, 13.4]; bk = [np.where((hrs >= a) & (hrs < b))[0] for a, b in zip(edges[:-1], edges[1:])]
mids = np.array([hrs[m].mean() for m in bk])

def fauc(yy, s):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = yy.sum(); return float((r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1)))

def reads(p):
    g = np.array([fauc(y[m], p[m]) - fauc(y[m], eq[m]) for m in bk])
    add = (P.sum(1) + p) / (P.shape[1] + 1); rep = eq + (p - P[:, J]) / P.shape[1]
    return dict(solo=fauc(y, p), novel=fauc(y[novel], p[novel]), seen=fauc(y[~novel], p[~novel]), late=fauc(y[late], p[late]),
                slope10=float(np.polyfit(mids, g, 1)[0] * 10), add25=fauc(y, add) - fauc(y, eq), replace=fauc(y, rep) - fauc(y, eq))

out = {"n_novel": int(novel.sum()), "eq24": fauc(y, eq)}
ref = {s: np.load(ROOT / f"out/arsen_v2_seeds/minitop250/predictions/minitop250_s{s}_valid.npy").astype(np.float64) for s in (202, 303)}
out["ref_s202_s303"] = dict(reads(np.mean(list(ref.values()), 0)), seeds={s: fauc(y, p) for s, p in ref.items()})
out["ref_bag3_pool"] = reads(P[:, J])
for arm in sys.argv[1:] or ["k250", "k150", "k400"]:
    for suf in ("", "_rec"):
        f = {s: OUT / arm / "predictions" / f"mini_{arm}_s{s}{suf}_valid.npy" for s in (202, 303)}
        if not all(p.exists() for p in f.values()): continue
        pr = {s: np.load(p).astype(np.float64) for s, p in f.items()}
        out[arm + suf] = dict(reads(np.mean(list(pr.values()), 0)), seeds={s: fauc(y, p) for s, p in pr.items()},
                              paired_vs_ref={s: fauc(y, pr[s]) - out["ref_s202_s303"]["seeds"][s] for s in pr})
print(f"V2 rows {n:,}, novel-item rows {out['n_novel']:,} ({out['n_novel'] / n:.1%}), 24-leg equal {out['eq24']:.5f}")
print(f"{'variant':14s} {'solo':>8s} {'seeds':>17s} {'novel':>8s} {'seen':>8s} {'late8-13':>8s} {'slope10':>8s} {'+25th':>9s} {'replace':>9s}")
for k, r in out.items():
    if not isinstance(r, dict): continue
    sd = " ".join(f"{x:.5f}" for x in r.get("seeds", {}).values()) or "-"
    print(f"{k:14s} {r['solo']:.5f} {sd:>17s} {r['novel']:.5f} {r['seen']:.5f} {r['late']:.5f} {r['slope10']:+.5f} {r['add25']:+.6f} {r['replace']:+.6f}")
json.dump(out, open(RES / "score.json", "w"), indent=1)
