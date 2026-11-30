"""Do NN legs gain over GBDT legs with time after the fit end, and why? CPU, V2 preds of the 24-leg pool.
1. NN-family mean vs GBDT-family mean AUC per 1-h bucket after the fit end (bootstrap SE), slope of the gap.
2. Per-leg AUC minus equal-mean AUC per bucket, slope per 10 h with bootstrap SE.
3. Mechanisms: (a) entity novelty (item / user / author unseen in the fit window) by hour and the NN-GBDT gap inside
   seen vs novel rows; (b) item age (hours since the item's first train row); (c) clock hour (V2 = 10:17-23:29 IST,
   so hours-after-cut == time of day here). 4. Test-set novelty by test horizon (how far the trend extends).
  python work/blendlab/nn_time.py -> work/blendlab/results/nn_time.json
"""
import json, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score as A
ROOT = Path(__file__).resolve().parents[2]; RES = ROOT / "work/blendlab/results"; t0 = time.perf_counter()
z = np.load(ROOT / "out/blendlab/pool_v2.npz")
P, y, H, legs = z["P"].astype(np.float64), z["y"].astype(np.int64), int(z["H"]), list(z["legs"])
n, k = P.shape; J = {l: j for j, l in enumerate(legs)}
NN = ["nn", "tf", "realmlp", "tabm_ple", "tabm_ple32", "tabm_rawple", "tabm_raw42", "tabm_raw48", "mini101_bag", "miniraw101_bag", "minitop250_bag"]
GB = [l for l in legs if l not in NN]
nnm, gbm, eq = P[:, [J[l] for l in NN]].mean(1), P[:, [J[l] for l in GB]].mean(1), P.mean(1)
tms = np.load(ROOT / "out/sid/tr_tms.npy"); S = len(tms) - n; hrs = (tms[S:] - tms[S - 1]) / 3.6e6
ist = ((tms[S:] / 3.6e6 + 5.5) % 24)
def fauc(yy, s):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = yy.sum(); return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))
rng = np.random.default_rng(0); out = {"NN": NN, "GB": GB}
def gap_table(mask_rows, label, B=50):
    """NN-mean minus GBDT-mean AUC per 1-h bucket inside the given row mask; slope per 10 h with bootstrap SE."""
    hb = np.floor(hrs).astype(int); rows = []; bs_g = []
    for h in range(int(hrs.max()) + 1):
        m = np.where(mask_rows & (hb == h))[0]
        if len(m) < 3000 or y[m].sum() < 50: continue
        g = fauc(y[m], nnm[m]) - fauc(y[m], gbm[m])
        bb = []
        for _ in range(B):
            i = m[rng.integers(0, len(m), len(m))]; bb.append(fauc(y[i], nnm[i]) - fauc(y[i], gbm[i]))
        rows.append((h + 0.5, len(m), fauc(y[m], nnm[m]), fauc(y[m], gbm[m]), g, float(np.std(bb)))); bs_g.append(bb)
    x = np.array([r[0] for r in rows]); G = np.array([r[4] for r in rows]); BS = np.array(bs_g)
    sl = np.polyfit(x, G, 1)[0] * 10; sls = [np.polyfit(x, BS[:, b], 1)[0] * 10 for b in range(BS.shape[1])]
    return rows, float(sl), float(np.std(sls))

print(f"V2: {n:,} rows, hours 0-{hrs.max():.1f} after the fit end = IST clock {ist.min():.1f}-{ist.max():.1f}")
print(f"family solo V2: NN-mean {A(y, nnm):.5f} ({len(NN)} legs) | GBDT-mean {A(y, gbm):.5f} ({len(GB)} legs) | equal {A(y, eq):.5f}")
rows, sl, se = gap_table(np.ones(n, bool), "all")
print(f"\n1) NN-mean minus GBDT-mean AUC by hour after the fit end (all V2 rows):")
print(f"{'hour':>5s} {'rows':>7s} {'NN':>8s} {'GBDT':>8s} {'NN-GBDT':>9s} {'SE':>8s}")
for r in rows: print(f"{r[0]:5.1f} {r[1]:7d} {r[2]:.5f} {r[3]:.5f} {r[4]:+.5f} {r[5]:.5f}")
print(f"gap slope per 10 h: {sl:+.5f} (bootstrap SE {se:.5f}, z {sl / se:+.1f})")
out["gap_all"] = dict(rows=rows, slope10=sl, se=se)

# 2) per-leg slope vs the equal mean, 2-h buckets, bootstrap SE
edges = [0, 2, 4, 6, 8, 10, 13.3]; bk = [np.where((hrs >= a) & (hrs < b))[0] for a, b in zip(edges[:-1], edges[1:])]
mids = np.array([hrs[m].mean() for m in bk]); B = 30; bidx = [[m[rng.integers(0, len(m), len(m))] for m in bk] for _ in range(B)]
print(f"\n2) per-leg AUC minus equal-mean AUC per 2-h bucket; slope per 10 h (bootstrap SE):")
prof = {}
for l in legs:
    j = J[l]; g = np.array([fauc(y[m], P[m, j]) - fauc(y[m], eq[m]) for m in bk])
    sls = [np.polyfit(mids, [fauc(y[i], P[i, j]) - fauc(y[i], eq[i]) for i in bi], 1)[0] * 10 for bi in bidx]
    prof[l] = dict(fam="NN" if l in NN else "GBDT", solo=float(A(y, P[:, j])), gaps=g.round(5).tolist(),
                   slope10=float(np.polyfit(mids, g, 1)[0] * 10), se=float(np.std(sls)))
for l, r in sorted(prof.items(), key=lambda t: -t[1]["slope10"]):
    print(f"  {r['fam']:4s} {l:18s} solo {r['solo']:.5f} gaps {r['gaps']} slope {r['slope10']:+.5f} +- {r['se']:.5f} (z {r['slope10'] / r['se']:+.1f})")
out["per_leg"] = prof
print(f"(t {time.perf_counter() - t0:.0f}s)")

# 3) mechanisms
eda = json.load(open(ROOT / "out/sid/eda_artifacts.json")); STR = eda["STR_COLS"]
C = np.load(ROOT / "out/sid/tr_codes.npy", mmap_mode="r")
ci = {c: STR.index(c) for c in ("feature18", "feature5", "feature23")}
assert C[:, ci["feature5"]].max() + 1 == 421120 and C[:, ci["feature18"]].max() + 1 == 75081, "STR order mismatch"
nov = {}
for name, c in (("item", "feature18"), ("user", "feature5"), ("author", "feature23")):
    col = np.asarray(C[:, ci[c]]); seen = np.zeros(col.max() + 2, bool); seen[col[:S][col[:S] >= 0]] = True
    v = col[S:]; nov[name] = (v >= 0) & ~seen[np.clip(v, 0, None)]
item = np.asarray(C[:, ci["feature18"]]); first = np.full(item.max() + 1, np.iinfo(np.int64).max)
np.minimum.at(first, item[item >= 0], tms[item >= 0])          # first train timestamp of each item (analysis only)
age = (tms[S:] - first[np.clip(item[S:], 0, None)]) / 3.6e6
print("\n3a) novelty share by hour after the fit end (V2 rows unseen in the fit window):")
hb2 = [np.where((hrs >= a) & (hrs < b))[0] for a, b in zip(edges[:-1], edges[1:])]
for name in nov: print(f"  {name:6s} " + "  ".join(f"{edges[i]:.0f}-{edges[i+1]:.0f}h {nov[name][m].mean():.3f}" for i, m in enumerate(hb2)))
print(f"  item age median (h) " + "  ".join(f"{np.median(age[m]):.1f}" for m in hb2))
print("\n3b) NN-GBDT gap inside segments (whole V2) and its time slope inside the segment:")
seg = {"item seen": ~nov["item"], "item novel": nov["item"], "user seen": ~nov["user"], "user novel": nov["user"],
       "item age < 12h": age < 12, "item age 12-48h": (age >= 12) & (age < 48), "item age >= 48h": age >= 48}
out["segments"] = {}
for nm, m in seg.items():
    idx = np.where(m)[0]; g = fauc(y[idx], nnm[idx]) - fauc(y[idx], gbm[idx])
    try: _, s2, se2 = gap_table(m, nm, B=20)
    except Exception: s2, se2 = float("nan"), float("nan")
    out["segments"][nm] = dict(share=float(m.mean()), gap=float(g), slope10=s2, se=se2)
    print(f"  {nm:16s} share {m.mean():.3f}  NN-GBDT gap {g:+.5f}  gap slope/10h inside {s2:+.5f} +- {se2:.5f}")
print(f"(t {time.perf_counter() - t0:.0f}s)")
# 3c) clock hour: the fit window covers the same IST clock hours on earlier days; report the V2 gap by IST hour
print("\n3c) V2 IST clock hour = hours after cut + 10.3; cannot separate the two inside V2 (see LOG 19:55 long folds).")
# 4) test novelty by horizon (unseen in ALL train = code -2)
Ct = np.load(ROOT / "out/sid/te_codes_full.npy", mmap_mode="r"); te = None
import pyarrow.parquet as pq
te = pq.read_table(ROOT / "data/sharechat/test.parquet", columns=["feature1"]).column(0).to_numpy().astype("datetime64[ms]").astype(np.int64)
th = (te - tms[-1]) / 3.6e6; tedges = [0, 6, 12, 24, 36, 48, 60, 79]
print(f"\n4) TEST rows by hours after train end; share of entities unseen in all train (te_codes_full {Ct.shape}):")
out["test_novelty"] = {}
for name, c in (("item", "feature18"), ("user", "feature5"), ("author", "feature23")):
    v = np.asarray(Ct[:, ci[c]]); sh = [float((v[(th >= a) & (th < b)] == -2).mean()) for a, b in zip(tedges[:-1], tedges[1:])]
    out["test_novelty"][name] = sh
    print(f"  {name:6s} " + "  ".join(f"{a}-{b}h {s:.3f}" for a, b, s in zip(tedges[:-1], tedges[1:], sh)))
print("  test row share per window: " + "  ".join(f"{a}-{b}h {((th >= a) & (th < b)).mean():.3f}" for a, b in zip(tedges[:-1], tedges[1:])))
(RES / "nn_time.json").write_text(json.dumps(out, indent=1, default=float))
print(f"\ntotal {time.perf_counter() - t0:.0f}s")
