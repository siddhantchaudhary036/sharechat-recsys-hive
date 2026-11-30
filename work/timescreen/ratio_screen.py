"""Sam's idea A, step 1 (CPU, Siddhant OK 19:35): ratios INSIDE the 8 dropped drift blocks (LOG 17:45, 137 cols).
Hypothesis: a within-block ratio (e.g. short window / long window) cancels a platform-wide level shift but keeps the
relative signal, so it is stable train -> V2 AND informative, unlike its parents.
Per candidate ratio a/b (both in the same drifted block, b != 0 else NaN), on 150k random fit rows [0, 1.15M) and
150k random V2 rows:
  adv   = univariate adversarial AUC (fit vs V2), folded to >= 0.5
  t_fit = univariate target AUC on the fit sample, t_v2 on the V2 sample (folded, same orientation required)
Pass: adv < 0.60, t_fit >= 0.58, t_v2 >= 0.58, same orientation, and t_v2 > best parent t_v2 + 0.005.
Then greedy de-dup (|spearman| > 0.95 on the fit sample), cap 40. Writes results/ratio_screen.json.
  python work/timescreen/ratio_screen.py
"""
import json, re, time
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]; S, N = 1_150_000, 1_537_638
names = json.load(open(ROOT / "out/fe_hunt/full/names.json"))
BLOCKS = [(255, 270), (271, 286), (434, 447), (448, 461), (462, 475), (504, 517), (518, 531), (588, 622)]
def fnum(n):
    m = re.fullmatch(r"feature(\d+)", n); return int(m.group(1)) if m else None
blk = {b: [i for i, n in enumerate(names) if fnum(n) is not None and b[0] <= fnum(n) <= b[1]] for b in BLOCKS}
print({f"{a}-{b}": len(v) for (a, b), v in blk.items()}, flush=True)

rng = np.random.default_rng(7)
fi = np.sort(rng.choice(S, 150_000, replace=False)); vi = np.sort(rng.choice(np.arange(S, N), 150_000, replace=False))
cols = sorted({c for v in blk.values() for c in v})
X = np.load(ROOT / "out/fe_hunt/full/X_train.npy", mmap_mode="r")
t0 = time.time(); Xf = np.asarray(X[fi][:, cols], dtype=np.float64); Xv = np.asarray(X[vi][:, cols], dtype=np.float64)
y = np.load(ROOT / "out/sid/y.npy"); yf, yv = y[fi], y[vi]; pos = {c: j for j, c in enumerate(cols)}
print(f"loaded {Xf.shape} + {Xv.shape} in {time.time() - t0:.0f}s", flush=True)

def auc(lab, x):
    """AUC of score x for binary lab; NaN -> lowest score. Ties averaged."""
    x = np.where(np.isfinite(x), x, -np.inf); r = rankdata(x); n1 = lab.sum(); n0 = len(lab) - n1
    return (r[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

isv = np.r_[np.zeros(len(fi)), np.ones(len(vi))]
def stats(xf, xv):
    adv = auc(isv, np.r_[xf, xv]); tf, tv = auc(yf, xf), auc(yv, xv)
    return dict(adv=max(adv, 1 - adv), t_fit=max(tf, 1 - tf), t_v2=max(tv, 1 - tv), same_dir=bool((tf - .5) * (tv - .5) > 0),
                nan_fit=float(np.mean(~np.isfinite(xf))))

par = {c: stats(Xf[:, pos[c]], Xv[:, pos[c]]) for c in cols}
res = []
for b, cs in blk.items():
    for i in range(len(cs)):
        for j in range(len(cs)):
            if i == j: continue
            a, d = cs[i], cs[j]
            if j < i and (names[d], names[a]) in {(r["a"], r["b"]) for r in res[-200:]}: pass
            with np.errstate(divide="ignore", invalid="ignore"):
                rf = np.where(Xf[:, pos[d]] != 0, Xf[:, pos[a]] / Xf[:, pos[d]], np.nan)
                rv = np.where(Xv[:, pos[d]] != 0, Xv[:, pos[a]] / Xv[:, pos[d]], np.nan)
            if np.isfinite(rf).mean() < 0.2: continue
            s = stats(rf, rv); s.update(a=names[a], b=names[d], block=f"{b[0]}-{b[1]}",
                                        parent_t_v2=max(par[a]["t_v2"], par[d]["t_v2"]), parent_adv=min(par[a]["adv"], par[d]["adv"]))
            res.append(s)
    print(f"block {b}: {len(res)} ratios so far, {time.time() - t0:.0f}s", flush=True)

ok = [r for r in res if r["adv"] < 0.60 and r["t_fit"] >= 0.58 and r["t_v2"] >= 0.58 and r["same_dir"] and r["t_v2"] > r["parent_t_v2"] + 0.005]
ok.sort(key=lambda r: -r["t_v2"])
keep, KR = [], []
for r in ok:
    with np.errstate(divide="ignore", invalid="ignore"):
        x = Xf[:, pos[names.index(r["a"])]] / Xf[:, pos[names.index(r["b"])]]
    x = rankdata(np.where(np.isfinite(x), x, -np.inf))
    if all(abs(np.corrcoef(x, k)[0, 1]) <= 0.95 for k in KR): keep.append(r); KR.append(x)
    if len(keep) == 40: break

print(f"\n{len(res)} ratios screened; {len(ok)} pass; {len(keep)} after de-dup")
print("parents (best per block): ", {b: round(max(par[c]["t_v2"] for c in cs), 4) for b, cs in blk.items()})
print("parents adv (min per block):", {b: round(min(par[c]["adv"] for c in cs), 3) for b, cs in blk.items()})
for r in keep[:20]: print(f"  {r['a']}/{r['b']:12s} blk {r['block']:8s} adv {r['adv']:.3f} t_fit {r['t_fit']:.4f} t_v2 {r['t_v2']:.4f} parent {r['parent_t_v2']:.4f} parent_adv {r['parent_adv']:.3f}")
near = sorted([r for r in res if r["same_dir"]], key=lambda r: -r["t_v2"])[:10]
print("top-10 by t_v2 regardless of the gate:")
for r in near: print(f"  {r['a']}/{r['b']:12s} adv {r['adv']:.3f} t_v2 {r['t_v2']:.4f} parent {r['parent_t_v2']:.4f}")
relax = [r for r in res if r["adv"] < 0.60 and r["same_dir"] and r["t_v2"] > r["parent_t_v2"] + 0.005]
adv_r = np.array([r["adv"] for r in res]); adv_p = np.array([r["parent_adv"] for r in res])
print(f"relaxed gate (no 0.58 floor): {len(relax)} pass; ratio adv median {np.median(adv_r):.3f} vs parent (min of pair) {np.median(adv_p):.3f};"
      f" share of ratios more drift-prone than both parents {np.mean(adv_r > np.array([max(par[names.index(r['a'])]['adv'] if False else 0, 0) for r in res]) ) if False else np.mean(adv_r > adv_p):.3f}")
for r in sorted(relax, key=lambda r: -(r["t_v2"] - r["parent_t_v2"]))[:10]:
    print(f"  relaxed: {r['a']}/{r['b']:12s} adv {r['adv']:.3f} t_v2 {r['t_v2']:.4f} parent {r['parent_t_v2']:.4f}")
(ROOT / "work/timescreen/results/ratio_screen.json").write_text(json.dumps(dict(n=len(res), n_pass=len(ok), keep=keep, relaxed=relax, all=res,
    top_any=near, parents=par and {names[c]: par[c] for c in cols}), indent=1))
