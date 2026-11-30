# How many of the 16 quantile PLE bins (nn_modal.py v0 recipe) are degenerate (duplicate edges) per numeric column?
# Zero-inflated / low-cardinality columns waste bins: duplicate edges collapse into one step and the rest of the
# value range gets few bins. Fit-window sample only (rows < 1.0M).
import json, numpy as np
C = "out/sid"; M = json.load(open(f"{C}/eda_artifacts.json")); NUM = M["NUM_COLS"]
Xn = np.load(f"{C}/tr_num.npy", mmap_mode="r"); F = 1_000_000
fs = np.sort(np.random.default_rng(0).choice(F, 100_000, replace=False))
X = np.concatenate([np.asarray(Xn[fs[s:s+20000]]) for s in range(0, len(fs), 20000)])
for nb in (16, 32):
    E = np.nanquantile(X, np.linspace(0, 1, nb + 1), axis=0).T
    uniq = np.array([np.unique(e[~np.isnan(e)]).size - 1 for e in E])        # effective bins
    mode_share = np.array([np.max(np.unique(x[~np.isnan(x)], return_counts=True)[1]) / max((~np.isnan(x)).sum(), 1) for x in X.T]) if nb == 16 else mode_share
    print(f"n_bins={nb}: effective bins per column  median {np.median(uniq):.0f} | cols with <50% bins usable {np.mean(uniq < nb/2):.2f} "
          f"| cols with <=4 usable {np.mean(uniq <= 4):.2f} | total usable {uniq.sum()} of {nb*len(NUM)}")
print("columns whose most common value holds >=30% of rows:", int((mode_share >= 0.3).sum()), "| >=60%:", int((mode_share >= 0.6).sum()))
for lo, hi in [(33, 57), (60, 190), (190, 313), (313, 623)]:
    idx = [j for j, c in enumerate(NUM) if lo <= int(c[7:]) < hi]
    print(f"  block {lo}-{hi-1}: n={len(idx)} mode>=30% {int((mode_share[idx] >= .3).sum())} mode>=60% {int((mode_share[idx] >= .6).sum())}")
