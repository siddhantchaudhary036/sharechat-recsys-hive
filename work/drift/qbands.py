"""Quantiles of the top drifting columns per 12h band, train vs test sample (CPU, read-only)."""
import sys, numpy as np
sys.path.insert(0, "work/drift"); import common as c
cols = sys.argv[1].split(",")
J = [c.NUM.index(f) for f in cols]
for f, j in zip(cols, J):
    print(f"== {f}  (q10 / q50 / q90 / NaN%)")
    for part, H in (("tr", c.H_TR), ("te", c.H_TE)):
        src = c._tr["num"] if part == "tr" else c._te["num"]
        for lo in range(0 if part == "tr" else 72, 72 if part == "tr" else 150, 12):
            r = c.sample((H >= lo) & (H < lo + 12), 20000, lo); x = np.asarray(src[r, j], np.float64)
            q = np.nanpercentile(x, [10, 50, 90]) if np.isfinite(x).any() else [np.nan] * 3
            print(f"  {part} [{lo:3d},{lo+12:3d})h  {q[0]:12.4g} {q[1]:12.4g} {q[2]:12.4g}  nan {np.isnan(x).mean()*100:4.1f}%")
