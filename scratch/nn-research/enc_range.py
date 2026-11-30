# Out-of-range check for PLE edges: share of TEST rows above the max / below the min of the full-train quantile
# edges (q=0 / q=1 on a 200k train sample), per numeric column. Diagnostic only: test is only read, nothing is fit on it.
import json, numpy as np
C = "out/sid"; NUM = json.load(open(f"{C}/eda_artifacts.json"))["NUM_COLS"]
tr = np.load(f"{C}/tr_num.npy", mmap_mode="r"); te = np.load(f"{C}/te_num.npy", mmap_mode="r")
r = np.random.default_rng(0)
a = np.sort(r.choice(tr.shape[0], 200_000, replace=False)); b = np.sort(r.choice(te.shape[0], 200_000, replace=False))
A = np.concatenate([np.asarray(tr[a[s:s+20000]]) for s in range(0, len(a), 20000)])
B = np.concatenate([np.asarray(te[b[s:s+20000]]) for s in range(0, len(b), 20000)])
lo, hi = np.nanquantile(A, 0.0, 0), np.nanquantile(A, 1.0, 0); q99 = np.nanquantile(A, 0.99, 0)
above = np.nanmean(B > hi, 0); below = np.nanmean(B < lo, 0); a99 = np.nanmean(B > q99, 0)
skip = {"feature57", "feature58", "feature59"}
idx = [j for j, c in enumerate(NUM) if c not in skip]
print("columns with >1% of test rows above train max:", int((above[idx] > 0.01).sum()), "| >0.1%:", int((above[idx] > 0.001).sum()))
print("columns with >2% of test rows above train q99 (expected 1%):", int((a99[idx] > 0.02).sum()))
worst = sorted([(round(float(above[j]), 4), NUM[j]) for j in idx], reverse=True)[:12]; print("worst above-max:", worst)
print("worst below-min:", sorted([(round(float(below[j]), 4), NUM[j]) for j in idx], reverse=True)[:6])
