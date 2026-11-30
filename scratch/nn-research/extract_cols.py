# Extract the few train columns needed for NN-vs-XGB segment analysis into a local npy cache (read-only on data/).
# Usage: python extract_cols.py <out_dir>
import sys, os, numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
TR = "data/sharechat/train.parquet"
STRS = ["feature5", "feature18", "feature23", "feature20", "feature13", "feature21", "feature22"]
NUMS = ["feature3", "feature37", "feature53", "feature33", "feature36", "feature39", "feature47", "feature50",
        "feature418", "feature419", "feature60", "feature73", "feature488", "feature500"]
EPO = ["feature1", "feature57", "feature58", "feature59"]
LISTS = ["feature30", "feature46", "feature32", "feature43", "feature26", "feature40"]
pf = pq.ParquetFile(TR)
acc = {c: [] for c in STRS + NUMS + EPO}
lst = {c: [] for c in LISTS}; lnull = {c: [] for c in LISTS}
for i in range(pf.metadata.num_row_groups):
    t = pf.read_row_group(i, columns=STRS + NUMS + EPO + LISTS)
    for c in STRS:
        acc[c].append(t[c].to_pandas().to_numpy(object))
    for c in NUMS:
        acc[c].append(pc.cast(t[c], pa.float64()).to_numpy(zero_copy_only=False).astype(np.float32))
    for c in EPO:
        acc[c].append(pc.cast(t[c], pa.int64()).to_numpy(zero_copy_only=False))
    for c in LISTS:
        col = t[c].combine_chunks(); nl = col.is_null().to_numpy(zero_copy_only=False)
        flat = pc.list_flatten(col).to_numpy(zero_copy_only=False).astype(np.float32)
        out = np.zeros((len(col), 32), np.float32); out[~nl] = flat.reshape(-1, 32)
        lst[c].append(out); lnull[c].append(nl)
    print(i, t.num_rows, flush=True); del t
for c in STRS:
    codes, _ = pd.factorize(np.concatenate(acc[c]), use_na_sentinel=True)
    np.save(f"{OUT}/{c}.npy", codes.astype(np.int32))
for c in NUMS:
    np.save(f"{OUT}/{c}.npy", np.concatenate(acc[c]))
for c in EPO:
    np.save(f"{OUT}/{c}.npy", np.concatenate(acc[c]))
for c in LISTS:
    np.save(f"{OUT}/{c}.npy", np.concatenate(lst[c])); np.save(f"{OUT}/{c}_null.npy", np.concatenate(lnull[c]))
print("done")
