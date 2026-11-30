# Conditional (stratified) AUC of every raw numeric column given the NN score, vs given the XGB score.
# Rows: K3 validation window [1.0M, N), every 2nd row. A feature whose AUC inside NN-score strata is far from 0.5 carries
# signal the NN leaves on the table (or uses non-monotonically within a stratum).
import sys, numpy as np, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
sys.path.insert(0, ".")
from common import *
from scipy.stats import rankdata
Y = y(); f = "K3"; F = FOLDS[f]
sel = np.arange(F, N, 2); yv = Y[sel]; pn = nn(f)[sel - F]; px = xgb(f)[sel - F]
NB = 100
def strata(p):
    q = np.quantile(p, np.linspace(0, 1, NB + 1)); return np.clip(np.searchsorted(q[1:-1], p, "right"), 0, NB - 1)
bn, bx = strata(pn), strata(px)
def cauc(x, b):
    x = np.where(np.isnan(x), -1e30, x).astype(np.float64)
    gx = rankdata(x, method="dense")
    key = b.astype(np.float64) * (gx.max() + 1) + gx
    r = rankdata(key, method="average")
    cnt = np.bincount(b, minlength=NB); start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    rib = r - start[b]
    npos = np.bincount(b, weights=yv, minlength=NB); nneg = cnt - npos
    U = np.bincount(b, weights=rib * yv, minlength=NB) - npos * (npos + 1) / 2
    return U.sum() / (npos * nneg).sum()
pf = pq.ParquetFile(f"{ROOT}/data/sharechat/train.parquet")
types = {fl.name: str(fl.type) for fl in pf.schema_arrow}
NUM = [c for c, t in types.items() if not t.startswith("list") and t not in ("string",) and c not in ("request_id", "watched", "feature1")]
print("numeric cols", len(NUM))
res = []
loc = sel - F  # positions within rows [F, N)
rg0 = F // 100_000
for s in range(0, len(NUM), 60):
    cols = NUM[s:s + 60]; parts = []
    for g in range(rg0, pf.metadata.num_row_groups):
        t = pf.read_row_group(g, columns=cols)
        parts.append(np.column_stack([pc.cast(t[c], pa.float64()).to_numpy(zero_copy_only=False) for c in cols]).astype(np.float32))
    X = np.concatenate(parts)[loc]; del parts
    for j, c in enumerate(cols):
        x = X[:, j]
        if np.nanstd(x) == 0: continue
        ok = ~np.isnan(x)
        res.append((c, auc(yv[ok], x[ok]) if ok.sum() > 1000 else np.nan, cauc(x, bn), cauc(x, bx), np.isnan(x).mean()))
    print(s, flush=True)
extra = {"xgb_pred": px, "nn_pred": pn, "lat_30_46": col("lat_30_46")[sel], "dot_30_46": col("dot_30_46")[sel],
         "dot_32_43": col("dot_32_43")[sel], "hour": col("hour")[sel].astype(float), "unull": col("unull")[sel].astype(float),
         "log_item_cnt": np.log1p(np.maximum(fit_counts(col("feature18"), F)[sel], 0)).astype(float),
         "log_auth_cnt": np.log1p(np.maximum(fit_counts(col("feature23"), F)[sel], 0)).astype(float),
         "item_te": fit_te(col("feature18"), Y, F)[sel], "auth_te": fit_te(col("feature23"), Y, F)[sel]}
for c, x in extra.items():
    res.append((c, auc(yv, x), cauc(x, bn), cauc(x, bx), 0.0))
res.sort(key=lambda r: -abs(r[2] - 0.5))
import json; json.dump(res, open("a4_condauc.json", "w"))
print(f"{'feature':<16}{'AUC':>8}{'cAUC|NN':>9}{'cAUC|XGB':>10}{'nan%':>7}")
for r in res[:45]:
    print(f"{r[0]:<16}{r[1]:>8.4f}{r[2]:>9.4f}{r[3]:>10.4f}{100*r[4]:>7.1f}")
print("... largest |cAUC|XGB - .5| for reference")
for r in sorted(res, key=lambda r: -abs(r[3] - 0.5))[:15]:
    print(f"{r[0]:<16}{r[1]:>8.4f}{r[2]:>9.4f}{r[3]:>10.4f}{100*r[4]:>7.1f}")
