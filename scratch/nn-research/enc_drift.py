# Are the out-of-range columns (feature255..286 family) time proxies? Spearman corr with the row timestamp on train,
# univariate AUC, train-vs-test adversarial AUC, and the same for their pairwise differences. Diagnostic only.
import json, numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
C = "out/sid"; NUM = json.load(open(f"{C}/eda_artifacts.json"))["NUM_COLS"]; col = {c: j for j, c in enumerate(NUM)}
tr = np.load(f"{C}/tr_num.npy", mmap_mode="r"); te = np.load(f"{C}/te_num.npy", mmap_mode="r")
y = np.load(f"{C}/y.npy"); t = np.load(f"{C}/tr_tms.npy")
r = np.random.default_rng(0); a = np.sort(r.choice(tr.shape[0], 150_000, replace=False)); b = np.sort(r.choice(te.shape[0], 150_000, replace=False))
cs = [f"feature{i}" for i in range(252, 290) if f"feature{i}" in col]
A = np.asarray(tr[a])[:, [col[c] for c in cs]].astype(float); B = np.asarray(te[b])[:, [col[c] for c in cs]].astype(float)
def adv(x1, x2):
    v = np.r_[x1, x2]; l = np.r_[np.zeros(len(x1)), np.ones(len(x2))]; ok = ~np.isnan(v); return roc_auc_score(l[ok], v[ok])
rows = []
for j, c in enumerate(cs):
    x = A[:, j]; ok = ~np.isnan(x)
    rows.append((c, round(spearmanr(x[ok], t[a][ok])[0], 3), round(roc_auc_score(y[a][ok], x[ok]), 3), round(adv(A[:, j], B[:, j]), 3),
                 round(float(np.nanmean(B[:, j] > np.nanmax(A[:, j]))), 3)))
print("col, spearman(time), label AUC, train-vs-test AUC, test>train-max share")
for rr in rows: print(rr)
for c1, c2 in [("feature255", "feature276"), ("feature261", "feature279"), ("feature270", "feature282"), ("feature279", "feature261")]:
    d1 = A[:, cs.index(c1)] - A[:, cs.index(c2)]; d2 = B[:, cs.index(c1)] - B[:, cs.index(c2)]; ok = ~np.isnan(d1)
    print("diff", c1, c2, "spearman(time)", round(spearmanr(d1[ok], t[a][ok])[0], 3), "label AUC", round(roc_auc_score(y[a][ok], d1[ok]), 3),
          "train-vs-test AUC", round(adv(d1, d2), 3))
