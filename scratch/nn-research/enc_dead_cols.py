# Univariate |AUC-0.5| of every numeric column on a fit-window sample (rows < 1.0M) vs on later rows (>= 1.0M):
# counts dead columns (candidates for pruning from the NN input) and checks for strength decay over time.
import json, numpy as np
from sklearn.metrics import roc_auc_score
C = "out/sid"; M = json.load(open(f"{C}/eda_artifacts.json")); NUM = M["NUM_COLS"]
Xn = np.load(f"{C}/tr_num.npy", mmap_mode="r"); y = np.load(f"{C}/y.npy"); F = 1_000_000; N = len(y)
r = np.random.default_rng(1); fs = np.sort(r.choice(F, 150_000, replace=False)); vs = np.sort(r.choice(np.arange(F, N), 150_000, replace=False))
Af, Av = np.asarray(Xn[fs]), np.asarray(Xn[vs])
def st(x, yy):
    ok = ~np.isnan(x)
    if ok.sum() < 1000 or np.unique(x[ok]).size < 2: return 0.0, np.unique(x[ok]).size
    return abs(roc_auc_score(yy[ok], x[ok]) - 0.5), np.unique(x[ok]).size
rows = []
for j, c in enumerate(NUM):
    sf, nu = st(Af[:, j], y[fs]); sv, _ = st(Av[:, j], y[vs]); rows.append((c, sf, sv, nu, float(np.isnan(Af[:, j]).mean())))
def grp(c):
    i = int(c[7:]); return "33-56" if i < 57 else ("57-59" if i < 60 else ("60-189" if i < 190 else ("190-312" if i < 313 else "313-622")))
out = {}
for g in ["33-56", "57-59", "60-189", "190-312", "313-622"]:
    rr = [x for x in rows if grp(x[0]) == g]
    out[g] = dict(n=len(rr), dead_lt_0005=sum(x[1] < 0.005 for x in rr), dead_lt_002=sum(x[1] < 0.02 for x in rr),
                  const=sum(x[3] < 2 for x in rr), lowcard_le16=sum(x[3] <= 16 for x in rr),
                  mean_fit=float(np.mean([x[1] for x in rr])), mean_valid=float(np.mean([x[2] for x in rr])))
    print(g, out[g])
print("feature3", [x for x in rows if x[0] == "feature3"])
json.dump(dict(groups=out, cols=rows), open("scratch/nn-research/enc_dead_cols.json", "w"), indent=0, default=float)
