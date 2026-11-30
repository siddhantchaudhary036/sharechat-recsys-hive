"""Correlation + blend analysis across all 150k-sandbox val preds in preds/.

Every candidate must share the identical val rows (last 30k of the first 150k).
Reports per-model AUC, Pearson/Spearman corr vs XGB, and blend AUCs with XGB
at NN weights 0.3/0.5/0.7/0.8 plus the best-weight scan.
"""
import glob, sys
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

files = sorted(glob.glob("preds/preds_*150k*.npz"))
models = {}
y = None
for fp in files:
    z = np.load(fp)
    if y is None:
        y = z["y"]
    if len(z["y"]) != len(y) or not np.array_equal(z["y"], y):
        print(f"SKIP {fp}: val rows differ")
        continue
    tag = fp.split("preds_")[1][:-4]
    models[tag] = z["preds"].astype(np.float64)

if "xgb150k" not in models:
    print("xgb150k preds missing; have:", list(models))
    sys.exit(0)

x = models["xgb150k"]
print(f"val rows {len(y)}, base rate {y.mean():.4f}")
print(f"{'model':22s} {'AUC':>7s} {'pearson':>8s} {'spearman':>8s}  blendAUC w=.3/.5/.7/.8  best")
for tag, p in models.items():
    auc = roc_auc_score(y, p)
    if tag == "xgb150k":
        print(f"{tag:22s} {auc:7.4f}        -        -")
        continue
    pe = np.corrcoef(p, x)[0, 1]
    sp = spearmanr(p, x).statistic
    blends = []
    for w in (0.3, 0.5, 0.7, 0.8):
        blends.append(roc_auc_score(y, w * p + (1 - w) * x))
    ws = np.arange(0.05, 1.0, 0.05)
    best = max(roc_auc_score(y, w * p + (1 - w) * x) for w in ws)
    print(f"{tag:22s} {auc:7.4f} {pe:8.3f} {sp:8.3f}  " +
          "/".join(f"{b:.4f}" for b in blends) + f"  best {best:.4f}")

nn_tags = [t for t in models if t != "xgb150k"]
if len(nn_tags) >= 2:
    ens = np.mean([models[t] for t in nn_tags], axis=0)
    print(f"{'NN-ensemble(all)':22s} {roc_auc_score(y, ens):7.4f} "
          f"{np.corrcoef(ens, x)[0,1]:8.3f} {spearmanr(ens, x).statistic:8.3f}  " +
          "/".join(f"{roc_auc_score(y, w*ens + (1-w)*x):.4f}" for w in (0.3, 0.5, 0.7, 0.8)))
