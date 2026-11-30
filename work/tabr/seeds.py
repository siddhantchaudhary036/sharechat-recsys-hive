"""Per-seed last-epoch AUCs for an arm and the logit-averaged seed bag, per local fold."""
import glob, json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
arm = sys.argv[1]
for f in ["K1", "V1", "K3", "V2"]:
    ps = sorted(glob.glob(os.path.join(ROOT, "out", "tabr", "preds", f"{arm}__{f}__s*.npy")))
    if not ps:
        continue
    m = json.load(open(os.path.join(ROOT, "out", "tabr", "prep", f, "meta.json")))
    y = np.load(os.path.join(ROOT, "out", "tabr", "prep", f, "y.npy"))[m["NF"]:]
    P = [np.clip(np.load(p).astype(np.float64), 1e-7, 1 - 1e-7) for p in ps]
    single = [roc_auc_score(y, p) for p in P]
    bag = roc_auc_score(y, np.mean([np.log(p / (1 - p)) for p in P], 0))
    c = np.corrcoef(P[0], P[1])[0, 1] if len(P) > 1 else float("nan")
    print(f"{arm} {f}: seeds {' '.join(f'{a:.5f}' for a in single)} | bag{len(P)} {bag:.5f} | corr s0-s1 {c:.4f}")
