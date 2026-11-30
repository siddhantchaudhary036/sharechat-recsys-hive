"""Local (CPU, free) blend analysis on fold valid preds saved by train_cv: any XGB ref x any CatBoost, logit space,
weight picked leave-one-fold-out (honest). Usage: python sid/blend_local.py <xgb_label> <cb_label> [<cb_label> ...]"""
import sys, json, os
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import blend_lab as B

CACHE = B.ROOT / "out/sid/blend_preds"; CACHE.mkdir(parents=True, exist_ok=True)
FOLDS = os.environ.get("SID_FOLDS", ",".join(B.FOLDS)).split(","); WS = np.round(np.arange(0.0, 0.71, 0.05), 2)

def get(rel):
    p = CACHE / rel.replace("/", "__")
    if not p.exists(): p.write_bytes(b"".join(B.vol.read_file(rel)))
    return np.load(p)

def cfg_of(label):
    if label == "champion": return B.HX
    for s in B.STEPS.values():
        if label in s: return B.key(s[label])
    raise KeyError(label)

def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def main(xl, cls):
    y = get("cache/y.npy"); N = len(y); hx = cfg_of(xl); hc = [cfg_of(c) for c in cls]
    ref = {f: B.vj(f"results/CV/{B.HX}__{f}.json")["auc"] for f in FOLDS}
    rows = {}
    for f in FOLDS:
        F ={"K1": 600_000, "V1": 800_000, "K3": 1_000_000, "V2": 1_150_000}[f]; yv = y[F:N]
        zx = logit(get(f"results/CV/{hx}__{f}_va.npy")); zc = np.mean([logit(get(f"results/CV/{h}__{f}_va.npy")) for h in hc], 0)
        rows[f] = dict(x=roc_auc_score(yv, zx), c=roc_auc_score(yv, zc), corr=float(np.corrcoef(zx, zc)[0, 1]),
                       bl={w: roc_auc_score(yv, (1 - w) * zx + w * zc) for w in WS})
    lofo = []
    for f in FOLDS:
        wb = max(WS, key=lambda w: np.mean([rows[g]["bl"][w] for g in FOLDS if g != f])); lofo.append((f, wb, rows[f]["bl"][wb]))
    print(f"XGB={xl} ({hx})  CB={'+'.join(cls)}")
    print(" fold   champ    xgb      cb     corr   w   honest  Δ vs champ  Δ vs xgb")
    for f, wb, b in lofo:
        r = rows[f]; print(f" {f:4s} {ref[f]:.5f} {r['x']:.5f} {r['c']:.5f} {r['corr']:.4f} {wb:.2f} {b:.5f}  {b - ref[f]:+.5f}  {b - r['x']:+.5f}")
    d0 = np.array([b - ref[f] for f, _, b in lofo]); d1 = np.array([b - rows[f]["x"] for f, _, b in lofo])
    print(f" mean honest Δ vs champion {d0.mean():+.5f} ({(d0 > 0).sum()}/{len(FOLDS)} up) | vs this XGB {d1.mean():+.5f} ({(d1 > 0).sum()}/{len(FOLDS)} up)")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
