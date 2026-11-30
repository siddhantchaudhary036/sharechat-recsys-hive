"""Follow-up to sweep.py LOO: drop the legs that drag the 24-leg equal mean on BOTH halves (each picked on h1 > 0
and 7-8/8 blocks): corrected_d5, corrected_d8, d3_101_bag. Jointly and one at a time; 8 blocks + 200 paired bootstraps on h2.
  python work/blendlab/drop3.py"""
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A
ROOT = Path(__file__).resolve().parents[2]
z = np.load(ROOT / "out/blendlab/pool_v2.npz"); P, y, H, legs = z["P"].astype(np.float64), z["y"].astype(np.int64), int(z["H"]), list(z["legs"])
n, k = P.shape; eq = P.mean(1); blocks = np.array_split(np.arange(n), 8)
def fauc(yy, s):
    r = rankdata(s); n1 = yy.sum(); return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))
h1_pos = [l for l in legs if A(y[:H], np.delete(P[:H], legs.index(l), 1).mean(1)) > A(y[:H], eq[:H])]
print("legs whose drop helps on h1 (pick set):", h1_pos)
rng = np.random.default_rng(1); idx = [H + rng.integers(0, n - H, n - H) for _ in range(200)]
for name, drop in (("drop d5+d8+d3_101", ["corrected_d5", "corrected_d8", "d3_101_bag"]),
                   ("drop d5+d8", ["corrected_d5", "corrected_d8"]),
                   ("drop all h1-positive", h1_pos)):
    keep = [j for j, l in enumerate(legs) if l not in drop]; s = P[:, keep].mean(1)
    bd = [A(y[b], s[b]) - A(y[b], eq[b]) for b in blocks]
    bs = np.array([fauc(y[i], s[i]) - fauc(y[i], eq[i]) for i in idx])
    print(f"{name:22s} legs {len(keep):2d} V2 {A(y, s):.5f} dV2 {A(y, s) - A(y, eq):+.6f} dh1 {A(y[:H], s[:H]) - A(y[:H], eq[:H]):+.6f} "
          f"dh2 {A(y[H:], s[H:]) - A(y[H:], eq[H:]):+.6f} blk+ {sum(x > 0 for x in bd)}/8 boot dh2 [{np.percentile(bs, 2.5):+.6f},{np.percentile(bs, 97.5):+.6f}] P>0 {(bs > 0).mean():.2f}")
