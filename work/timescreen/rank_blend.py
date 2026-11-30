"""Does the dead rank:pairwise XGB (rankpw_s0b, V2 0.83646) still help the blend? CPU, V2 only, no files written.
Rank scores -> probability by a Platt map fit on V2 h1 labels only (train-side statistic; no rank averaging).
Base = B6_swap_ourxgb_for_new (current best fixed-rule candidate). Control = adding its logistic twin driftall_s0 the same way.
  python work/timescreen/rank_blend.py
"""
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as A
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
src = (ROOT / "work/timescreen/blends.py").read_text().split("if S1: C[\"ref_S1_all19\"] = S1")[0]
g = {"__file__": str(ROOT / "work/timescreen/blends.py"), "__name__": "blends_noexec"}; exec(compile(src, "blends.py", "exec"), g)
V, C, yv, H = g["V"], g["C"], g["yv"], g["H"]
legs = C["B6_swap_ourxgb_for_new"]; n = len(legs)
pv6 = sum(V[l] for l in legs) / n
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
lv6 = sum(lg(V[l]) for l in legs) / n
h1, h2 = slice(0, H), slice(H, None)
blocks = np.array_split(np.arange(len(yv)), 8)

def platt(s):
    m = LogisticRegression(C=1e6, max_iter=1000).fit(s[h1].reshape(-1, 1), yv[h1])
    return m.decision_function(s.reshape(-1, 1))          # logit of the Platt-mapped probability

def rep(name, p, ref):
    d = [A(yv[b], p[b]) - A(yv[b], ref[b]) for b in blocks]
    print(f"  {name:34s} V2 {A(yv, p):.5f}  h1 {A(yv[h1], p[h1]):.5f}  h2 {A(yv[h2], p[h2]):.5f}  "
          f"dV2 {A(yv, p) - A(yv, ref):+.6f}  dh2 {A(yv[h2], p[h2]) - A(yv[h2], ref[h2]):+.6f}  blk>0 {sum(x > 0 for x in d)}/8")

rank = np.load(ROOT / "out/timescreen/chow/rankpw_s0b_v2.npy").astype(np.float64)
twin = np.load(ROOT / "out/timescreen/pruned/driftall_s0_v2.npy").astype(np.float64)
print(f"B6: {n} legs, V2 {A(yv, pv6):.5f} h1 {A(yv[h1], pv6[h1]):.5f} h2 {A(yv[h2], pv6[h2]):.5f}")
print(f"rank leg V2 {A(yv, rank):.5f} | logistic twin V2 {A(yv, twin):.5f}")
print(f"spearman rank vs B6 {spearmanr(rank, pv6)[0]:.4f}, twin vs B6 {spearmanr(twin, pv6)[0]:.4f}, rank vs twin {spearmanr(rank, twin)[0]:.4f}")

zr = platt(rank); pr = 1 / (1 + np.exp(-zr)); zt = lg(twin)
print("\nequal weight, one more leg (fixed rule):")
rep("B6 + rank   (prob mean)", (n * pv6 + pr) / (n + 1), pv6)
rep("B6 + twin   (prob mean, control)", (n * pv6 + twin) / (n + 1), pv6)
rep("B6 + rank   (logit mean)", (n * lv6 + zr) / (n + 1), lv6)
rep("B6 + twin   (logit mean, control)", (n * lv6 + zt) / (n + 1), lv6)

print("\ndiagnostic only (fitted weights are banned for files): w picked on h1, read on h2")
for nm, p in (("rank", pr), ("twin", twin)):
    ws = [0.02, 0.05, 0.1, 0.2, 0.3]
    s1 = [A(yv[h1], ((1 - w) * pv6 + w * p)[h1]) for w in ws]; wb = ws[int(np.argmax(s1))]
    for w in ws:
        q = (1 - w) * pv6 + w * p
        print(f"  {nm} w={w:.2f}  dh1 {A(yv[h1], q[h1]) - A(yv[h1], pv6[h1]):+.6f}  dh2 {A(yv[h2], q[h2]) - A(yv[h2], pv6[h2]):+.6f}" + ("  <- h1 pick" if w == wb else ""))
