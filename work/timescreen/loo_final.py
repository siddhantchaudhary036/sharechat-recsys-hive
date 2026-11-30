"""Leave-one-out ablation of the final equal-mean candidate (23 legs = TS_A minus dart + N1b A + B), V2 only, CPU,
no files written except results/loo_final.json. Delta = AUC(mean of 22) - AUC(mean of 23); negative = the leg helps.
  python work/timescreen/loo_final.py
"""
import contextlib, io, json, runpy
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score as A
ROOT = Path(__file__).resolve().parents[2]
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(str(ROOT / "work/timescreen/blends.py"))
V, yv, C, H = g["V"], g["yv"], g["C"], g["H"]
legs = [l for l in C["B6_swap_ourxgb_for_new"] if l != "dart"]
V["n1bA"] = np.load(ROOT / "out/timescreen/n1b/A_past_va.npy").astype(np.float64)
V["n1bB"] = np.load(ROOT / "out/timescreen/n1b/B_pastH_va.npy").astype(np.float64)
legs += ["n1bA", "n1bB"]; n = len(legs); S = sum(V[l] for l in legs)
blocks = np.array_split(np.arange(len(yv)), 8)
def sc(p): return A(yv, p), A(yv[:H], p[:H]), A(yv[H:], p[H:])
base = sc(S / n); out = {"n": n, "base": base, "loo": {}}
print(f"{n} legs: V2 {base[0]:.6f} h1 {base[1]:.6f} h2 {base[2]:.6f}")
rows = []
for l in legs:
    p = (S - V[l]) / (n - 1); s = sc(p)
    blk = sum(A(yv[b], p[b]) < A(yv[b], (S / n)[b]) for b in blocks)
    r = dict(leg=l, solo=A(yv, V[l]), d=s[0] - base[0], dh1=s[1] - base[1], dh2=s[2] - base[2], blocks_helped=int(blk))
    rows.append(r); out["loo"][l] = r
for r in sorted(rows, key=lambda r: r["d"]):
    print(f"  drop {r['leg']:18s} solo {r['solo']:.5f}  dV2 {r['d']:+.6f}  dh1 {r['dh1']:+.6f}  dh2 {r['dh2']:+.6f}  leg helps in {r['blocks_helped']}/8 blocks")
(ROOT / "work/timescreen/results/loo_final.json").write_text(json.dumps(out, indent=1))
