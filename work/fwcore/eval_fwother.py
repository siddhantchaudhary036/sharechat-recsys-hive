"""Paired V2 + swap into FINAL23c for fwneg (negds + fw {54:1.5, 530:1.5}) and fwdrift (drift_pruned + same fw)."""
import contextlib, io, runpy, json, numpy as np
from sklearn.metrics import roc_auc_score as A
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path("work/timescreen/blends.py")
V, yv, C, H = g["V"], g["yv"], g["C"], g["H"]
V["n1bA"] = np.load("out/timescreen/n1b/A_past_va.npy").astype(np.float64)
for k, ss in (("B_fw54", (0, 1, 2)), ("fw54", (0, 1)), ("A_fw54", (0, 1, 2))):
    V[k] = np.mean([np.load(f"out/tabr/n2/V2/{k}_s{s}_va.npy").astype(np.float64) for s in ss], 0)
V["fwbag"] = np.mean([np.load(f"out/fwbag/fwbag15x530_s{s}_v2.npy").astype(np.float64) for s in range(10, 15)], 0)
legs = [l for l in C["B6_swap_ourxgb_for_new"] + ["n1bA", "B_fw54"] if l not in ("corrected_d5", "corrected_d8", "d3_101_bag")] + ["fw54", "A_fw54"]
legs = [l if l != "bagcs" else "fwbag" for l in legs]; assert len(legs) == 23
sc = lambda p: (A(yv, p), A(yv[:H], p[:H]), A(yv[H:], p[H:])); base = sum(V[l] for l in legs) / 23; b0 = sc(base)
print("FINAL23c V2 %.6f" % b0[0]); blocks = np.array_split(np.arange(len(yv)), 8); out = {}
for fm, leg, plainp, seeds in (("fwneg", "negds", "out/timescreen/chow/negds_s{}_v2.npy", (20, 21, 22, 23, 24)),
                               ("fwdrift", "drift_pruned", "out/timescreen/pruned/driftall_s{}_v2.npy", (0, 1, 2))):
    P = {s: np.load(f"out/fwbag/{fm}_s{s}_v2.npy").astype(np.float64) for s in seeds}; Q = {s: np.load(plainp.format(s)).astype(np.float64) for s in seeds}
    for s in seeds:
        a, p = sc(P[s]), sc(Q[s]); print(f"{fm}_s{s} V2 {a[0]:.5f} vs plain {p[0]:.5f}: {a[0]-p[0]:+.5f} h1 {a[1]-p[1]:+.5f} h2 {a[2]-p[2]:+.5f}")
    fv, pv = np.mean(list(P.values()), 0), np.mean(list(Q.values()), 0); f, p = sc(fv), sc(pv)
    print("  plain family == blend leg V2:", np.allclose(pv, V[leg], atol=1e-6))
    sw = base + (fv - V[leg]) / 23; s3 = sc(sw); up = int(sum(A(yv[k], sw[k]) > A(yv[k], base[k]) for k in blocks))
    out[fm] = dict(fam=f, plain=p, d=[f[i] - p[i] for i in range(3)], swap=[s3[i] - b0[i] for i in range(3)], blocks=up)
    print(f"{fm} family {f[0]:.6f} vs plain {p[0]:.6f}: d {f[0]-p[0]:+.6f} h1 {f[1]-p[1]:+.6f} h2 {f[2]-p[2]:+.6f} | swap into FINAL23c d {s3[0]-b0[0]:+.6f} h1 {s3[1]-b0[1]:+.6f} h2 {s3[2]-b0[2]:+.6f} {up}/8")
json.dump(out, open("work/fwcore/eval_fwother.json", "w"), indent=1)
