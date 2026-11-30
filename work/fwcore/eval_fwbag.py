"""Fetch my fwbag* chow outputs to out/fwbag/ and score them: solo V2/h1/h2 per seed + family, paired vs plain bagcs,
and blend delta of swapping the bagcs leg in FINAL23 (= build_final22.py --plus-afw54 legs, V2 side only).
  python work/fwcore/eval_fwbag.py fwbag15 fwbag2 ...
"""
import contextlib, io, json, os, runpy, subprocess, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score as A
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "out/fwbag"; D.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "PYTHONIOENCODING": "utf-8", "MSYS_NO_PATHCONV": "1", "MODAL_PROFILE": "modal-acct-c"}
FAMS = sys.argv[1:]; SEEDS = (10, 11, 12, 13, 14)
for fm in FAMS:
    for s in SEEDS:
        for suf in ("_v2.npy", "_test.npy", "_result.json"):
            dst = D / f"{fm}_s{s}{suf}"
            if not dst.exists():
                subprocess.run(["modal", "volume", "get", "--force", "ts-sharechat", f"/out/{fm}_s{s}{suf}", str(dst)], env=env, capture_output=True)
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(str(ROOT / "work/timescreen/blends.py"))
V, yv, C, H = g["V"], g["yv"], g["C"], g["H"]
V["n1bA"] = np.load(ROOT / "out/timescreen/n1b/A_past_va.npy").astype(np.float64)
V["n1bB"] = np.load(ROOT / "out/timescreen/n1b/B_pastH_va.npy").astype(np.float64)
V["fw54"] = np.mean([np.load(ROOT / f"out/tabr/n2/V2/fw54_s{s}_va.npy").astype(np.float64) for s in (0, 1)], 0)
V["A_fw54"] = np.mean([np.load(ROOT / f"out/tabr/n2/V2/A_fw54_s{s}_va.npy").astype(np.float64) for s in (0, 1, 2)], 0)
legs = [l for l in C["B6_swap_ourxgb_for_new"] + ["n1bA", "n1bB"] if l not in ("corrected_d5", "corrected_d8", "d3_101_bag")] + ["fw54", "A_fw54"]
assert len(legs) == 23 and "bagcs" in legs
sc = lambda p: (A(yv, p), A(yv[:H], p[:H]), A(yv[H:], p[H:]))
base = sum(V[l] for l in legs) / 23; b0 = sc(base); print(f"FINAL23 V2 {b0[0]:.6f} h1 {b0[1]:.6f} h2 {b0[2]:.6f}")
plain = {s: np.load(ROOT / f"out/timescreen/chow/bagcs_s{s}_v2.npy").astype(np.float64) for s in SEEDS}
print("plain bagcs family", " ".join(f"{x:.6f}" for x in sc(np.mean(list(plain.values()), 0))))
out = {"final23": b0}
blocks = np.array_split(np.arange(len(yv)), 8)
for fm in FAMS:
    have = [s for s in SEEDS if (D / f"{fm}_s{s}_v2.npy").exists()]
    if not have: print(fm, "no results yet"); continue
    P = {s: np.load(D / f"{fm}_s{s}_v2.npy").astype(np.float64) for s in have}; rows = {}
    for s in have:
        a, p = sc(P[s]), sc(plain[s]); rows[s] = dict(v2=a[0], h1=a[1], h2=a[2], d=a[0] - p[0], dh1=a[1] - p[1], dh2=a[2] - p[2])
        print(f"{fm}_s{s} V2 {a[0]:.5f} h1 {a[1]:.5f} h2 {a[2]:.5f} | vs plain {a[0]-p[0]:+.5f} h1 {a[1]-p[1]:+.5f} h2 {a[2]-p[2]:+.5f}")
    fv = np.mean([P[s] for s in have], 0); pv = np.mean([plain[s] for s in have], 0); f, p = sc(fv), sc(pv)
    sw = base + (fv - V["bagcs"]) / 23 if len(have) == 5 else None
    r = dict(seeds=have, fam=f, fam_d=[f[i] - p[i] for i in range(3)], per_seed=rows)
    print(f"{fm} family ({len(have)} seeds) V2 {f[0]:.6f} h1 {f[1]:.6f} h2 {f[2]:.6f} | vs plain {f[0]-p[0]:+.6f} h1 {f[1]-p[1]:+.6f} h2 {f[2]-p[2]:+.6f}")
    if sw is not None:
        s3 = sc(sw); r["swap"] = [s3[i] - b0[i] for i in range(3)]
        r["swap_blocks_up"] = int(sum(A(yv[b], sw[b]) > A(yv[b], base[b]) for b in blocks))
        print(f"  swap into FINAL23: V2 {s3[0]:.6f} d {s3[0]-b0[0]:+.6f} h1 {s3[1]-b0[1]:+.6f} h2 {s3[2]-b0[2]:+.6f} blocks up {r['swap_blocks_up']}/8")
    out[fm] = r
json.dump(out, open(ROOT / "work/fwcore/eval_fwbag.json", "w"), indent=1, default=float)
