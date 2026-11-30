"""fwcore eval: stable-core fw54 2x / 3x (6 seeds) vs plain stable core, solo + swap into FINAL23b's equal mean (V2)."""
import contextlib, io, runpy, glob, json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score as A
ROOT = Path(__file__).resolve().parents[2]
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(str(ROOT / "work/timescreen/blends.py"))
V, yv, C, H = g["V"], g["yv"], g["C"], g["H"]
ld = lambda p: np.load(p).astype(np.float64)
V["n1bA"] = ld(ROOT / "out/timescreen/n1b/A_past_va.npy")
V["fw54"] = np.mean([ld(ROOT / f"out/tabr/n2/V2/fw54_s{s}_va.npy") for s in (0, 1)], 0)
for arm in ("A_fw54", "B_fw54"): V[arm] = np.mean([ld(f) for f in sorted(glob.glob(str(ROOT / f"out/tabr/n2/V2/{arm}_s*_va.npy")))], 0)
plain = {s: ld(ROOT / f"out/timescreen/chow/stablecore_s{s}_v2.npy") for s in range(30, 36)}
blocks = np.array_split(np.arange(len(yv)), 8); out = {}
f23b = [l for l in C["B6_swap_ourxgb_for_new"] if l not in ("corrected_d5", "corrected_d8", "d3_101_bag")] + ["n1bA", "B_fw54", "fw54", "A_fw54"]
assert len(f23b) == 23
ev = lambda ls: sum(V[l] for l in ls) / len(ls); base = ev(f23b); b2 = A(yv, base); print(f"FINAL23b V2 {b2:.6f}; stablecore leg {A(yv, V['stablecore']):.6f}")
for w in (2, 3):
    fw = {s: ld(ROOT / f"out/fwcore/fwsc{w}_s{s}_v2.npy") for s in range(30, 36)}
    per = [A(yv, fw[s]) - A(yv, plain[s]) for s in range(30, 36)]
    leg = np.mean(list(fw.values()), 0); V[f"fwsc{w}"] = leg
    sw = ev([l if l != "stablecore" else f"fwsc{w}" for l in f23b]); ad = ev(f23b + [f"fwsc{w}"])
    r = dict(per_seed=[round(x, 6) for x in per], seeds_up=int(sum(x > 0 for x in per)), leg_v2=A(yv, leg),
             leg_d=A(yv, leg) - A(yv, V["stablecore"]), leg_dh1=A(yv[:H], leg[:H]) - A(yv[:H], V["stablecore"][:H]),
             leg_dh2=A(yv[H:], leg[H:]) - A(yv[H:], V["stablecore"][H:]))
    for nm, p in (("swap", sw), ("add", ad)):
        r[nm] = dict(d=A(yv, p) - b2, dh1=A(yv[:H], p[:H]) - A(yv[:H], base[:H]), dh2=A(yv[H:], p[H:]) - A(yv[H:], base[H:]),
                     blocks=int(sum(A(yv[k], p[k]) > A(yv[k], base[k]) for k in blocks)))
    out[f"fw{w}"] = r
    print(f"fw54 {w}x: per-seed {r['per_seed']} ({r['seeds_up']}/6 up); 6-seed leg {r['leg_v2']:.6f} (d {r['leg_d']:+.6f}, h1 {r['leg_dh1']:+.6f}, h2 {r['leg_dh2']:+.6f})")
    for nm in ("swap", "add"): print(f"   {nm} into FINAL23b: d {r[nm]['d']:+.6f} h1 {r[nm]['dh1']:+.6f} h2 {r[nm]['dh2']:+.6f} blocks {r[nm]['blocks']}/8")
(ROOT / "work/fwcore/eval_fw.json").write_text(json.dumps(out, indent=1))
