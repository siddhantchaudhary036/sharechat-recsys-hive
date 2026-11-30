"""Fetch tri* V2 + FULL preds from chow and score: solo vs plain bagcs (same seed); blend vs FINAL23c (+1 leg / +3 legs)."""
import contextlib, io, runpy, glob, json, os, subprocess
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score as A
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "out/fwcore/tri"; D.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "MODAL_PROFILE": "modal-acct-c", "PYTHONIOENCODING": "utf-8"}
ARMS = [("tri530", 10), ("tri15", 11), ("tri541", 12)]
for t, s in ARMS:
    for rem in (f"out/{t}_s{s}_v2.npy", f"out/FULL_{t}_s{s}_test.npy", f"out/FULL_{t}_s{s}_result.json"):
        subprocess.run(["modal", "volume", "get", "ts-sharechat", rem, str(D / Path(rem).name), "--force"], env=env, capture_output=True)
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(str(ROOT / "work/timescreen/blends.py"))
V, yv, C, H = g["V"], g["yv"], g["C"], g["H"]
ld = lambda p: np.load(p).astype(np.float64)
V["n1bA"] = ld(ROOT / "out/timescreen/n1b/A_past_va.npy")
V["fw54"] = np.mean([ld(ROOT / f"out/tabr/n2/V2/fw54_s{s}_va.npy") for s in (0, 1)], 0)
for arm in ("A_fw54", "B_fw54"): V[arm] = np.mean([ld(f) for f in sorted(glob.glob(str(ROOT / f"out/tabr/n2/V2/{arm}_s*_va.npy")))], 0)
V["fwbag"] = np.mean([ld(ROOT / f"out/fwbag/fwbag15x530_s{s}_v2.npy") for s in range(10, 15)], 0)
f23c = ['cb', 'nn', 'tf', 'lgb31ord', 'mini101_bag', 'miniraw101_bag', 'minitop250_bag', 'corrected_cat_bag', 'tabm_ple', 'tabm_ple32',
        'tabm_rawple', 'tabm_raw42', 'tabm_raw48', 'realmlp', 'drift_pruned', 'fwbag', 'negds', 'stablecore', 'dart', 'n1bA', 'B_fw54', 'fw54', 'A_fw54']
blocks = np.array_split(np.arange(len(yv)), 8); ev = lambda ls: sum(V[l] for l in ls) / len(ls); base = ev(f23c); b2 = A(yv, base)
print(f"FINAL23c V2 {b2:.6f}"); out = {}
for t, s in ARMS:
    v = ld(D / f"{t}_s{s}_v2.npy"); V[t] = v; pl = ld(ROOT / f"out/timescreen/chow/bagcs_s{s}_v2.npy")
    out[t] = dict(solo=A(yv, v), d_vs_plain=A(yv, v) - A(yv, pl), dh1=A(yv[:H], v[:H]) - A(yv[:H], pl[:H]), dh2=A(yv[H:], v[H:]) - A(yv[H:], pl[H:]))
    print(t, {k: round(x, 6) for k, x in out[t].items()})
V["tri"] = np.mean([V[t] for t, _ in ARMS], 0); print("tri leg solo", round(A(yv, V["tri"]), 6))
for name, ls in (("+tri (1 leg)", f23c + ["tri"]), ("+3 legs", f23c + [t for t, _ in ARMS]), ("fwbag -> tri", [l if l != "fwbag" else "tri" for l in f23c])):
    p = ev(ls); r = dict(d=A(yv, p) - b2, dh1=A(yv[:H], p[:H]) - A(yv[:H], base[:H]), dh2=A(yv[H:], p[H:]) - A(yv[H:], base[H:]),
                         blocks=int(sum(A(yv[k], p[k]) > A(yv[k], base[k]) for k in blocks))); out[name] = r
    print(f"{name:14s} d {r['d']:+.6f} h1 {r['dh1']:+.6f} h2 {r['dh2']:+.6f} blocks {r['blocks']}/8")
(ROOT / "work/fwcore/eval_tri.json").write_text(json.dumps(out, indent=1))
