"""N2 round 3 evaluation (CPU): 3-seed solo V2 per arm, paired per-seed delta vs ctrl (same seed), trend by hour after
the fit end, and the decisive test = replacement inside the FINAL 24-leg pool (out/blendlab/pool_v2.npz):
pool - corrected_d5 - corrected_d8 + arm, equal prob mean, 8 blocks. Downloads /tabr2/n2/V2 from krishna first."""
import json, os
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score as A
os.environ.setdefault("MODAL_PROFILE", "modal-acct-k")
import modal
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "out/tabr/n2/V2"; D.mkdir(parents=True, exist_ok=True)
vol = modal.Volume.from_name("sid-sharechat")
for e in vol.listdir("tabr2/n2/V2"):
    n = e.path.split("/")[-1]
    if n.endswith((".json", "_va.npy")) and not (D / n).exists():
        with open(D / n, "wb") as f:
            for ch in vol.read_file(e.path): f.write(ch)
z = np.load(ROOT / "out/blendlab/pool_v2.npz", allow_pickle=True); P, y, legs = z["P"].astype(np.float64), z["y"], list(z["legs"])
if P.shape[0] != len(legs): P = P.T
L = {l: P[i] for i, l in enumerate(legs)}; B8 = np.array_split(np.arange(len(y)), 8)
t = np.load(ROOT / "out/sid/tr_tms.npy").astype(np.float64) / 3.6e6; h = t[1_150_000:] - t[1_150_000 - 1]
base = [L[l] for l in legs if l not in ("corrected_d5", "corrected_d8")]
ref_full = np.mean(list(L.values()), 0); a_full = A(y, ref_full); b_full = [A(y[b], ref_full[b]) for b in B8]
def seeds(arm): return [s for s in (0, 1, 2) if (D / f"{arm}_s{s}_va.npy").exists()]
ld = lambda arm, s: np.load(D / f"{arm}_s{s}_va.npy").astype(np.float64)
ctrl_s = {s: ld("ctrl", s) for s in seeds("ctrl")}
res = {}; print(f"final 24 pool V2 {a_full:.6f}; pool - d5 - d8 V2 {A(y, np.mean(base, 0)) - a_full:+.6f}")
print("arm | seeds | solo(mean pred) | paired d vs ctrl per seed | trend/10h vs ctrl | pool-d5-d8+arm (blocks)")
for arm in ("ctrl", "fw54", "fw54x2", "fw54x4", "fwgain", "bynode", "bynode_fw54", "A_fw54", "dup54", "cs10", "fw54x6", "fwtop5x3", "fwtop10x3"):
    ss = seeds(arm)
    if not ss: continue
    p = np.mean([ld(arm, s) for s in ss], 0); solo = A(y, p)
    paired = [A(y, ld(arm, s)) - A(y, ctrl_s[s]) for s in ss if s in ctrl_s]
    cm = np.mean([ctrl_s[s] for s in ss if s in ctrl_s], 0) if any(s in ctrl_s for s in ss) else None
    trend = None
    if cm is not None:
        edges = [0, 2, 4, 6, 9, 14]; g = [A(y[m], p[m]) - A(y[m], cm[m]) for m in [(h >= a) & (h < b) for a, b in zip(edges[:-1], edges[1:])]]
        trend = float(np.polyfit([1, 3, 5, 7.5, 11.5], g, 1)[0] * 10)
    q = np.mean(base + [p], 0); d = A(y, q) - a_full; bp = sum(A(y[b], q[b]) > s0 for b, s0 in zip(B8, b_full))
    res[arm] = dict(seeds=ss, solo=solo, paired=paired, trend=trend, repl=d, repl_blocks=int(bp))
    print(f"{arm:12s} {ss} {solo:.5f}  {[round(x, 5) for x in paired]}  {trend if trend is None else round(trend, 5)}  {d:+.6f} ({bp}/8)")
(ROOT / "work/tabr/results/n2_eval3.json").write_text(json.dumps(res, indent=1, default=float))
