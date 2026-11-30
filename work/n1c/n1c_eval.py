"""Evaluate N1 arm C (CPU): solo V2 + pseudo-horizon curve vs plain XGB / fw54 / N1b A / B, and equal-prob-mean swaps in
the final-candidate pool (out/blendlab/pool_v2.npz, 24 legs). Downloads /tabr2/n1c/V2 from krishna first.
Usage: python work/n1c/n1c_eval.py"""
import json, os
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
os.environ.setdefault("MODAL_PROFILE", "modal-acct-k")
import modal
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "out/n1c/V2"; D.mkdir(parents=True, exist_ok=True)
vol = modal.Volume.from_name("sid-sharechat")
for e in vol.listdir("tabr2/n1c/V2"):
    n = e.path.split("/")[-1]
    if n.endswith((".json", ".npy")) and not (D / n).exists():
        with open(D / n, "wb") as f:
            for ch in vol.read_file(e.path): f.write(ch)
S0 = 1_150_000; y = np.load(ROOT / "out/sid/y.npy").astype(np.int8)[S0:]; B8 = np.array_split(np.arange(len(y)), 8)
Z = np.load(ROOT / "out/blendlab/pool_v2.npz", allow_pickle=True); assert (Z["y"] == y).all()
legs = list(Z["legs"]); P = Z["P"].astype(np.float64); H = int(Z["H"])
f64 = lambda p: np.load(p).astype(np.float64)
T1 = ROOT / "out/tabr/n1b/V2"; T2 = ROOT / "out/tabr/n2/V2"
ctrl = f64(ROOT / "out/tabr/n1/V2/ctrl_va.npy"); fw54 = np.mean([f64(T2 / f"fw54_s{s}_va.npy") for s in (0, 1)], 0)
curves = {"plain_xgb": {k: ctrl for k in ("L0", "L12", "L24", "L36")}, "fw54": {k: fw54 for k in ("L0", "L12", "L24", "L36")},
          "N1b_A": {"L0": f64(T1 / "A_past_va.npy"), **{k: f64(T1 / f"ph_A_past_{k}.npy") for k in ("L12", "L24", "L36")}},
          "N1b_B": {"L0": f64(T1 / "B_pastH_va.npy"), **{k: f64(T1 / f"ph_B_pastH_{k}.npy") for k in ("L12", "L24", "L36")}}}
info = {}
for arm in ("CA", "CB", "AF", "CA2", "CB2", "X2"):
    js = [D / f"{arm}_s{s}.json" for s in (0, 1)]
    if not all(j.exists() for j in js): print("missing", arm); continue
    if not all((D / f"{arm}_s{s}_ph_L36.npy").exists() for s in (0, 1)): print("no ph", arm); continue
    info[arm] = [json.load(open(j)) for j in js]
    curves[arm] = {k: np.mean([f64(D / f"{arm}_s{s}_ph_{k}.npy") for s in (0, 1)], 0) for k in ("L0", "L12", "L24", "L36")}
    assert np.abs(curves[arm]["L0"] - np.mean([f64(D / f"{arm}_s{s}_va.npy") for s in (0, 1)], 0)).max() < 1e-4
if "CA" in curves and "CB" in curves:
    curves["CA+CB"] = {k: (curves["CA"][k] + curves["CB"][k]) / 2 for k in curves["CA"]}
curves["A+B"] = {k: (curves["N1b_A"][k] + curves["N1b_B"][k]) / 2 for k in curves["N1b_A"]}
auc = lambda p, idx=slice(None): roc_auc_score(y[idx], p[idx])
c0 = auc(ctrl); res = {"solo": {}, "blend": {}, "info": info}
print("solo AUC by bank age (V2 valid rows; pseudo-horizon = bank cut at fit_end - L) | blocks > plain xgb at L0")
for k, cv in curves.items():
    row = {L: auc(p) for L, p in cv.items()}; blk = sum(auc(cv["L0"], b) > auc(ctrl, b) for b in B8)
    res["solo"][k] = dict(row, blocks_vs_xgb=blk, slope36=row["L36"] - row["L0"])
    print(f"{k:10s} " + " ".join(f"{L} {v:.5f} ({v - c0:+.5f})" for L, v in row.items()) + f" | {blk}/8 | L36-L0 {row['L36'] - row['L0']:+.5f}")
for a in info:
    for r in info[a]:
        print(a, "seed", r["seed"], "auc", round(r["auc"], 5), "iters", r["best_iter"], "n1_gain", round(r["n1_gain"], 4),
              "f54_gain", round(r["f54_gain"], 4), "copies", r["copies"])
# equal prob mean swaps in the final-candidate pool
def em(cols): return P[:, [legs.index(c) for c in cols]]
def score(M, extra=()):
    q = (M.sum(1) + sum(extra)) / (M.shape[1] + len(extra))
    return auc(q), auc(q, slice(0, H)), auc(q, slice(H, None)), [auc(q, b) for b in B8]
F22 = [l for l in legs if l not in ("corrected_d5", "corrected_d8", "d3_101_bag")]   # FINAL22 = these 21 legs + fw54
b0 = score(em(F22), [fw54]); L0 = lambda a: curves[a]["L0"]
print(f"== equal prob mean vs FINAL22 ({b0[0]:.5f}) | dV2 | dh1 | dh2 | blocks+")
V = {"+AF": ["AF"], "+CA": ["CA"], "+CB": ["CB"], "+CA +CB": ["CA", "CB"], "+CA2": ["CA2"], "+CA2 +CB2": ["CA2", "CB2"], "+X2": ["X2"],
     "+CA +CB +AF": ["CA", "CB", "AF"], "+CA2 +CB2 +X2": ["CA2", "CB2", "X2"]}
for vn, v in V.items():
    if not all(a in curves for a in v): continue
    s = score(em(F22), [fw54] + [L0(a) for a in v]); blk = sum(x > z for x, z in zip(s[3], b0[3]))
    res["blend"][vn] = dict(dV2=s[0] - b0[0], dh1=s[1] - b0[1], dh2=s[2] - b0[2], blocks=blk, base_V2=b0[0])
    print(f"{vn:16s} {s[0] - b0[0]:+.6f} {s[1] - b0[1]:+.6f} {s[2] - b0[2]:+.6f} {blk}/8")
(ROOT / "work/n1c/n1c_eval.json").write_text(json.dumps(res, indent=1, default=float))
