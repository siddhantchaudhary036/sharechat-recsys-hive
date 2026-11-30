"""NN2 (PairTower) screen analysis on V2: pull per-epoch preds from the volume, then standalone AUC, correlation with c5,
and the equal-model-count blend test  c5(2 seeds) + NN2(2 seeds)  vs  c5(4 seeds).

  python blend_nn2.py W12 pt_l0,pt_l01,pt_l03 [c5]

Env: MODAL_PROFILE (default modal-acct-k), NN_VOL (default tf-sharechat), NN_OUTREL (default nnp).
The weight grid is a diagnostic only (chosen on V2 itself); the decision uses the fixed equal weight.
"""
import os, sys, io, json
import numpy as np
from sklearn.metrics import roc_auc_score

os.environ.setdefault("MODAL_PROFILE", "modal-acct-k")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EP = os.path.join(ROOT, "out", "nn", "epochs")
F = 1_150_000
wave, arms = sys.argv[1], sys.argv[2].split(",")
extra = sys.argv[3].split(",") if len(sys.argv) > 3 else []


def pull(name):
    """Copy every s*_ep*.npy (and the run JSON) of <wave>/<name>__V2 from the volume to out/nn/epochs/<wave>_<name>_V2/."""
    import modal
    vol = modal.Volume.from_name(os.environ.get("NN_VOL", "tf-sharechat"))
    rel = os.environ.get("NN_OUTREL", "nnp")
    dst = os.path.join(EP, f"{wave}_{name}_V2"); os.makedirs(dst, exist_ok=True)
    for d in vol.listdir(f"{rel}/ckpt/{wave}/{name}__V2"):
        for e in vol.listdir(d.path):
            fn = e.path.rsplit("/", 1)[-1]
            if (fn.endswith(".npy") and "_ep" in fn) or fn.endswith("_done.json"):
                out = os.path.join(dst, fn)
                if not os.path.exists(out):
                    open(out, "wb").write(b"".join(vol.read_file(e.path)))
    try:
        r = json.loads(b"".join(vol.read_file(f"{rel}/results/{wave}/{name}__V2.json")))
        json.dump(r, open(os.path.join(dst, "result.json"), "w"), indent=1, default=float)
    except Exception:
        pass
    return dst


def ld(d, s, e):
    return np.load(os.path.join(d, f"s{s}_ep{e}.npy")).astype(np.float64)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


y = np.load(os.path.join(ROOT, "out", "nn", "y.npy"))[F:]
auc = lambda p: roc_auc_score(y, p)
c5d01, c5d23 = os.path.join(EP, "c4_adinit"), os.path.join(EP, "W10_c5_s23_V2")     # c5 == c4_adinit, fixed E4
c5 = [ld(c5d01, 0, 4), ld(c5d01, 1, 4), ld(c5d23, 2, 4), ld(c5d23, 3, 4)]
c5_2, c5_4 = np.mean(c5[:2], 0), np.mean(c5, 0)
a2, a4 = auc(c5_2), auc(c5_4)
print(f"c5 V2 (E4): 2 seeds {a2:.5f} | 4 seeds {a4:.5f} (bar) | seed-vs-seed logit corr "
      f"{np.corrcoef(logit(c5[0]), logit(c5[1]))[0, 1]:.4f} | c5(2) vs c5'(2) corr {np.corrcoef(logit(c5_2), logit(np.mean(c5[2:], 0)))[0, 1]:.4f}")

for name in extra:                                       # e.g. the c5 re-run that saved weights: same numbers as before?
    d = pull(name)
    for s in (0, 1):
        p = ld(d, s, 4); print(f"{name} s{s} ep4: auc {auc(p):.5f} vs stored {auc(c5[s]):.5f}, max |dp| {np.abs(p - c5[s]).max():.2e}")

rows = []
for name in arms:
    d = pull(name)
    eps = sorted({int(f.split("_ep")[1][:-4]) for f in os.listdir(d) if f.startswith("s0_ep")})
    print(f"\n== {wave}/{name} (V2, seeds 0+1) - epoch: solo2 [s0 s1] | corr(logit) w/ c5(2) | c5(2)+NN2(2) equal | vs c5(4) | best w (diag)")
    for e in eps:
        if not os.path.exists(os.path.join(d, f"s1_ep{e}.npy")):
            continue
        p0, p1 = ld(d, 0, e), ld(d, 1, e); pt = (p0 + p1) / 2
        cr = np.corrcoef(logit(pt), logit(c5_2))[0, 1]
        b = auc(0.5 * c5_2 + 0.5 * pt)
        grid = {w: auc((1 - w) * c5_2 + w * pt) for w in (0.1, 0.2, 0.3, 0.4, 0.5)}
        wb = max(grid, key=grid.get)
        print(f"  ep{e}: {auc(pt):.5f} [{auc(p0):.5f} {auc(p1):.5f}] | {cr:.4f} | {b:.5f} | {b - a4:+.5f} | w{wb:.1f} {grid[wb]:.5f} ({grid[wb] - a4:+.5f})")
        rows.append(dict(arm=name, ep=e, solo=auc(pt), s0=auc(p0), s1=auc(p1), corr=cr, blend_eq=b, d_vs_c5x4=b - a4,
                         best_w=wb, best_w_auc=grid[wb]))
json.dump(dict(c5_2=a2, c5_4=a4, rows=rows), open(os.path.join(EP, f"{wave}_nn2_blend.json"), "w"), indent=1, default=float)
