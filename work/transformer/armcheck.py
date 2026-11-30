"""Architecture-screen readout on K3: standalone AUC, logit correlation with the merge legs, and blend value.
Blend value (honest, time-split): base = 50/50 logit blend of sid XGB (1771ead8) + TabM c5; the arm is added with
weight w picked on the first half of K3's valid rows and scored on the second half. The champion tf_sup seed 0 gets
the same treatment, so a single-seed arm is compared with a single-seed champion.
Usage (repo root):  NN_VOL=tf-sharechat MODAL_PROFILE=modal-acct-k python work/transformer/armcheck.py T7 sup_aug5 ...
(downloads tf/results/<wave>/<arm>__K3_va.npy into out/tf/ when missing; a local `<wave>/<arm>` file wins)
"""
import os, sys, subprocess, json
import numpy as np
from sklearn.metrics import roc_auc_score as auc

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
wave, arms = sys.argv[1], sys.argv[2:]
y = np.load(f"{ROOT}/out/sid/y.npy").astype(np.int8); F = 1_000_000; yv = y[F:]
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
xgb = lg(np.load(f"{ROOT}/out/sid/blend_preds/results__CV__1771ead8__K3_va.npy"))
tabm = lg(np.load(f"{ROOT}/out/nn/deliver/c5_K3_va.npy"))
base = 0.5 * xgb + 0.5 * tabm
h = len(yv) // 2; A, B = slice(0, h), slice(h, None)


def get(name):
    p = f"{ROOT}/out/tf/{name}__K3_va.npy"
    if not os.path.exists(p):
        subprocess.run(["modal", "volume", "get", "--force", os.environ.get("NN_VOL", "tf-sharechat"),
                        f"tf/results/{wave}/{name}__K3_va.npy", f"{ROOT}/out/tf/"], capture_output=True)
    return lg(np.load(p))


def blend_value(z):
    ws = np.linspace(0, 0.5, 26)
    wa = max(ws, key=lambda w: auc(yv[A], (1 - w) * base[A] + w * z[A]))
    return wa, auc(yv[B], (1 - wa) * base[B] + wa * z[B]) - auc(yv[B], base[B])


rows = {}
for name in ["tf_sup"] + arms:
    z = get(name)
    assert len(z) == len(yv), (name, len(z))
    wa, dv = blend_value(z)
    rows[name] = dict(auc=auc(yv, z), corr_xgb=float(np.corrcoef(z, xgb)[0, 1]), corr_tabm=float(np.corrcoef(z, tabm)[0, 1]),
                      corr_tf=float(np.corrcoef(z, rows["tf_sup"]["_z"])[0, 1]) if rows else 1.0, w=float(wa), blend_gain=dv, _z=z)
print(f"K3: xgb {auc(yv, xgb):.5f}  tabm {auc(yv, tabm):.5f}  xgb+tabm {auc(yv, base):.5f}  (second half {auc(yv[B], base[B]):.5f})")
print(f"{'arm':14s} {'AUC':>8s} {'d_vs_s0':>8s} {'r_xgb':>6s} {'r_tabm':>6s} {'r_tf':>6s} {'w':>5s} {'blend+':>8s}")
ref = rows["tf_sup"]["auc"]
for n, r in rows.items():
    print(f"{n:14s} {r['auc']:.5f} {r['auc'] - ref:+.5f} {r['corr_xgb']:.4f} {r['corr_tabm']:.4f} {r['corr_tf']:.4f} "
          f"{r['w']:.2f} {r['blend_gain']:+.5f}")
out = f"{ROOT}/work/transformer/results/armcheck_{wave}.json"
json.dump({n: {k: v for k, v in r.items() if k != "_z"} for n, r in rows.items()}, open(out, "w"), indent=1)
print("->", out)
