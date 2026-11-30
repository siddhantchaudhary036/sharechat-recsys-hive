"""Package nn-pipeline's hand-over for the merge path (Siddhant 21:40: the path delivers fold OOFs + a FULL test pred).

  python deliver.py

Reads the local copies pulled from Modal (out/nn/epochs/..., out/nn/sub/...) and writes out/nn/deliver/:
  c5_<fold>_va.npy   fold-validation predictions, rows [F, N) of train (walk-forward K1/V1/K3/V2, same rows as sid/'s XGB)
                     = mean over seeds [0,1] of c5 at fixed epoch 4 (the reproducible protocol, LOG 2026-11-24 02:05)
  c5_full_s8_test.npy  FULL-train refit test predictions (8 seeds), row order = test.parquet = sample_submission ids
  MANIFEST.json      AUC per fold, sha256 of every file, provenance
Nothing is submitted (submission ban).
"""
import os, json, hashlib, glob, shutil
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EP = os.path.join(ROOT, "out", "nn", "epochs")
OUT = os.path.join(ROOT, "out", "nn", "deliver")
S = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000, "V2": 1_150_000}
SRC = {"K1": "W9_c4_adinit_K1", "V1": "W9_c4_adinit_V1", "K3": "W9_c4_adinit_K3", "V2": "c4_adinit"}   # c5 == c4_adinit


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)
    y = np.load(os.path.join(ROOT, "out", "nn", "y.npy"))
    man = {"model": "nn-pipeline c5 = TabM k32 x 3x512, PLE 32 bins, engineered crosses, TabM-dagger adapter init",
           "protocol": "fold OOF = mean of seeds [0,1] at fixed epoch 4 (reproducible; no early stopping)",
           "folds": {}, "files": {}}
    aucs = []
    for f, F in S.items():
        p = np.mean([np.load(os.path.join(EP, SRC[f], f"s{s}_ep4.npy")).astype(np.float32) for s in (0, 1)], 0)
        assert len(p) == len(y) - F and np.isfinite(p).all()
        a = float(roc_auc_score(y[F:], p)); aucs.append(a)
        dst = os.path.join(OUT, f"c5_{f}_va.npy"); np.save(dst, p)
        man["folds"][f] = dict(valid_rows=f"[{F}, {len(y)})", n=int(len(p)), auc=round(a, 5))
        man["files"][os.path.basename(dst)] = sha(dst)
    man["fold_mean_auc"] = round(float(np.mean(aucs)), 5)
    t = os.path.join(ROOT, "out", "nn", "sub", "c5_full_s8_test.npy")
    if os.path.exists(t):
        dst = os.path.join(OUT, "c5_full_s8_test.npy"); shutil.copy(t, dst)
        man["files"]["c5_full_s8_test.npy"] = sha(dst)
        j = os.path.join(ROOT, "out", "nn", "sub", "c5_full_s8.json")
        if os.path.exists(j):
            r = json.load(open(j)); man["full"] = {k: r.get(k) for k in ("rows", "mean", "seed_corr", "sha256", "minutes")}
    json.dump(man, open(os.path.join(OUT, "MANIFEST.json"), "w"), indent=1)
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
