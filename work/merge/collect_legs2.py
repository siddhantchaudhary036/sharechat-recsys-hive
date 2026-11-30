"""Pull merge-legs2 fold preds from the merge volume, build the leg files, print the per-epoch CV table.

Leg file per fold = logit mean of seeds 0 and 1 at the PRE-REGISTERED epoch (index 5, the last epoch of the cosine
schedule; fixed for both legs while only TabR K1 epochs 0-2 had been seen, board 20261124-1650). Other epochs are shown for info.
Writes out/merge2/<leg>_<fold>_va.npy (the files work/merge/legs.json points at) and work/merge/results/legs2_cv.json.
Usage (repo root): python work/merge/collect_legs2.py
"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "out/merge2/raw"; OUT = ROOT / "out/merge2"
START = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000, "V2": 1_150_000}
LEGS, SEEDS, EPOCHS, TAKE = ["dcn", "tabr"], [0, 1], 6, 5
y = np.load(ROOT / "out/sid/y.npy").astype(np.int8); N = len(y)
env = {**os.environ, "MODAL_PROFILE": "modal-acct-k", "PYTHONIOENCODING": "utf-8"}


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def get(rel):
    dst = RAW / rel
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["modal", "volume", "get", "--force", "tf-sharechat", f"merge2/{rel}", str(dst)], check=True,
                       env=env, capture_output=True)
    return dst


res = {"take_epoch": TAKE, "seeds": SEEDS, "legs": {}}
for leg in LEGS:
    tab = {}
    for f, s0 in START.items():
        yy = y[s0:]; row = {}
        for ep in range(EPOCHS):
            ps = [np.load(get(f"{leg}/{f}/s{s}_ep{ep}_va.npy")) for s in SEEDS]
            assert all(len(p) == N - s0 for p in ps), (leg, f, ep)
            bag = np.mean([logit(p) for p in ps], 0)
            row[ep] = dict(seeds=[roc_auc_score(yy, p) for p in ps], bag=roc_auc_score(yy, bag))
            if ep == TAKE:
                np.save(OUT / f"{leg}_{f}_va.npy", (1 / (1 + np.exp(-bag))).astype(np.float32))
        tab[f] = row
    res["legs"][leg] = tab
    print(f"== {leg}: 2-seed bag AUC per epoch (seed AUCs at the taken epoch {TAKE})")
    for ep in range(EPOCHS):
        m = np.mean([tab[f][ep]["bag"] for f in START])
        print(f"  ep{ep}{'*' if ep == TAKE else ' '} " + " ".join(f"{f} {tab[f][ep]['bag']:.5f}" for f in START)
              + f"  mean {m:.5f}")
    print("  seeds@take: " + " ".join(f"{f} " + "/".join(f"{a:.5f}" for a in tab[f][TAKE]["seeds"]) for f in START))
    res["legs"][leg]["mean_take"] = float(np.mean([tab[f][TAKE]["bag"] for f in START]))
(ROOT / "work/merge/results/legs2_cv.json").write_text(json.dumps(res, indent=1, default=float))
print("saved work/merge/results/legs2_cv.json and out/merge2/<leg>_<fold>_va.npy")
