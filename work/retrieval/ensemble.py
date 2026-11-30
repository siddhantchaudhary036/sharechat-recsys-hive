"""Ensemble analysis over saved val predictions (preds/*.npz).

Every member was trained on the SAME 60k time split (fit = first 48k,
val = last 12k), so blends here are apples-to-apples. Reports solo AUC,
pairwise correlations, the plain average, and a Caruana greedy
with-replacement selection (the hive's chosen ensembling method).
Probability averaging only — rank transforms are banned by the rules.
"""

from __future__ import annotations

import glob

import numpy as np
from sklearn.metrics import roc_auc_score


def main():
    files = sorted(glob.glob("preds/preds_*.npz"))
    assert files, "no preds/*.npz — run train.py / gbdt_split.py first"
    names, preds, y = [], [], None
    for f in files:
        d = np.load(f)
        names.append(f.split("preds_")[1][:-4])
        preds.append(d["preds"].astype(np.float64))
        y = d["y"] if y is None else y
        assert np.array_equal(y, d["y"]), f"{f}: val labels differ"
    P = np.stack(preds)
    for n, p in zip(names, P):
        print(f"[ens] solo {n:20s} AUC {roc_auc_score(y, p):.4f}")
    C = np.corrcoef(P)
    print("[ens] correlations:")
    print("      " + "".join(f"{n[:9]:>10s}" for n in names))
    for n, row in zip(names, C):
        print(f"      {n[:9]:9s}" + "".join(f"{v:10.3f}" for v in row))
    avg = P.mean(axis=0)
    print(f"[ens] plain average of {len(names)}: AUC "
          f"{roc_auc_score(y, avg):.4f}")
    # Caruana greedy with replacement (25 steps, seeded by best solo).
    order = [int(np.argmax([roc_auc_score(y, p) for p in P]))]
    cur = P[order[0]].copy()
    best = roc_auc_score(y, cur)
    for _ in range(24):
        cand = [(roc_auc_score(y, (cur * len(order) + P[j]) /
                               (len(order) + 1)), j)
                for j in range(len(P))]
        cand.sort(reverse=True)
        if cand[0][0] > best:
            best = cand[0][0]
            cur = (cur * len(order) + P[cand[0][1]]) / (len(order) + 1)
            order.append(cand[0][1])
        else:
            break
    picks = {names[j]: order.count(j) for j in set(order)}
    print(f"[ens] Caruana greedy: AUC {best:.4f} picks {picks}")


if __name__ == "__main__":
    main()
