"""Caruana greedy ensemble selection on the walk-forward fold contract (K1/V1/K3/V2), CPU only.

Legs (fold valid preds, rows [F, N) of train, y = out/sid/y.npy):
  xgb  sid XGB+emb_pca 1771ead8        out/sid/blend_preds/results__CV__1771ead8__<f>_va.npy
  cb   sid CatBoost ID-cats lr.015      out/sid/blend_preds/results__CV__092d9e81__<f>_va.npy
  nn   nn-pipeline c5 (2 seeds, E4)     out/nn/deliver/c5_<f>_va.npy
  tf   transformer tf_sup 6 seeds       out/tf/tf_sup{,_s1,_s23,_s45}__<f>_va.npy (weights 1,1,2,2)

Blend = weighted mean of logits; Caruana = forward selection with replacement maximizing AUC.

Honest validation (the "val set"): weights are chosen on one time block and scored on a LATER block
that the selection never saw, using the preds of the fold model that would be deployed there:
  H1: select on K1-fold preds, rows [600k, 800k)  -> score on V1-fold preds, rows [800k, N)
  H2: select on K3-fold preds, rows [1.0M, 1.15M) -> score on V2-fold preds, rows [1.15M, N)
Final weights for test: Caruana on the V2 fold (all its valid rows; models closest to a full fit).
"""
import json, hashlib, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
START = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000, "V2": 1_150_000}
FOLDS = list(START)
y = np.load(ROOT / "out/sid/y.npy").astype(np.int8); N = len(y)
BP = ROOT / "out/sid/blend_preds"


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


# Leg registry: work/merge/legs.json maps leg -> list of [glob pattern with {f}, weight]; the leg's fold pred is the
# weighted logit mean of every file matched. Swap in an improved leg by editing legs.json, not this code.
# Usage: python caruana.py [leg,leg,...] [out_name]   (default legs = the submitted c9504da4 set; out = caruana.json)
SPEC = json.loads((ROOT / "work/merge/legs.json").read_text())
LEGS = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] else ["xgb", "cb", "nn", "tf"]
OUT_NAME = sys.argv[2] if len(sys.argv) > 2 else "caruana.json"


def load(leg, f):
    zs, ws = [], []
    for pat, w in SPEC[leg]["fold"]:
        files = sorted(ROOT.glob(pat.format(f=f)))
        assert files, f"{leg}: no file for {pat.format(f=f)}"
        for p in files: zs.append(logit(np.load(p))); ws.append(w)
    return sum(w * z for w, z in zip(ws, zs)) / sum(ws)


P = {f: {l: load(l, f) for l in LEGS} for f in FOLDS}
for f in FOLDS:
    for l in LEGS: assert len(P[f][l]) == N - START[f], (f, l, len(P[f][l]))
Y = {f: y[START[f]:] for f in FOLDS}


def blend(preds, w):
    return sum(w[l] * preds[l] for l in w if w[l] > 0) / sum(w.values())


def caruana(preds, yy, steps=60, init_best=True):
    """Forward selection with replacement; returns integer counts per leg."""
    cnt = {l: 0 for l in preds}; cur = None; k = 0
    if init_best:
        b = max(preds, key=lambda l: roc_auc_score(yy, preds[l])); cnt[b] = 1; cur = preds[b].copy(); k = 1
    best_auc, hist = roc_auc_score(yy, cur), []
    for _ in range(steps):
        cand = {l: roc_auc_score(yy, (cur * k + preds[l]) / (k + 1)) for l in preds}
        l = max(cand, key=cand.get)
        cur = (cur * k + preds[l]) / (k + 1); k += 1; cnt[l] += 1; hist.append((l, cand[l]))
        best_auc = max(best_auc, cand[l])
    # keep the prefix that reached the best AUC
    run = {l: 0 for l in preds}; b = max(preds, key=lambda l: roc_auc_score(yy, preds[l])); run[b] = 1
    best, best_cnt = roc_auc_score(yy, preds[b]), dict(run)
    for l, a in hist:
        run[l] += 1
        if a > best + 1e-7: best, best_cnt = a, dict(run)
    return best_cnt, best


def sub(preds, lo, hi, f):
    s, e = lo - START[f], hi - START[f]
    return {l: p[s:e] for l, p in preds.items()}


out = {"legs": LEGS, "single": {}, "corr": {}, "caruana_per_fold": {}, "holdout": {}}
print("== single legs (fold valid AUC)")
for l in LEGS:
    a = [roc_auc_score(Y[f], P[f][l]) for f in FOLDS]
    out["single"][l] = dict(zip(FOLDS, a)) | {"mean": float(np.mean(a))}
    print(f" {l:4s} " + " ".join(f"{f} {x:.5f}" for f, x in zip(FOLDS, a)) + f"  mean {np.mean(a):.5f}")
print("== logit corr on V2")
for i, a in enumerate(LEGS):
    for b in LEGS[i + 1:]:
        c = float(np.corrcoef(P["V2"][a], P["V2"][b])[0, 1]); out["corr"][f"{a}-{b}"] = c; print(f" {a}-{b} {c:.4f}")

print("== Caruana in-sample per fold (optimistic, for weight stability)")
for f in FOLDS:
    cnt, a = caruana(P[f], Y[f]); tot = sum(cnt.values())
    out["caruana_per_fold"][f] = {"counts": cnt, "auc": a}
    print(f" {f}: auc {a:.5f}  w " + " ".join(f"{l}={cnt[l]/tot:.2f}" for l in LEGS))

print("== HONEST forward holdout (select on earlier block, score later block)")
for name, (fs, lo, hi, fe, elo) in {"H1": ("K1", 600_000, 800_000, "V1", 800_000),
                                     "H2": ("K3", 1_000_000, 1_150_000, "V2", 1_150_000)}.items():
    sel = sub(P[fs], lo, hi, fs); ys = y[lo:hi]
    cnt, a_sel = caruana(sel, ys); tot = sum(cnt.values()); w = {l: cnt[l] / tot for l in LEGS}
    ev = sub(P[fe], elo, N, fe); ye = y[elo:N]
    a_bl = roc_auc_score(ye, blend(ev, w))
    a_eq = roc_auc_score(ye, blend(ev, {l: 1.0 for l in LEGS}))
    singles = {l: roc_auc_score(ye, ev[l]) for l in LEGS}; bs = max(singles, key=singles.get)
    out["holdout"][name] = dict(select=f"{fs}[{lo},{hi})", score=f"{fe}[{elo},N)", weights=w, sel_auc=a_sel,
                                blend_auc=a_bl, equal_auc=a_eq, singles=singles, best_single=bs,
                                gain_vs_best_single=a_bl - singles[bs])
    print(f" {name}: select {fs}[{lo},{hi}) -> score {fe}[{elo},N)  w " + " ".join(f"{l}={w[l]:.2f}" for l in LEGS))
    print(f"     blend {a_bl:.5f} | equal-weight {a_eq:.5f} | best single {bs} {singles[bs]:.5f} | gain {a_bl - singles[bs]:+.5f}")

# Final weights: Caruana on full V2 fold
cnt, a = caruana(P["V2"], Y["V2"]); tot = sum(cnt.values()); wf = {l: cnt[l] / tot for l in LEGS}
out["final"] = {"source": "Caruana on V2 fold valid rows [1.15M,N)", "counts": cnt, "weights": wf, "v2_auc_in_sample": a}
print("== FINAL weights (V2 Caruana): " + " ".join(f"{l}={wf[l]:.3f}" for l in LEGS) + f"  V2 in-sample {a:.5f}")
# Score final weights on every fold (in-sample for V2, near in-sample for others: overlapping rows)
out["final"]["per_fold"] = {f: roc_auc_score(Y[f], blend(P[f], wf)) for f in FOLDS}
out["final"]["per_fold_xgb"] = {f: out["single"]["xgb"][f] for f in FOLDS}
print(" final w per fold: " + " ".join(f"{f} {out['final']['per_fold'][f]:.5f}" for f in FOLDS),
      f" mean {np.mean(list(out['final']['per_fold'].values())):.5f}")

h = hashlib.sha1(json.dumps(out["final"]["weights"], sort_keys=True).encode()).hexdigest()[:8]
out["final"]["hash"] = h
(ROOT / "work/merge/results").mkdir(parents=True, exist_ok=True)
out["legs_spec"] = {l: SPEC[l] for l in LEGS}
(ROOT / "work/merge/results" / OUT_NAME).write_text(json.dumps(out, indent=1))
print("saved work/merge/results/" + OUT_NAME, h)
