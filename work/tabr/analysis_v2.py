"""tabr path: where does the fixed TabR (tabr2, 2-seed bag, epoch 5) differ from the blend on V2 valid rows [1.15M, N)?
CPU only, reads existing preds. Outputs work/tabr/results/analysis_v2.json and prints:
  1. segment AUCs (tabr2, xgb, nn, base4 blend) + the in-segment gain of a 10% tabr2 logit mix into base4
  2. features most correlated with the disagreement d = logit(tabr2) - logit(base4), and whether d carries signal
     (corr of d with the base4 residual y - p_base4)
Segments use fit-window-only statistics (train rows [0, 1.15M)): user / item / author seen-before counts.
"""
import json, os
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
F = 1_150_000
y_all = np.load(ROOT / "out/sid/y.npy"); N = len(y_all); y = y_all[F:].astype(np.int8)
SPEC = json.loads((ROOT / "work/merge/legs.json").read_text())


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def leg(l):
    zs, ws = [], []
    for pat, w in SPEC[l]["fold"]:
        for p in sorted(ROOT.glob(pat.format(f="V2"))): zs.append(logit(np.load(p))); ws.append(w)
    return sum(w * z for w, z in zip(ws, zs)) / sum(ws)


Z = {l: leg(l) for l in ["xgb", "cb", "nn", "tf"]}
Z["tabr2"] = np.mean([logit(np.load(ROOT / f"out/tabr/screen/A3/V2/s{s}_ep5_va.npy")) for s in (0, 1)], 0)
W = {"xgb": 0.49, "cb": 0.22, "nn": 0.27, "tf": 0.02}           # V2-half Caruana weights (v2half_check.py)
Z["base4"] = sum(W[l] * Z[l] for l in W)
Z["mix10"] = 0.9 * Z["base4"] + 0.1 * Z["tabr2"]
pb = 1 / (1 + np.exp(-Z["base4"]))
out = {"overall": {k: roc_auc_score(y, Z[k]) for k in ["tabr2", "xgb", "nn", "base4", "mix10"]}}
print("overall:", {k: round(v, 5) for k, v in out["overall"].items()})

# ---- segment keys (fit-window statistics only)
STR = json.load(open(ROOT / "out/sid/eda_artifacts.json"))["STR_COLS"]; NUM = json.load(open(ROOT / "out/sid/eda_artifacts.json"))["NUM_COLS"]
C = np.load(ROOT / "out/sid/tr_codes.npy", mmap_mode="r")
seg = {}
for name, c in [("user", "feature5"), ("item", "feature18"), ("author", "feature23")]:
    j = STR.index(c); fit = np.asarray(C[:F, j]); va = np.asarray(C[F:, j])
    cnt = np.bincount(fit[fit >= 0], minlength=int(max(fit.max(), va.max())) + 1)
    k = np.where(va >= 0, cnt[np.clip(va, 0, None)], -1)
    seg[f"{name}_seen"] = np.digitize(k, [0, 1, 5, 50, 500])          # -1 null ->0, 0 ->1, 1-4 ->2, ...
Xn = np.load(ROOT / "out/sid/tr_num.npy", mmap_mode="r")
hour = np.asarray(Xn[F:, NUM.index("feature3")]); seg["hour_block"] = np.nan_to_num(hour // 6, nan=-1).astype(int)
seg["row_time"] = np.minimum((np.arange(N - F) * 6) // (N - F), 5)              # sextiles of valid time order
en = np.asarray(np.load(ROOT / "out/sid/tr_embnull.npy", mmap_mode="r")[F:]).sum(1); seg["emb_nulls"] = np.digitize(en, [1, 2, 7])
seg["base4_conf"] = np.digitize(pb, np.quantile(pb, [0.5, 0.8, 0.95, 0.99]))
out["segments"] = {}
for s, v in seg.items():
    rows = []
    for g in np.unique(v):
        m = v == g
        if m.sum() < 2000 or y[m].min() == y[m].max():
            continue
        a = {k: roc_auc_score(y[m], Z[k][m]) for k in ["tabr2", "xgb", "nn", "base4", "mix10"]}
        rows.append(dict(group=int(g), n=int(m.sum()), pos=float(y[m].mean()), **a))
    out["segments"][s] = rows
    print(f"\n== {s}")
    for r in rows:
        print(f"  g{r['group']:>2} n {r['n']:>7} pos {r['pos']:.3f} | tabr2 {r['tabr2']:.4f} xgb {r['xgb']:.4f} nn {r['nn']:.4f}"
              f" base4 {r['base4']:.4f} | tabr2-nn {r['tabr2']-r['nn']:+.4f} mix10-base4 {r['mix10']-r['base4']:+.5f}")

# ---- what explains the disagreement, and is it signal?
d = Z["tabr2"] - Z["base4"]; resid = y - pb
out["disagree"] = dict(std=float(d.std()), corr_with_residual=float(np.corrcoef(d, resid)[0, 1]),
                       corr_resid_nn_minus_base=float(np.corrcoef(Z["nn"] - Z["base4"], resid)[0, 1]),
                       corr_resid_xgb_minus_base=float(np.corrcoef(Z["xgb"] - Z["base4"], resid)[0, 1]))
print("\ndisagreement:", {k: round(v, 4) for k, v in out["disagree"].items()})
X = np.load(ROOT / "out/tabr/prep/V2/X.npy", mmap_mode="r") if False else None   # local prep is a short window; use cache
rng = np.random.default_rng(0); smp = np.sort(rng.choice(N - F, 100_000, replace=False))
names = [c for c in NUM if c not in ("feature57", "feature58", "feature59")]
Xs = np.asarray(Xn[F:][smp])[:, [NUM.index(c) for c in names]]
rho = []
for j, c in enumerate(names):
    x = Xs[:, j]; ok = ~np.isnan(x)
    if ok.sum() > 1000 and np.nanstd(x) > 0:
        rho.append((float(spearmanr(x[ok], d[smp][ok]).correlation), c))
rho.sort(key=lambda t: -abs(t[0]))
out["disagree_top_features"] = rho[:25]
print("top |spearman| features vs disagreement:", [(c, round(r, 3)) for r, c in rho[:15]])
(ROOT / "work/tabr/results").mkdir(exist_ok=True)
json.dump(out, open(ROOT / "work/tabr/results/analysis_v2.json", "w"), indent=1, default=float)
