"""Leave-one-fold-out test of a rule-based time-aware ensemble (CPU, free; no weight search, Caruana banned).
For held-out fold f in {K1, V1, K3}: each leg's relative-AUC slope per 10 h is estimated on the OTHER two long folds
(work/tabr/results/horizon_profiles.json). Row weight of a leg = exp(g * z_leg * max(h - 6, 0) / 30), z_leg = slope /
mean |slope| (other folds), h = the row's own hours after the fit end (row-independent). Probability mean with
per-row normalised weights, g in {0.25, 0.5} declared up front. Compared with the plain equal mean of the same 8 legs.
"""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]
SPEC = json.loads((ROOT / "work/merge/legs.json").read_text()); PROF = json.load(open(ROOT / "work/tabr/results/horizon_profiles.json"))["profiles"]
y = np.load(ROOT / "out/sid/y.npy").astype(np.int8); t = np.load(ROOT / "out/sid/tr_tms.npy").astype(np.float64) / 3.6e6
FOLDS = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000}; LEGS8 = ["xgb", "cb", "nn", "tf", "dcn", "dcn2", "tabr", "tf_lr6"]
lg = lambda p: np.log(np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6) / (1 - np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6))); sg = lambda z: 1 / (1 + np.exp(-z))
def leg(name, f):
    zs, ws = [], []
    for pat, w in SPEC[name]["fold"]:
        for p in sorted(ROOT.glob(pat.format(f=f))): zs.append(lg(np.load(p))); ws.append(w)
    return sg(sum(w * z for w, z in zip(ws, zs)) / sum(ws))
res = {}
for f, F in FOLDS.items():
    others = [o for o in FOLDS if o != f]
    s = {k: np.mean([PROF[o]["slope_per_10h"][k] for o in others]) for k in LEGS8}; sc = np.mean(np.abs(list(s.values())))
    z = {k: s[k] / sc for k in LEGS8}
    h = t[F:] - t[F - 1]; yy = y[F:]; P = np.stack([leg(k, f) for k in LEGS8])
    eq = P.mean(0); late = h >= 18; r = {"z": {k: round(z[k], 2) for k in LEGS8}}
    a = lambda p, m=None: roc_auc_score(yy if m is None else yy[m], p if m is None else p[m])
    for g in (0.25, 0.5):
        W = np.stack([np.exp(g * z[k] * np.maximum(h - 6, 0) / 30) for k in LEGS8]); W /= W.sum(0)
        ta = (W * P).sum(0)
        r[f"g{g}"] = dict(all=a(ta) - a(eq), late18=a(ta, late) - a(eq, late), early=a(ta, ~late) - a(eq, ~late))
    res[f] = r
    print(f"{f} held out (slopes from {others}); z: {r['z']}")
    for g in (0.25, 0.5):
        d = r[f"g{g}"]; print(f"   g={g}: all {d['all']:+.6f}   rows >=18h {d['late18']:+.6f}   rows <18h {d['early']:+.6f}")
(ROOT / "work/tabr/results/time_aware_ens.json").write_text(json.dumps(res, indent=1, default=float))

# Control: the SAME per-leg weights evaluated at the fold's mean staleness, applied to every row (static reweight).
# The time dimension matters only if time-aware beats static.
print("\ncontrol (g=0.5): time-aware minus STATIC; and static minus equal")
for f, F in FOLDS.items():
    others = [o for o in FOLDS if o != f]
    s = {k: np.mean([PROF[o]["slope_per_10h"][k] for o in others]) for k in LEGS8}; sc = np.mean(np.abs(list(s.values()))); z = {k: s[k] / sc for k in LEGS8}
    h = t[F:] - t[F - 1]; yy = y[F:]; P = np.stack([leg(k, f) for k in LEGS8]); late = h >= 18
    W = np.stack([np.exp(0.5 * z[k] * np.maximum(h - 6, 0) / 30) for k in LEGS8]); W /= W.sum(0); ta = (W * P).sum(0)
    hm = np.maximum(h - 6, 0).mean(); Ws = np.array([np.exp(0.5 * z[k] * hm / 30) for k in LEGS8]); Ws /= Ws.sum(); st = (Ws[:, None] * P).sum(0)
    a = lambda p, m=None: roc_auc_score(yy if m is None else yy[m], p if m is None else p[m])
    res[f]["control_g0.5"] = dict(ta_minus_static_all=a(ta) - a(st), ta_minus_static_late=a(ta, late) - a(st, late),
                                  ta_minus_static_early=a(ta, ~late) - a(st, ~late), static_minus_equal=a(st) - a(P.mean(0)))
    c = res[f]["control_g0.5"]
    print(f" {f}: time-aware - static: all {c['ta_minus_static_all']:+.6f}  rows>=18h {c['ta_minus_static_late']:+.6f}  rows<18h {c['ta_minus_static_early']:+.6f} | static - equal {c['static_minus_equal']:+.6f}")
(ROOT / "work/tabr/results/time_aware_ens.json").write_text(json.dumps(res, indent=1, default=float))
