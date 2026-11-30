"""Do our models decay differently with time since their training window ends? (CPU, free; for a time-aware ensemble)

Part 1 (V2): why "A and B as two legs" helps - control = adding plain XGB a second time (pure family-weight effect).
Part 2 (K1 / V1 / K3 / V2 folds): for the 8 legs with fold preds (xgb cb nn tf dcn dcn2 tabr tf_lr6), AUC per
6-hour bucket of hours-after-fit-end; RELATIVE AUC = leg - mean of the 8 legs in that bucket (cancels bucket
difficulty, day/night). Slope of relative AUC per 10 h (weighted LS) = does the leg gain or lose ground late?
Output: work/tabr/results/horizon_profiles.json + printout.
"""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
SPEC = json.loads((ROOT / "work/merge/legs.json").read_text())
y = np.load(ROOT / "out/sid/y.npy").astype(np.int8); N = len(y)
t = np.load(ROOT / "out/sid/tr_tms.npy").astype(np.float64) / 3.6e6
FOLDS = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000, "V2": 1_150_000}
LEGS8 = ["xgb", "cb", "nn", "tf", "dcn", "dcn2", "tabr", "tf_lr6"]
lg = lambda p: np.log(np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6) / (1 - np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)))
sg = lambda z: 1 / (1 + np.exp(-z))


def leg(name, f):
    zs, ws = [], []
    for pat, w in SPEC[name]["fold"]:
        for p in sorted(ROOT.glob(pat.format(f=f))): zs.append(lg(np.load(p))); ws.append(w)
    return sg(sum(w * z for w, z in zip(ws, zs)) / sum(ws)) if zs else None


out = {}
# ---------- Part 1: family-weight control on V2 ----------
S0 = FOLDS["V2"]; yv = y[S0:]; B8 = np.array_split(np.arange(len(yv)), 8)
names19 = ["xgb", "cb", "nn", "tf", "d3_101", "lgb31ord", "mini101", "miniraw101", "minitop250", "corrected_d5", "corrected_d8",
           "corrected_cat", "tabm_ple", "tabm_ple32", "tabm_rawple", "tabm_raw42", "tabm_raw48", "tabr2"]
P = {k: leg(k, "V2") for k in names19}; P["realmlp"] = np.load(ROOT / "out/realmlp/runs/v2_r2_ep24/va_pred.npy").astype(np.float64)
A = np.load(ROOT / "out/tabr/n1b/V2/A_past_va.npy").astype(np.float64); Bm = np.load(ROOT / "out/tabr/n1b/V2/B_pastH_va.npy").astype(np.float64)
base = [v for k, v in P.items() if k != "tabr2"]; ref = roc_auc_score(yv, np.mean(list(P.values()), 0))
def d(members):
    p = np.mean(members, 0); bl = [roc_auc_score(yv[b], p[b]) - roc_auc_score(yv[b], np.mean(list(P.values()), 0)[b]) for b in B8]
    return round(roc_auc_score(yv, p) - ref, 6), int(sum(x > 0 for x in bl))
ctrl = {"18 + xgb (= sub19 - tabr2, xgb once)": d(base), "18 + xgb + xgb (xgb twice)": d(base + [P["xgb"]]),
        "18 + A": d(base + [A]), "18 + B": d(base + [Bm]), "18 + A + B": d(base + [A, Bm]),
        "18 + A + B + xgb again": d(base + [A, Bm, P["xgb"]]), "18 + A twice": d(base + [A, A])}
out["family_control_vs_sub19"] = ctrl
print("Part 1 - equal-prob mean vs sub19 (0.841745), (delta, blocks+ of 8):")
for k, v in ctrl.items(): print(f"   {k:38s} {v[0]:+.6f}  {v[1]}/8")

# ---------- Part 2: horizon profiles ----------
print("\nPart 2 - relative AUC (leg - mean of 8 legs) by hours after fit end; slope per 10 h")
out["profiles"] = {}
for f, F in FOLDS.items():
    h = t[F:] - t[F - 1]; yy = y[F:]
    Lp = {k: leg(k, f) for k in LEGS8}; Lp = {k: v for k, v in Lp.items() if v is not None and len(v) == len(yy)}
    edges = list(range(0, int(np.ceil(h.max() / 6) * 6) + 1, 6))
    buckets = [(a, b) for a, b in zip(edges[:-1], edges[1:]) if ((h >= a) & (h < b)).sum() > 20_000]
    tab = {k: [] for k in Lp}; mids, ns = [], []
    for a, b in buckets:
        m = (h >= a) & (h < b); aucs = {k: roc_auc_score(yy[m], v[m]) for k, v in Lp.items()}; mu = np.mean(list(aucs.values()))
        for k in Lp: tab[k].append(aucs[k] - mu)
        mids.append((a + b) / 2); ns.append(int(m.sum()))
    mids, wts = np.array(mids), np.array(ns, float)
    slopes = {k: float(np.polyfit(mids, np.array(v), 1, w=np.sqrt(wts))[0] * 10) for k, v in tab.items()}
    out["profiles"][f] = dict(buckets=buckets, n=ns, rel=tab, slope_per_10h=slopes)
    print(f"\n {f} (valid {h.max():.0f} h): buckets " + " ".join(f"{a}-{b}h" for a, b in buckets))
    for k in Lp:
        print(f"   {k:7s} " + " ".join(f"{x:+.4f}" for x in tab[k]) + f"   slope {slopes[k]:+.5f}/10h")
(ROOT / "work/tabr/results/horizon_profiles.json").write_text(json.dumps(out, indent=1, default=float))
