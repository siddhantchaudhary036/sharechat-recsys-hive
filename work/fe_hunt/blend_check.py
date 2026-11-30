"""Tonight's 3 submission bets (Siddhant 2026-11-25 ~02:40: no Caruana, no CV gating, as many models as possible,
one submission must hold all Arsen models + our previous models + RealMLP + TabR). Fixed rules only; V2 AUC is printed
for information. Missing test files are skipped (and reported), so this runs with whatever has finished.

  S1 all_eq     equal probability mean of EVERY model with test preds (ours 4, Arsen v2 5, Arsen v1 done ones, tabr2, realmlp)
  S2 arsen      Arsen-only: 0.5 * his v1 recipe (his published v1 weights renormalised over the v1 models done)
                + 0.5 * equal mean of his v2 five  (v1 missing entirely -> v2 five only)
  S3 half       0.5 * our previous submission's blend (c9504da4 weights, prob space of its logit blend) + 0.5 * equal mean of all Arsen
Writes out/merge/queue/<n>_<name>.csv + .txt (the guard submits them in order) and work/merge/results/build_subs.json.
Usage (repo root): python work/merge/build_subs.py
"""
import glob, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score as A

ROOT = Path(__file__).resolve().parents[2]
SPEC = json.loads((ROOT / "work/merge/legs.json").read_text())
IDS = pd.read_csv(ROOT / "data/sharechat/sample_submission.csv")["id"].to_numpy()
y = np.load(ROOT / "out/sid/y.npy"); S = 1_150_000; yv = y[S:]
def lg(p): p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def sg(z): return 1 / (1 + np.exp(-z))

OURS = ["xgb", "cb", "nn", "tf"]
V2A = ["d3_101", "lgb31ord", "mini101", "miniraw101", "minitop250"]
V1A = {"corrected_d5": .21, "corrected_d8": .105, "corrected_cat": .105, "tabm_ple": .14, "tabm_ple32": .14,
       "tabm_rawple": .1, "tabm_raw42": .1, "tabm_raw48": .1}          # his final_candidate.py weights (public 0.83537)
EXTRA = {"tabr2": None, "realmlp": "out/realmlp/test/realmlp_full.csv"}
EXTRA_V2 = {"realmlp": "out/realmlp/runs/v2_r2_ep24/va_pred.npy"}


def test_path(l):
    if l in EXTRA and EXTRA[l]: return ROOT / EXTRA[l]
    if l in SPEC and SPEC[l].get("test"): return ROOT / SPEC[l]["test"]
    for ver in ("arsen_v1", "arsen_v2"):
        p = ROOT / f"out/{ver}/test/{l}.csv"
        if p.exists(): return p
    return None


def load_test(l):
    p = test_path(l)
    if p is None or not p.exists(): return None
    d = pd.read_csv(p); assert len(d) == len(IDS) and d["id"].is_unique, l
    v = d.set_index("id")["watched"].reindex(IDS).to_numpy(); assert np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all(), l
    return v


def load_v2(l):
    if l in EXTRA_V2: p = ROOT / EXTRA_V2[l]; return np.load(p) if p.exists() else None
    for ver in ("arsen_v1", "arsen_v2"):
        p = ROOT / f"out/{ver}/predictions/{l}_valid.npy"
        if p.exists(): return np.load(p)
    if l in SPEC:
        zs, ws = [], []
        for pat, w in SPEC[l]["fold"]:
            for f in sorted(glob.glob(str(ROOT / pat.format(f="V2")))): zs.append(lg(np.load(f))); ws.append(w)
        if zs: return sg(sum(w * z for w, z in zip(ws, zs)) / sum(ws))
    return None


# ---- fe_hunt blend check (Siddhant 13:30): new XGB (base + 30 ratios + n,k) and its control, alone and in the 19-model mean
names = OURS + V2A + list(V1A) + list(EXTRA)
V = {l: load_v2(l) for l in names}; T = {l: load_test(l) for l in names}
assert all(v is not None and len(v) == len(yv) for v in V.values()) and all(t is not None for t in T.values()), "missing leg"
D = ROOT / "out/fe_hunt/full"; H = 1_343_819 - S
for k in ("control", "new"):
    if (D / f"{k}_v2.npy").exists():
        V[f"fe_{k}"] = np.load(D / f"{k}_v2.npy").astype(np.float64)
        T[f"fe_{k}"] = pd.read_csv(D / f"{k}_test.csv").set_index("id")["watched"].reindex(IDS).to_numpy()
def sc(p): return A(yv, p), A(yv[:H], p[:H]), A(yv[H:], p[H:])
def mean(P, ls): return sum(P[l] for l in ls) / len(ls)
L19 = names; rows = {}
rows["S1 19-model mean (public 0.83529)"] = L19
for k in ("control", "new"):
    if f"fe_{k}" in V:
        rows[f"S1 + fe_{k} (20 models)"] = L19 + [f"fe_{k}"]
        rows[f"S1 with xgb -> fe_{k}"] = [l if l != "xgb" else f"fe_{k}" for l in L19]
print(f"{'solo':38s} {'V2':>8s} {'h1':>8s} {'h2':>8s}")
for l in ["xgb", "fe_control", "fe_new"]:
    if l in V: a = sc(V[l]); print(f"  {l:36s} {a[0]:.5f} {a[1]:.5f} {a[2]:.5f}")
print("blends (equal probability mean):")
base = sc(mean(V, L19))
out = {}
for name, ls in rows.items():
    a = sc(mean(V, ls)); out[name] = dict(v2=a[0], h1=a[1], h2=a[2], legs=ls)
    print(f"  {name:36s} {a[0]:.5f} {a[1]:.5f} {a[2]:.5f}  d {a[0]-base[0]:+.5f}")
if "fe_new" in T:
    p = mean(T, L19 + ["fe_new"]); f = D / "blend_S1_plus_fe_new.csv"
    pd.DataFrame({"id": IDS, "watched": p}).to_csv(f, index=False); print("wrote (NOT submitted)", f.relative_to(ROOT))
    prev = mean(T, L19); print("test spearman vs S1:", round(float(spearmanr(p, prev)[0]), 5))
(ROOT / "work/fe_hunt/results/blend_full_v2.json").write_text(json.dumps(out, indent=1))
