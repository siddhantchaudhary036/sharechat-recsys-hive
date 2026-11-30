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

ROOT = Path(__file__).resolve().parents[2]; Q = ROOT / "out/merge/queue_d3"; Q.mkdir(parents=True, exist_ok=True)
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


# ---- family-equal weighting of the 19-model blend (Siddhant ~16:00). Equal weight per family, equal inside a family.
names = OURS + V2A + list(V1A) + list(EXTRA)
V = {l: load_v2(l) for l in names}; T = {l: load_test(l) for l in names}
assert all(v is not None and len(v) == len(yv) for v in V.values()) and all(t is not None for t in T.values())
H = 1_343_819 - S
def fam_w(fams):
    w = {}
    for ls in fams.values():
        for l in ls: w[l] = w.get(l, 0) + 1.0 / len(fams) / len(ls)
    return w
FAMS = {
    "F3_family_pipeline": {"ours": OURS + ["tabr2", "realmlp"], "arsen_v2": V2A, "arsen_v1": list(V1A)},
    "F5_family_fine":     {"ours4": OURS, "tabr": ["tabr2"], "realmlp": ["realmlp"], "arsen_v2": V2A, "arsen_v1": list(V1A)},
}
def pm(P, w): return sum(w[l] * P[l] for l in w) / sum(w.values())
S1w = {l: 1.0 for l in names}; S1t = pm(T, S1w); res = {}
print(f"{'blend':20s} {'V2':>8s} {'h1':>8s} {'h2':>8s} {'sp vs S1':>9s}  v1 share")
for n, w in [("ref_S1_all19 (pub .83529)", S1w)] + [(k, fam_w(f)) for k, f in FAMS.items()]:
    pv, pt = pm(V, w), pm(T, w); v1s = sum(w[l] for l in V1A) / sum(w.values())
    r = dict(v2=A(yv, pv), h1=A(yv[:H], pv[:H]), h2=A(yv[H:], pv[H:]), sp=float(spearmanr(pt, S1t)[0]), v1_share=v1s,
             weights={l: round(x, 4) for l, x in w.items()}); res[n] = r
    print(f"{n:20s} {r['v2']:.5f} {r['h1']:.5f} {r['h2']:.5f} {r['sp']:.5f}  {v1s:.3f}")
    if n.startswith("F"):
        assert np.isfinite(pt).all() and (pt >= 0).all() and (pt <= 1).all()
        f = Q / f"{n}.csv"; pd.DataFrame({"id": IDS, "watched": pt}).to_csv(f, index=False)
        r["file"] = str(f.relative_to(ROOT)); r["sha1"] = hashlib.sha1(f.read_bytes()).hexdigest()[:8]
(ROOT / "work/merge/results/family_blends.json").write_text(json.dumps(res, indent=1))
