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

ROOT = Path(__file__).resolve().parents[2]; Q = ROOT / "out/merge/queue"; Q.mkdir(parents=True, exist_ok=True)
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


names = OURS + V2A + list(V1A) + list(EXTRA)
T = {l: load_test(l) for l in names}; T = {l: v for l, v in T.items() if v is not None}
V = {l: load_v2(l) for l in T}; V = {l: v for l, v in V.items() if v is not None and len(v) == len(yv)}
missing = [l for l in names if l not in T]
print("test preds available:", list(T)); print("missing (skipped):", missing)


def pm(P, w): return sum(w[l] * P[l] for l in w) / sum(w.values())
def cb_prev(P):  # our previous submission c9504da4: logit blend xgb .50 / cb .139 / nn .306 / tf .056 -> probability
    w = {"xgb": .5, "cb": .139, "nn": .306, "tf": .056}; return sg(sum(w[l] * lg(P[l]) for l in w) / sum(w.values()))


def blends(P):
    out = {}
    out["all_eq"] = pm(P, {l: 1 for l in P})
    v1 = {l: w for l, w in V1A.items() if l in P}; v2 = {l: 1 for l in V2A if l in P}
    out["arsen"] = 0.5 * pm(P, v1) + 0.5 * pm(P, v2) if v1 else pm(P, v2)
    arsen_all = {l: 1 for l in list(V1A) + V2A if l in P}
    out["half"] = 0.5 * cb_prev(P) + 0.5 * pm(P, arsen_all)
    return out, dict(v1=v1, v2=v2, arsen_all=arsen_all)


bt, detail = blends(T)
Vfull = {l: V[l] for l in T if l in V}
bv = blends(Vfull)[0] if all(l in Vfull for l in OURS) else {}
prev = pd.read_csv(ROOT / "out/merge/submission_c9504da4.csv").set_index("id")["watched"].reindex(IDS).to_numpy()
res = {"available": list(T), "missing": missing, "detail": {k: list(v) for k, v in detail.items()}, "subs": {}}
msgs = {"all_eq": f"S1 everything equal prob mean: {len(T)} models ({', '.join(T)})",
        "arsen": f"S2 Arsen-only: .5*v1 (his weights, {len(detail['v1'])} done) + .5*v2 five equal",
        "half": "S3 .5*our prev blend (c9504da4) + .5*all Arsen equal"}
for i, name in enumerate(["all_eq", "arsen", "half"], 1):
    p = bt[name]; assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    for old in Q.glob(f"{i}_*"): old.unlink()
    f = Q / f"{i}_{name}.csv"; pd.DataFrame({"id": IDS, "watched": p}).to_csv(f, index=False)
    (Q / f"{i}_{name}.txt").write_text(msgs[name], encoding="utf-8")
    r = dict(file=str(f.relative_to(ROOT)), sha1=hashlib.sha1(f.read_bytes()).hexdigest()[:8], mean=float(p.mean()),
             spearman_vs_prev=float(spearmanr(p, prev)[0]),
             v2_auc=(float(A(yv, bv[name])) if name in bv and len(Vfull) == len(T) else None))
    res["subs"][name] = r; print(f"{i} {name:7s} mean {r['mean']:.5f} spearman vs c9504da4 {r['spearman_vs_prev']:.4f} V2 {r['v2_auc']} -> {f.name}")
(ROOT / "work/merge/results/build_subs.json").write_text(json.dumps(res, indent=1))
