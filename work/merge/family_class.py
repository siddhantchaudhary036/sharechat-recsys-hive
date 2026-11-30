"""Family-class weighted ensemble of FULL-FIT models only, with N1 (Siddhant 2026-11-25 ~16:45).

Members = the public-best 19 (1_all_eq, 0.83529) with tabr2 -> N1 (Siddhant 16:05 "drop tabr and replace with n1").
Excluded: tabr2 (dropped), fe_new (fit on [0,1.15M) only, not a full fit), dcn / dcn2 / tabr (no full fit or weak).
Weights are fixed by rule (no search, no Caruana). V2 AUC is printed for reference only.
Usage (repo root): python work/merge/family_class.py
"""
import glob, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score as A

ROOT = Path(__file__).resolve().parents[2]; Q = ROOT / "out/merge/queue_d3"; Q.mkdir(parents=True, exist_ok=True)
SPEC = json.loads((ROOT / "work/merge/legs.json").read_text())
IDS = pd.read_csv(ROOT / "data/sharechat/sample_submission.csv")["id"].to_numpy()
y = np.load(ROOT / "out/sid/y.npy"); S = 1_150_000; yv = y[S:]; H = 1_343_819 - S
def lg(p): p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def sg(z): return 1 / (1 + np.exp(-z))

# model class of every full-fit member
GBDT = {"xgb": "ours", "cb": "ours", "n1": "ours",
        "d3_101": "arsen_v2", "lgb31ord": "arsen_v2",
        "corrected_d5": "arsen_v1", "corrected_d8": "arsen_v1", "corrected_cat": "arsen_v1"}
NN = {"nn": "ours", "tf": "ours", "realmlp": "ours",
      "mini101": "arsen_v2", "miniraw101": "arsen_v2", "minitop250": "arsen_v2",
      "tabm_ple": "arsen_v1", "tabm_ple32": "arsen_v1", "tabm_rawple": "arsen_v1", "tabm_raw42": "arsen_v1", "tabm_raw48": "arsen_v1"}
ALL = list(GBDT) + list(NN)
TEST = {"n1": "out/registry/n1_xgb/full/n1.csv", "realmlp": "out/realmlp/test/realmlp_full.csv"}
V2P = {"n1": "out/registry/n1_xgb/v2/n1_va.npy", "realmlp": "out/realmlp/runs/v2_r2_ep24/va_pred.npy"}


def load_test(l):
    p = ROOT / (TEST.get(l) or SPEC.get(l, {}).get("test") or
                next(f"out/{v}/test/{l}.csv" for v in ("arsen_v1", "arsen_v2") if (ROOT / f"out/{v}/test/{l}.csv").exists()))
    d = pd.read_csv(p); assert len(d) == len(IDS) and d["id"].is_unique, l
    v = d.set_index("id")["watched"].reindex(IDS).to_numpy(np.float64)
    assert np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all(), l
    return v, str(p.relative_to(ROOT))


def load_v2(l):
    if l in V2P: return np.load(ROOT / V2P[l]).astype(np.float64)
    for ver in ("arsen_v1", "arsen_v2"):
        p = ROOT / f"out/{ver}/predictions/{l}_valid.npy"
        if p.exists(): return np.load(p).astype(np.float64)
    zs, ws = [], []
    for pat, w in SPEC[l]["fold"]:
        for f in sorted(glob.glob(str(ROOT / pat.format(f="V2")))): zs.append(lg(np.load(f))); ws.append(w)
    return sg(sum(w * z for w, z in zip(ws, zs)) / sum(ws))


OPT = ["tabr2"]   # full fit (all train rows, LOG 25 Nov 00:40 / 04:45); only in schemes that name it (Siddhant 17:20)
V = {l: load_v2(l) for l in ALL + OPT}; TT = {l: load_test(l) for l in ALL + OPT}; T = {l: v for l, (v, _) in TT.items()}
assert all(len(v) == len(yv) for v in V.values())

def nest(groups):  # equal weight per group, equal inside a group; groups = {name: {sub: [legs]}} or {name: [legs]}
    w = {}
    for g in groups.values():
        subs = g if isinstance(g, dict) else {"_": g}
        for ls in subs.values():
            for l in ls: w[l] = w.get(l, 0) + 1 / len(groups) / len(subs) / len(ls)
    return w
def by(cls, fam): return [l for l in cls if cls[l] == fam]
FAMS = ("ours", "arsen_v2", "arsen_v1")
C = {
    "ref_eq19": {l: 1.0 for l in ALL},
    # class 50/50 (GBDT vs NN), equal inside each class
    "K1_class": nest({"gbdt": list(GBDT), "nn": list(NN)}),
    # class 50/50, then equal per pipeline family inside each class, equal inside
    "K2_class_family": nest({"gbdt": {f: by(GBDT, f) for f in FAMS}, "nn": {f: by(NN, f) for f in FAMS}}),
    # pipeline family 1/3 each, equal inside (F3 with n1)
    "F3_family": nest({f: by(GBDT, f) + by(NN, f) for f in FAMS}),
    # pipeline family 1/3, then class 50/50 inside each family
    "K3_family_class": nest({f: {"gbdt": by(GBDT, f), "nn": by(NN, f)} for f in FAMS}),
    # Siddhant 17:05 after K1 public 0.83526: 50% ours (6, equal) / 50% Arsen (13, equal)
    "H_ours50_arsen50": nest({"ours": by(GBDT, "ours") + by(NN, "ours"),
                              "arsen": [l for l in ALL if GBDT.get(l, NN.get(l)) != "ours"]}),
    # Siddhant 17:20: same 50/50, tabr2 back in the ours half (ours 7 equal)
    "H2_ours50_arsen50_tabr2": nest({"ours": by(GBDT, "ours") + by(NN, "ours") + ["tabr2"],
                                     "arsen": [l for l in ALL if GBDT.get(l, NN.get(l)) != "ours"]}),
}
ref = sum(T[l] for l in ALL) / len(ALL); res = {}
print(f"{'blend':18s} {'V2':>8s} {'h1':>8s} {'h2':>8s} {'sp/eq19':>8s} gbdt_share n1_w")
for n, w in C.items():
    s = sum(w.values()); w = {l: x / s for l, x in w.items()}
    pv = sum(w[l] * V[l] for l in w); pt = sum(w[l] * T[l] for l in w)
    r = dict(v2=A(yv, pv), h1=A(yv[:H], pv[:H]), h2=A(yv[H:], pv[H:]), sp=float(spearmanr(pt, ref)[0]),
             gbdt=sum(w.get(l, 0) for l in GBDT), weights={l: round(x, 5) for l, x in w.items()}); res[n] = r
    print(f"{n:18s} {r['v2']:.5f} {r['h1']:.5f} {r['h2']:.5f} {r['sp']:.5f}  {r["gbdt"]:.3f}  {w["n1"]:.4f}")
    np.save(ROOT / f"out/merge/test_{n}.npy", pt)
res["solo_v2"] = {l: round(A(yv, V[l]), 5) for l in ALL + OPT}
res["test_files"] = {l: p for l, (_, p) in TT.items()}
(ROOT / "work/merge/results/family_class.json").write_text(json.dumps(res, indent=1))
