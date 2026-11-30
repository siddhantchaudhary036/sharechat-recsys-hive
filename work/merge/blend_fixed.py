"""Fixed-rule blends (no fitted weights, no Caruana; Siddhant 2026-11-25). Public LB is the judge; V2 AUC is printed
for information only. For each blend: V2 AUC (all rows + second half), test logit/rank correlation with the already
submitted files, and a submission CSV in out/merge/fixed/.
Usage (repo root): python work/merge/blend_fixed.py
"""
import glob, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score as A

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/merge/fixed"; OUT.mkdir(parents=True, exist_ok=True)
SPEC = json.loads((ROOT / "work/merge/legs.json").read_text())
y = np.load(ROOT / "out/sid/y.npy"); S, MID = 1_150_000, 1_343_819; yv = y[S:]; b = slice(MID - S, None)
ss = pd.read_csv(ROOT / "data/sharechat/sample_submission.csv"); IDS = ss["id"].to_numpy()


def lg(p): p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def sg(z): return 1 / (1 + np.exp(-z))


def v2(l):  # V2 valid probs (logit-mean over the leg's files, as caruana.py does), returned as probabilities
    zs, ws = [], []
    for pat, w in SPEC[l]["fold"]:
        for f in sorted(glob.glob(str(ROOT / pat.format(f="V2")))): zs.append(lg(np.load(f))); ws.append(w)
    return sg(sum(w * z for w, z in zip(ws, zs)) / sum(ws))


def test(l):
    d = pd.read_csv(ROOT / SPEC[l]["test"]); p = d.set_index("id")["watched"].reindex(IDS).to_numpy()
    assert np.isfinite(p).all(); return p


GBDT = ["xgb", "cb", "lgb31ord", "d3_101"]; NNS = ["nn", "mini101", "miniraw101", "minitop250"]; TF = ["tf"]
ALL9 = GBDT + NNS + TF
V = {l: v2(l) for l in ALL9}; T = {l: test(l) for l in ALL9}


def prob_mean(P, w): return sum(w[l] * P[l] for l in w) / sum(w.values())
def logit_mean(P, w): return sg(sum(w[l] * lg(P[l]) for l in w) / sum(w.values()))
def rank_mean(P, w): return sum(w[l] * rankdata(P[l]) / len(P[l]) for l in w) / sum(w.values())


fam = {**{l: 0.45 / len(GBDT) for l in GBDT}, **{l: 0.45 / len(NNS) for l in NNS}, "tf": 0.10}
BLENDS = {
    "eq9_prob": (prob_mean, {l: 1 for l in ALL9}),
    "eq9_logit": (logit_mean, {l: 1 for l in ALL9}),
    "eq9_rank": (rank_mean, {l: 1 for l in ALL9}),
    "family_prob": (prob_mean, fam),
    "arsen5_prob": (prob_mean, {l: 1 for l in ["lgb31ord", "d3_101", "mini101", "miniraw101", "minitop250"]}),
}
sub_old = lg(pd.read_csv(ROOT / "out/merge/submission_c9504da4.csv").set_index("id")["watched"].reindex(IDS).to_numpy())
sub_m3 = lg(pd.read_csv(ROOT / "out/merge/submission_41389bd6.csv").set_index("id")["watched"].reindex(IDS).to_numpy())
print("reference (public): c9504da4 = 0.83495, 41389bd6 = 0.83491")
print(f"{'blend':12s} {'V2 all':>8s} {'V2 2nd':>8s} | test corr vs c9504da4 / 41389bd6 (logit; spearman) | file")
rows = {}
for name, (fn, w) in BLENDS.items():
    pv, pt = fn(V, w), fn(T, w)
    if fn is rank_mean: pt = np.clip(pt, 1e-6, 1 - 1e-6)                   # ranks in (0,1]: valid probabilities for AUC
    zt = lg(pt)
    c_old, c_m3 = np.corrcoef(zt, sub_old)[0, 1], np.corrcoef(zt, sub_m3)[0, 1]
    s_old = spearmanr(zt, sub_old)[0]
    sub = pd.DataFrame({"id": IDS, "watched": pt}); assert np.isfinite(pt).all() and (pt >= 0).all() and (pt <= 1).all()
    tmp = OUT / "tmp.csv"; sub.to_csv(tmp, index=False); h = hashlib.sha1(tmp.read_bytes()).hexdigest()[:8]
    dst = OUT / f"sub_{name}_{h}.csv"; tmp.replace(dst)
    rows[name] = dict(v2=A(yv, pv), v2_h2=A(yv[b], pv[b]), corr_old=c_old, corr_m3=c_m3, spearman_old=s_old, weights=w, file=str(dst.relative_to(ROOT)))
    print(f"{name:12s} {rows[name]['v2']:.5f} {rows[name]['v2_h2']:.5f} | {c_old:.4f} / {c_m3:.4f} ; {s_old:.4f} | {dst.name}")
(ROOT / "work/merge/results/blend_fixed.json").write_text(json.dumps(rows, indent=1, default=float))
print("saved work/merge/results/blend_fixed.json")
