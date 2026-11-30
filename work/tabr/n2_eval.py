"""Evaluate the N2 column-sampling arms (CPU): solo V2 (2-seed prob mean), vs ctrl XGB / N1b A, equal-prob-mean deltas
vs sub19 (public-best composition), 8-block sign counts. Downloads /tabr2/n2/V2 from krishna first.
Usage: python work/tabr/n2_eval.py"""
import json, os
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
os.environ.setdefault("MODAL_PROFILE", "modal-acct-k")
import modal
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "out/tabr/n2/V2"; D.mkdir(parents=True, exist_ok=True)
vol = modal.Volume.from_name("sid-sharechat")
for e in vol.listdir("tabr2/n2/V2"):
    n = e.path.split("/")[-1]
    if n.endswith((".json", "_va.npy")) and not (D / n).exists():
        with open(D / n, "wb") as f:
            for ch in vol.read_file(e.path): f.write(ch)
SPEC = json.loads((ROOT / "work/merge/legs.json").read_text()); S0 = 1_150_000
y = np.load(ROOT / "out/sid/y.npy").astype(np.int8)[S0:]; B8 = np.array_split(np.arange(len(y)), 8)
lg = lambda p: np.log(np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6) / (1 - np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6))); sg = lambda z: 1 / (1 + np.exp(-z))
def leg(n):
    zs, ws = [], []
    for pat, w in SPEC[n]["fold"]:
        for p in sorted(ROOT.glob(pat.format(f="V2"))): zs.append(lg(np.load(p))); ws.append(w)
    return sg(sum(w * z for w, z in zip(ws, zs)) / sum(ws))
names19 = ["xgb", "cb", "nn", "tf", "d3_101", "lgb31ord", "mini101", "miniraw101", "minitop250", "corrected_d5", "corrected_d8",
           "corrected_cat", "tabm_ple", "tabm_ple32", "tabm_rawple", "tabm_raw42", "tabm_raw48", "tabr2"]
P = {k: leg(k) for k in names19}; P["realmlp"] = np.load(ROOT / "out/realmlp/runs/v2_r2_ep24/va_pred.npy").astype(np.float64)
tot = np.sum(np.stack(list(P.values())), 0); n = len(P); sub19 = tot / n; minus = tot - P["tabr2"]
a19 = roc_auc_score(y, sub19); b19 = [roc_auc_score(y[b], sub19[b]) for b in B8]
A = np.load(ROOT / "out/tabr/n1b/V2/A_past_va.npy").astype(np.float64); Bm = np.load(ROOT / "out/tabr/n1b/V2/B_pastH_va.npy").astype(np.float64)
ctrl = np.load(ROOT / "out/tabr/n1/V2/ctrl_va.npy").astype(np.float64)
def ens(p, members): q = np.mean(members, 0); return roc_auc_score(y, q) - a19, sum(roc_auc_score(y[b], q[b]) > s for b, s in zip(B8, b19))
cands = {"ctrl(xgb)": ctrl, "N1b_A": A, "N1b_B": Bm}
res = {}
for arm in ("dup54", "fw54", "cs07", "cs10"):
    fs = [D / f"{arm}_s{s}_va.npy" for s in (0, 1)]
    if all(f.exists() for f in fs):
        cands[arm] = np.mean([np.load(f).astype(np.float64) for f in fs], 0)
        res[arm] = {"seeds": [json.load(open(D / f"{arm}_s{s}.json"))["auc"] for s in (0, 1)],
                    "f54_gain": [json.load(open(D / f"{arm}_s{s}.json"))["f54_gain"] for s in (0, 1)]}
base18 = [v for k, v in P.items() if k != "tabr2"]
print(f"sub19 {a19:.6f} | ctrl solo {roc_auc_score(y, ctrl):.5f}")
print("cand | solo | d_ctrl | seeds | 19-tabr2+c (blocks) | 19+c | 19-xgb-tabr2+c (swap for xgb)")
for k, p in cands.items():
    s = roc_auc_score(y, p); e1 = ens(p, base18 + [p]); e2 = ens(p, list(P.values()) + [p])
    sw = ens(p, [v for kk, v in P.items() if kk not in ("tabr2", "xgb")] + [p])
    extra = res.get(k, {}); res.setdefault(k, {}).update(solo=s, d_ctrl=s - roc_auc_score(y, ctrl), ens_swap_tabr2=e1, ens_add=e2, ens_swap_xgb=sw)
    print(f"{k:10s} {s:.5f} {s - roc_auc_score(y, ctrl):+.5f} {[round(x, 5) for x in extra.get('seeds', [])]} "
          f"{e1[0]:+.6f} ({e1[1]}/8) {e2[0]:+.6f} {sw[0]:+.6f} ({sw[1]}/8)")
(ROOT / "work/tabr/results/n2_eval.json").write_text(json.dumps(res, indent=1, default=float))
