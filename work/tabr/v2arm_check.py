"""V2-half blend check for the reopened tabr arms (Siddhant 25 Nov 02:40: keep on ANY positive V2 gain).

Caruana (same as v2half_check.py / work/merge/caruana.py) picks weights on V2 rows [1.15M, 1,343,819) and scores on
[1,343,819, N). Each arm = 2-seed logit bag of out/tabr/screen/<arm>/V2/s*_ep5_va.npy. Two bases:
  base4 = xgb cb nn tf;  pool = every leg in work/merge/legs.json with V2 preds (incl. tabr2, Arsen legs).
Reports: solo V2 AUC + seed AUCs, base4+arm vs base4+tabr2, pool+arm (arm replacing tabr2) vs pool.
Usage: python v2arm_check.py B0_ctrl B1_resid ...
"""
import glob, json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
SPEC = json.loads((ROOT / "work/merge/legs.json").read_text())


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def caruana(preds, yy, steps=60):                       # copy of v2half_check.caruana (that script runs on import)
    cnt = {l: 0 for l in preds}
    b = max(preds, key=lambda l: roc_auc_score(yy, preds[l])); cnt[b] = 1; cur = preds[b].copy(); k = 1; hist = []
    for _ in range(steps):
        cand = {l: roc_auc_score(yy, (cur * k + preds[l]) / (k + 1)) for l in preds}
        l = max(cand, key=cand.get); cur = (cur * k + preds[l]) / (k + 1); k += 1; hist.append((l, cand[l]))
    run = {l: 0 for l in preds}; run[b] = 1; best, best_cnt = roc_auc_score(yy, preds[b]), dict(run)
    for l, a in hist:
        run[l] += 1
        if a > best + 1e-7: best, best_cnt = a, dict(run)
    return best_cnt

y = np.load(ROOT / "out/sid/y.npy").astype(np.int8); S = 1_150_000; CUT = 1_343_819; M = CUT - S
ya, yb, yv = y[S:CUT], y[CUT:], y[S:]


def leg(name):
    zs, ws = [], []
    for pat, w in SPEC[name]["fold"]:
        for p in sorted(ROOT.glob(pat.format(f="V2"))): zs.append(logit(np.load(p))); ws.append(w)
    return sum(w * z for w, z in zip(ws, zs)) / sum(ws) if zs else None


def arm(name):
    fs = sorted(glob.glob(str(ROOT / f"out/tabr/screen/{name}/V2/s*_ep5_va.npy")))
    assert fs, name; z = [logit(np.load(f)) for f in fs]
    return np.mean(z, 0), [roc_auc_score(yv, x) for x in z]


def blend(P):
    cnt = caruana({l: p[:M] for l, p in P.items()}, ya); t = sum(cnt.values()); w = {l: c / t for l, c in cnt.items() if c}
    return roc_auc_score(yb, sum(w[l] * P[l][M:] for l in w)), w


L = {k: leg(k) for k in SPEC}; L = {k: v for k, v in L.items() if v is not None}
base4 = {k: L[k] for k in ("xgb", "cb", "nn", "tf")}
pool = dict(L)
ref = {"base4": blend(base4), "base4+tabr2": blend({**base4, "tabr2": L["tabr2"]}), "pool": blend(pool)}
for k, (a, w) in ref.items():
    print(f"{k:14s} {a:.5f}  " + " ".join(f"{l}={v:.2f}" for l, v in sorted(w.items(), key=lambda x: -x[1])))
print(f"tabr2 solo V2 {roc_auc_score(yv, L['tabr2']):.5f}")
out = dict(ref={k: v[0] for k, v in ref.items()}, arms={})
for name in sys.argv[1:]:
    z, seeds = arm(name)
    b4, w4 = blend({**base4, name: z})
    pl, wp = blend({**{k: v for k, v in pool.items() if k != "tabr2"}, name: z})
    pa, wa = blend({**pool, name: z})
    r = dict(solo=roc_auc_score(yv, z), seeds=seeds, corr_tabr2=float(np.corrcoef(z, L["tabr2"])[0, 1]),
             base4_arm=b4, w_base4=w4.get(name, 0), d_vs_base4=b4 - ref["base4"][0], d_vs_base4_tabr2=b4 - ref["base4+tabr2"][0],
             pool_swap=pl, d_pool_swap=pl - ref["pool"][0], pool_add=pa, d_pool_add=pa - ref["pool"][0], w_pool=wa.get(name, 0))
    out["arms"][name] = r
    print(f"{name:10s} solo {r['solo']:.5f} (seeds {' '.join(f'{s:.5f}' for s in seeds)}) corr(tabr2) {r['corr_tabr2']:.3f} | "
          f"base4+arm {b4:.5f} w={r['w_base4']:.2f} d/base4 {r['d_vs_base4']:+.5f} d/base4+tabr2 {r['d_vs_base4_tabr2']:+.5f} | "
          f"pool swap {r['d_pool_swap']:+.5f} add {r['d_pool_add']:+.5f} w={r['w_pool']:.2f}")
prev = ROOT / "work/tabr/results/v2arm_check.json"
old = json.loads(prev.read_text()) if prev.exists() else {"arms": {}}
old["ref"] = out["ref"]; old["arms"].update(out["arms"]); prev.write_text(json.dumps(old, indent=1))
