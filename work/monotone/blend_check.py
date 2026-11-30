"""Monotone-XGB leg, step 4 (CPU, free): judge the V2 preds.
1. Solo V2 AUC vs the control (1771ead8 V2 = xgb leg, out/sid/blend_preds/...1771ead8__V2_va.npy).
2. Blend gate (same Caruana as work/tabr/v2arm_check.py; weights picked on V2 rows [1.15M, 1,343,819), scored on the rest):
   base4 (xgb cb nn tf) + mono; full legs.json pool + mono; and mono REPLACING xgb in each.
3. Slices of the solo delta: hours after the fit end (V2 = 0-13h), and rows where >= 1 constrained feature lies outside
   its fit-window [min, max] (the extrapolation rows the constraint is meant to help).
Usage (repo root): python work/monotone/blend_check.py [path_to_mono_va.npy]"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work/tabr")); sys.path.insert(0, str(ROOT / "work/drift"))
from common import NUM, UI, VI, _tr, H_TR

SPEC = json.loads((ROOT / "work/merge/legs.json").read_text())
y = np.load(ROOT / "out/sid/y.npy").astype(np.int8); S = 1_150_000; CUT = 1_343_819; M = CUT - S; N = len(y)
ya, yb, yv = y[S:CUT], y[CUT:], y[S:]


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def caruana(preds, yy, steps=60):                       # copy of work/tabr/v2arm_check.caruana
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


def leg(name):
    zs, ws = [], []
    for pat, w in SPEC[name]["fold"]:
        for p in sorted(ROOT.glob(pat.format(f="V2"))): zs.append(logit(np.load(p))); ws.append(w)
    return sum(w * z for w, z in zip(ws, zs)) / sum(ws) if zs else None


def blend(P):
    cnt = caruana({l: p[:M] for l, p in P.items()}, ya); t = sum(cnt.values()); w = {l: c / t for l, c in cnt.items() if c}
    return roc_auc_score(yb, sum(w[l] * P[l][M:] for l in w)), w


def constrained_cols(names):
    col = {n: i for i, n in enumerate(NUM)}; out = np.empty((N, len(names)), np.float32); CH = 100_000
    lat = [n for n in names if n.startswith("latent_")]; raw = [n for n in names if not n.startswith("latent_")]
    for s in range(0, N, CH):
        e = min(s + CH, N); X = np.asarray(_tr["num"][s:e])
        E = np.nan_to_num(np.asarray(_tr["emb"][s:e], dtype=np.float32)) if lat else None
        for j, n in enumerate(names):
            if n in raw: out[s:e, j] = X[:, col[n]]
            else:
                p, q = int(n.split("_u")[1][0]), int(n.split("_v")[1][0])
                out[s:e, j] = (E[:, UI[p] * 32:(UI[p] + 1) * 32] * E[:, VI[q] * 32:(VI[q] + 1) * 32]).sum(1) \
                    + X[:, col[f"feature{33 + p}"]] + X[:, col[f"feature{47 + q}"]]
    return out


mono_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out/registry/mono_xgb/v2/mono_va.npy"
z_m = logit(np.load(mono_path)); L = {k: leg(k) for k in SPEC}; L = {k: v for k, v in L.items() if v is not None}
z_c = L["xgb"]; assert len(z_m) == len(z_c) == N - S
res = dict(solo=roc_auc_score(yv, z_m), ctrl=roc_auc_score(yv, z_c), corr_ctrl=float(np.corrcoef(z_m, z_c)[0, 1]))
res["d_solo"] = res["solo"] - res["ctrl"]
res["half2_solo"] = roc_auc_score(yb, z_m[M:]); res["half2_ctrl"] = roc_auc_score(yb, z_c[M:])
print(f"solo V2 {res['solo']:.5f} vs ctrl {res['ctrl']:.5f}  d {res['d_solo']:+.5f}  corr {res['corr_ctrl']:.4f}  "
      f"(half2 {res['half2_solo']:.5f} vs {res['half2_ctrl']:.5f})")

base4 = {k: L[k] for k in ("xgb", "cb", "nn", "tf")}; pool = dict(L)
for nm, base in (("base4", base4), ("pool", pool)):
    ref, _ = blend(base); add, wa = blend({**base, "mono": z_m})
    swap, ws = blend({**{k: v for k, v in base.items() if k != "xgb"}, "mono": z_m})
    res[nm] = dict(ref=ref, add=add, d_add=add - ref, w_add=wa.get("mono", 0), w_xgb_add=wa.get("xgb", 0),
                   swap=swap, d_swap=swap - ref, w_swap=ws.get("mono", 0))
    print(f"{nm:6s} ref {ref:.5f} | +mono {add:.5f} ({add - ref:+.6f}, w mono {wa.get('mono', 0):.2f} xgb {wa.get('xgb', 0):.2f}) "
          f"| mono replaces xgb {swap:.5f} ({swap - ref:+.6f}, w {ws.get('mono', 0):.2f})")

hrs = H_TR[S:] - H_TR[S - 1]; res["by_hours"] = []
for lo, hi in ((0, 3), (3, 6), (6, 9), (9, 14)):
    m = (hrs >= lo) & (hrs < hi)
    r = dict(h=[lo, hi], n=int(m.sum()), mono=roc_auc_score(yv[m], z_m[m]), ctrl=roc_auc_score(yv[m], z_c[m]))
    r["d"] = r["mono"] - r["ctrl"]; res["by_hours"].append(r)
    print(f"hours after fit end [{lo},{hi}): n {r['n']:6d}  mono {r['mono']:.5f} ctrl {r['ctrl']:.5f}  d {r['d']:+.5f}")

dirs = json.loads((ROOT / "work/monotone/results/directions.json").read_text())["feats"]
names = [n for n, v in dirs.items() if v["dir"] != 0]; X = constrained_cols(names)
lo_, hi_ = np.nanmin(X[:S], 0), np.nanmax(X[:S], 0); Xv = X[S:]
outside = ((Xv < lo_) | (Xv > hi_)).any(1)
q01, q99 = np.nanquantile(X[:S], 0.005, 0), np.nanquantile(X[:S], 0.995, 0)
tail = ((Xv < q01) | (Xv > q99)).any(1)
for tag, m in (("outside fit range", outside), ("in a 0.5% fit tail", tail), ("all inside 0.5-99.5%", ~tail)):
    r = dict(n=int(m.sum()), pos=int(yv[m].sum()))
    if r["pos"] > 20 and r["n"] - r["pos"] > 20:
        r.update(mono=roc_auc_score(yv[m], z_m[m]), ctrl=roc_auc_score(yv[m], z_c[m])); r["d"] = r["mono"] - r["ctrl"]
        print(f"{tag:22s} n {r['n']:6d} pos {r['pos']:5d}  mono {r['mono']:.5f} ctrl {r['ctrl']:.5f}  d {r['d']:+.5f}")
    else:
        print(f"{tag:22s} n {r['n']:6d} pos {r['pos']:5d}  (too few for AUC)")
    res[f"slice_{tag.replace(' ', '_')}"] = r
out = ROOT / "work/monotone/results/blend_check.json"; out.write_text(json.dumps(res, indent=1, default=float)); print("saved", out)
