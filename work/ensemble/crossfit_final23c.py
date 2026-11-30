"""CROSS-FIT weights for FINAL23c (Siddhant 23:36 "Cross-fit weights first").
hill-climb from equal fit on h1 -> scored on h2, and fit on h2 -> scored on h1 (both honest). Final weights =
0.5 * mean(w_h1fit, w_h2fit) + 0.5 * equal (same 50/50 shrink as FINAL23c_w). Honest estimate = mean of the two
out-of-half deltas. Below: the original header of weight_final23c.py.

Weight-tune FINAL23c (Siddhant 23:27 "Weight-tune FINAL23c"; Caruana / hill-climb allowed since 22:45, rank avg banned).
Honest protocol (as work/blendlab/optimise.py): weights FIT on V2 h1, SCORED on V2 h2 vs FINAL23c's equal prob mean.
Pick rule, fixed before scoring: the method with the highest h2 paired-bootstrap 2.5% bound (gain AND robustness);
it must also be > 0 on h2 overall. Shipped weights = the h1-fit weights that were scored (no refit on all V2).
Test legs = the exact full-refit arrays build_final22.py --plus-afw54 --swap-bfw54 --swap-fwbag uses (copied loaders);
self-check: the equal mean must rebuild out/final22/FINAL23c_bfw54_fwbag.csv to < 1e-6.
  python work/ensemble/weight_final23c.py
"""
import hashlib, json, sys, time, types, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "out/ensemble"; OUT.mkdir(parents=True, exist_ok=True)
t0 = time.perf_counter(); N = 1_037_090
rec = json.load(open(ROOT / "work/final22/final23c.json")); LEGS = rec["legs"]; k = len(LEGS); assert k == 23

# ---------------- V2 preds (as build_final22: pool + extras) ----------------
Z = np.load(ROOT / "out/blendlab/pool_v2.npz", allow_pickle=True)
V = {l: Z["P"][:, i].astype(np.float64) for i, l in enumerate(Z["legs"])}
y = np.load(ROOT / "out/sid/y.npy").astype(np.int64)[1_150_000:]; H = int(Z["H"]); n = len(y)
m = lambda pat, ss: np.mean([np.load(ROOT / pat.format(s=s)).astype(np.float64) for s in ss], 0)
V["fw54"] = m("out/tabr/n2/V2/fw54_s{s}_va.npy", (0, 1))
V["A_fw54"] = m("out/tabr/n2/V2/A_fw54_s{s}_va.npy", (0, 1, 2)); V["B_fw54"] = m("out/tabr/n2/V2/B_fw54_s{s}_va.npy", (0, 1, 2))
V["fwbag"] = m("out/fwbag/fwbag15x530_s{s}_v2.npy", range(10, 15))
P = np.column_stack([V[l] for l in LEGS])
eqv = P.mean(1); assert abs(A(y, eqv) - rec["v2"]) < 1e-9, (A(y, eqv), rec["v2"])
print(f"V2 rebuilt {A(y, eqv):.6f} = record {rec['v2']:.6f}  ({time.perf_counter() - t0:.0f}s)")

# ---------------- test preds (copied loaders; every leg a full refit) ----------------
src = (ROOT / "work/merge/everything.py").read_text().split("# ---- \"everything\" ensembles")[0]
E = types.ModuleType("ev"); E.__file__ = str(ROOT / "work/merge/everything.py"); exec(compile(src, "everything.py", "exec"), E.__dict__)
IDS = E.IDS; T = {}
for l in ("cb", "nn", "tf", "lgb31ord", "tabm_ple", "tabm_ple32", "tabm_rawple", "tabm_raw42", "tabm_raw48", "realmlp"):
    T[l] = E.load_test(l).astype(np.float64)
for b, ver in (("mini101", "v2"), ("miniraw101", "v2"), ("minitop250", "v2"), ("corrected_cat", "v1")):
    ts = [E.load_test(b).astype(np.float64)]
    for s in (202, 303):
        vp = ROOT / f"out/arsen_{ver}_seeds/{b}/predictions/{b}_s{s}_valid.npy"; tp = vp.with_name(f"{b}_s{s}_test.npy")
        if vp.exists() and tp.exists(): ts.append(np.load(tp).astype(np.float64))
    T[b + "_bag"] = np.mean(ts, 0); print(f"{b}_bag: {len(ts)} full-refit seeds")
EXPECT = {"stablecore": {f"stablecore_s{s}": round(i * 1.2) for s, i in {30: 592, 31: 517, 32: 471, 33: 498, 34: 615, 35: 564}.items()},
          "drift_pruned": {f"driftall_s{s}": round(i * 1.2) for s, i in ((0, 352), (1, 260), (2, 273))},
          "negds": {f"negds_s{s}": round(i * 1.2) for s, i in ((20, 278), (21, 280), (22, 320), (23, 355), (24, 272))},
          "dart": {"dart_s40h": 720}}
for fam, mem in EXPECT.items():
    arrs = []
    for tag, rounds in mem.items():
        res = json.load(open(ROOT / f"out/timescreen/full/FULL_{tag}_result.json")); assert res.get("full") is True and res["rounds"] == rounds, tag
        a = np.load(ROOT / f"out/timescreen/full/FULL_{tag}_test.npy").astype(np.float64)
        assert a.shape == (N,) and np.isfinite(a).all() and abs(a.mean() - res["test_mean"]) < 1e-6, tag; arrs.append(a)
    T[fam] = np.mean(arrs, 0)
arrs = []
for sd, rounds in zip(range(10, 15), (482, 352, 481, 431, 418)):
    res = json.load(open(ROOT / f"out/fwbag/full/FULL_fwbag15x530_s{sd}_result.json"))
    assert res.get("full") is True and res["rounds"] == rounds and res["nfit"] == 1_537_638, sd
    arrs.append(np.load(ROOT / f"out/fwbag/full/FULL_fwbag15x530_s{sd}_test.npy").astype(np.float64))
T["fwbag"] = np.mean(arrs, 0)
def csv_leg(path, sha12):
    f = ROOT / path; assert hashlib.sha256(f.read_bytes()).hexdigest().startswith(sha12), path
    d = pd.read_csv(f); assert len(d) == N and d["id"].is_unique
    return d.set_index("id")["watched"].reindex(IDS).to_numpy(np.float64)
T["n1bA"] = csv_leg("out/merge/test/n1b_A.csv", "be439b2e0a71"); T["fw54"] = csv_leg("out/merge/test/n2_fw54.csv", "f7889f352f42")
T["A_fw54"] = csv_leg("out/merge/test/n2_A_fw54.csv", "6932b3daf438"); T["B_fw54"] = csv_leg("out/merge/test/n2_B_fw54.csv", "cc8b8c58811f")
TM = np.column_stack([T[l] for l in LEGS]); assert TM.shape == (N, k) and np.isfinite(TM).all()
f23c = pd.read_csv(ROOT / rec["file"].replace("\\", "/")).set_index("id")["watched"].reindex(IDS).to_numpy()
diff = np.abs(TM.mean(1) - f23c).max(); print(f"test rebuild of FINAL23c: max |diff| {diff:.2e}  ({time.perf_counter() - t0:.0f}s)"); assert diff < 1e-6

# ---------------- weight search: fit h1, score h2 ----------------
def fauc(yy, s):
    o = np.argsort(s, kind="stable"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = yy.sum(); return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))
h1, h2 = slice(0, H), slice(H, n); y1, y2 = y[h1], y[h2]; P1 = P[h1]
def caruana(M, yy, steps=60):
    cnt = np.zeros(k); j0 = int(np.argmax([fauc(yy, M[:, j]) for j in range(k)])); cnt[j0] = 1; s = M[:, j0].copy()
    best, bc = fauc(yy, s), cnt.copy()
    for t in range(1, steps):
        sc = [fauc(yy, (s + M[:, j]) / (t + 1)) for j in range(k)]; j = int(np.argmax(sc)); s += M[:, j]; cnt[j] += 1
        if sc[j] > best: best, bc = sc[j], cnt.copy()
    return bc / bc.sum()
def hill(M, yy, w0, iters=4, grid=(-0.5, -0.25, 0.25, 0.5, 1.0)):
    w = w0.copy(); best = fauc(yy, M @ w)
    for _ in range(iters):
        moved = False
        for j in range(k):
            for g in grid:
                v = w.copy(); v[j] = max(0.0, v[j] * (1 + g) if v[j] > 0 else (0.02 if g > 0 else 0)); v /= v.sum()
                s = fauc(yy, M @ v)
                if s > best + 1e-7: best, w, moved = s, v, True
        if not moved: break
    return w
uni = np.ones(k) / k
P2 = P[h2]
wa = hill(P1, y1, uni); print(f"hill h1 {time.perf_counter() - t0:.0f}s")
wb = hill(P2, y2, uni); print(f"hill h2 {time.perf_counter() - t0:.0f}s")
rng = np.random.default_rng(0)
b2 = [H + rng.integers(0, n - H, n - H) for _ in range(200)]; b1 = [rng.integers(0, H, H) for _ in range(200)]
def score(w, half):
    s = P @ w; rows = h2 if half == 2 else h1; yy = y[rows]
    d = A(yy, s[rows]) - A(yy, eqv[rows]); bi = b2 if half == 2 else b1
    bs = np.array([fauc(y[i], s[i]) - fauc(y[i], eqv[i]) for i in bi])
    blk = np.array_split(np.arange(n)[rows], 4); bk = sum(A(y[b], s[b]) > A(y[b], eqv[b]) for b in blk)
    return dict(d=d, boot=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], p_pos=float((bs > 0).mean()), blocks=int(bk))
res = {"fit h1 -> h2 (hill)": score(wa, 2), "fit h2 -> h1 (hill)": score(wb, 1),
       "fit h1 -> h2 (50/50)": score(0.5 * wa + 0.5 * uni, 2), "fit h2 -> h1 (50/50)": score(0.5 * wb + 0.5 * uni, 1)}
for nm, r in res.items(): print(f"{nm:24s} d {r['d']:+.6f} blocks {r['blocks']}/4 boot [{r['boot'][0]:+.6f},{r['boot'][1]:+.6f}] P>0 {r['p_pos']:.2f}")
est = 0.5 * (res["fit h1 -> h2 (50/50)"]["d"] + res["fit h2 -> h1 (50/50)"]["d"])
print(f"honest cross-fit estimate (50/50): {est:+.6f}")
from scipy.stats import spearmanr
wc = 0.5 * (0.5 * (wa + wb)) + 0.5 * uni; wc /= wc.sum()
wprev = np.array([json.load(open(ROOT / "work/ensemble/weight_final23c.json"))["methods"]["50/50 hill+eq"]["weights"][l] for l in LEGS])
print(f"weight corr h1-fit vs h2-fit {np.corrcoef(wa, wb)[0, 1]:.3f}; L1 cross-fit vs FINAL23c_w {np.abs(wc - wprev / wprev.sum()).sum():.3f}")
pt = TM @ wc; assert np.isfinite(pt).all() and (pt > 0).all() and (pt < 1).all()
f = OUT / "FINAL23c_xw.csv"; pd.DataFrame({"id": IDS, "watched": pt}).to_csv(f, index=False)
chk = pd.read_csv(f); ss = pd.read_csv(ROOT / "data/sharechat/sample_submission.csv")
assert list(chk.columns) == ["id", "watched"] and chk["id"].is_unique and len(chk) == N and set(chk["id"]) == set(ss["id"])
pw = pd.read_csv(OUT / "FINAL23c_w.csv").set_index("id")["watched"].reindex(IDS).to_numpy()
out = dict(legs=LEGS, w_h1fit=dict(zip(LEGS, map(float, wa))), w_h2fit=dict(zip(LEGS, map(float, wb))), w_final=dict(zip(LEGS, map(float, wc))),
           scores=res, crossfit_estimate=est, file=str(f.relative_to(ROOT)), sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
           v2_in_sample=A(y, P @ wc), sp_vs_final23c=float(spearmanr(pt, f23c)[0]), sp_vs_final23c_w=float(spearmanr(pt, pw)[0]),
           range=[float(pt.min()), float(pt.max())], mean=float(pt.mean()), weight_corr=float(np.corrcoef(wa, wb)[0, 1]))
print(f"wrote {out['file']} sha256 {out['sha256'][:12]} V2(in-sample) {out['v2_in_sample']:.6f} sp vs 23c {out['sp_vs_final23c']:.6f} vs 23c_w {out['sp_vs_final23c_w']:.6f}")
print("weights: " + ", ".join(f"{l} {x:.3f}" for l, x in sorted(zip(LEGS, wc), key=lambda t: -t[1])))
(ROOT / "work/ensemble/crossfit_final23c.json").write_text(json.dumps(out, indent=1))
print(f"total {time.perf_counter() - t0:.0f}s")
