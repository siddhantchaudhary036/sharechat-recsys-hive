"""TS_A_full: the TS_A 22-leg equal probability mean with every drift-robust XGB leg replaced by the mean of its FULL
refit members (all 1,537,638 train rows). V2 numbers are from the fit-window twins (the full refits have no V2 rows).
Checks: each family's full-refit test preds vs its fit-window test preds (Spearman, mean); file ids/rows/range.
  python work/timescreen/fetch_full.py && python work/timescreen/build_final.py
"""
import contextlib, glob, hashlib, io, json, runpy
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score as A

ROOT = Path(__file__).resolve().parents[2]
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(str(ROOT / "work/timescreen/blends.py"))
V, T, yv, eqb, C, IDS, H = g["V"], g["T"], g["yv"], g["eqb"], g["C"], g["IDS"], g["H"]
import os
NODART = os.environ.get("NODART") == "1"         # fallback while the 45-min DART full refit is still running
legs = [l for l in C["B6_swap_ourxgb_for_new"] if not (NODART and l == "dart")]
FAM = {"stablecore": "stablecore_s*", "drift_pruned": "driftall_s*", "bagcs": "bagcs_s*", "negds": "negds_s*", "dart": "dart_s*"}
# exact members + rounds (= queue_full.py: V2 best_iter x 1.2); a partial fetch must stop the build, not ship fewer seeds
EXPECT = {"stablecore": {f"stablecore_s{s}": round(i * 1.2) for s, i in {30: 592, 31: 517, 32: 471, 33: 498, 34: 615, 35: 564}.items()},
          "drift_pruned": {f"driftall_s{s}": round(i * 1.2) for s, i in ((0, 352), (1, 260), (2, 273))},
          "bagcs": {f"bagcs_s{s}": round(i * 1.2) for s, i in ((10, 333), (11, 337), (12, 311), (13, 409), (14, 369))},
          "negds": {f"negds_s{s}": round(i * 1.2) for s, i in ((20, 278), (21, 280), (22, 320), (23, 355), (24, 272))},
          "dart": {"dart_s40": round(600 * 1.2)}}
# 22:00 race: the T4 run (dart_s40) vs an H100 copy (dart_s40h, same recipe/seed, app ts-chow-xgb-h100); use the first.
if not (ROOT / "out/timescreen/full/FULL_dart_s40_test.npy").exists() and (ROOT / "out/timescreen/full/FULL_dart_s40h_test.npy").exists():
    EXPECT["dart"] = {"dart_s40h": 720}
TF, rep = dict(T), {}
for fam, pat in FAM.items():
    if NODART and fam == "dart": continue
    fs = sorted(glob.glob(str(ROOT / f"out/timescreen/full/FULL_{pat}_test.npy")))
    if fam == "dart": fs = [x for x in fs if Path(x).name[len("FULL_"):-len("_test.npy")] in EXPECT["dart"]]
    got = {Path(f).name[len("FULL_"):-len("_test.npy")] for f in fs}
    assert got == set(EXPECT[fam]), f"{fam}: expected {sorted(EXPECT[fam])}, found {sorted(got)}"
    for tag, rounds in EXPECT[fam].items():      # each member's own result record (written by chow_xgb.run on chow)
        res = json.load(open(ROOT / f"out/timescreen/full/FULL_{tag}_result.json"))
        assert res.get("full") is True and res["rounds"] == rounds and res["tag"] == f"FULL_{tag}", (tag, res)
        assert res["nfit"] == 1_537_638 or (fam == "negds" and 76_553 < res["nfit"] < 1_537_638), (tag, res["nfit"])
        a = np.load(ROOT / f"out/timescreen/full/FULL_{tag}_test.npy")
        assert a.shape == (1_037_090,) and np.isfinite(a).all() and abs(float(a.mean()) - res["test_mean"]) < 1e-6, tag
    TF[fam] = np.mean([np.load(f).astype(np.float64) for f in fs], 0)
    rep[fam] = dict(n_full=len(fs), sp_vs_fitwindow=float(spearmanr(TF[fam], T[fam])[0]),
                    mean_full=float(TF[fam].mean()), mean_fitwindow=float(T[fam].mean()))
    print(f"{fam:13s} full members {len(fs)} | Spearman vs fit-window {rep[fam]['sp_vs_fitwindow']:.5f} | "
          f"test mean {rep[fam]['mean_full']:.5f} vs {rep[fam]['mean_fitwindow']:.5f}")
pv, pt = eqb(legs, V), eqb(legs, TF)
ss = pd.read_csv(ROOT / "data/sharechat/sample_submission.csv")
assert len(pt) == len(ss) == 1_037_090 and np.isfinite(pt).all() and (pt > 0).all() and (pt < 1).all()
f = ROOT / f"out/timescreen/blends/TS_A_full_{len(legs)}.csv"; pd.DataFrame({"id": IDS, "watched": pt}).to_csv(f, index=False)
chk = pd.read_csv(f); assert chk["id"].is_unique and set(chk["id"]) == set(ss["id"])
s1 = pd.read_csv(ROOT / "out/merge/queue/1_all_eq.csv").set_index("id")["watched"].reindex(IDS).to_numpy()
tsa = pd.read_csv(ROOT / "out/timescreen/blends/TS_A_drift_robust_22.csv").set_index("id")["watched"].reindex(IDS).to_numpy()
r = dict(file=str(f.relative_to(ROOT)), sha256=hashlib.sha256(f.read_bytes()).hexdigest(), legs=legs, families=rep,
         v2_fitwindow_twins=A(yv, pv), h1=A(yv[:H], pv[:H]), h2=A(yv[H:], pv[H:]), sp_vs_1_all_eq=float(spearmanr(pt, s1)[0]),
         sp_vs_TS_A=float(spearmanr(pt, tsa)[0]), range=[float(pt.min()), float(pt.max())], mean=float(pt.mean()))
json.dump(r, open(ROOT / f"work/timescreen/results/TS_A_full_{len(legs)}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in r.items() if k not in ("legs", "families")}, indent=1))

# Variant: + N1b arm A / B as separate legs (LOG 19:55: +0.000025 on V2 next to TS_A), using the tabr session's FULL csvs.
for arm, vp in (("A", "A_past_va"), ("B", "B_pastH_va")):
    tp = ROOT / f"out/timescreen/n1b/FULL_{arm}_n1b.csv"
    if tp.exists():
        V[f"n1b{arm}"] = np.load(ROOT / f"out/timescreen/n1b/{vp}.npy").astype(np.float64)
        d = pd.read_csv(tp); assert len(d) == len(IDS) and d["id"].is_unique
        TF[f"n1b{arm}"] = d.set_index("id")["watched"].reindex(IDS).to_numpy(); assert np.isfinite(TF[f"n1b{arm}"]).all()
extra = [l for l in ("n1bA", "n1bB") if l in TF]
if extra:
    l2 = legs + extra; pv2, pt2 = eqb(l2, V), eqb(l2, TF)
    assert np.isfinite(pt2).all() and (pt2 > 0).all() and (pt2 < 1).all()
    f2 = ROOT / f"out/timescreen/blends/TS_A_full_{len(l2)}_n1b{''.join(e[-1] for e in extra)}.csv"
    pd.DataFrame({"id": IDS, "watched": pt2}).to_csv(f2, index=False)
    r2 = dict(file=str(f2.relative_to(ROOT)), sha256=hashlib.sha256(f2.read_bytes()).hexdigest(), legs=l2, v2=A(yv, pv2),
              h1=A(yv[:H], pv2[:H]), h2=A(yv[H:], pv2[H:]), sp_vs_TS_A_full=float(spearmanr(pt2, pt)[0]))
    json.dump(r2, open(ROOT / f"work/timescreen/results/TS_A_full_{len(l2)}_n1b.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in r2.items() if k != "legs"}, indent=1))
