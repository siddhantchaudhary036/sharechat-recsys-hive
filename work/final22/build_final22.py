"""FINAL 22-leg file (Siddhant ~22:25: "22-model (drop 3, +fw54)"). NOT submitted - Siddhant submits.
= TS_A_full_24_n1bAB legs minus Arsen's 3 XGB legs (corrected_d5, corrected_d8, d3_101_bag) plus n2 fw54 XGB
(sid 1771ead8 + feature_weights 3x on feature54). Plain equal probability mean (rule of 20:14).
Every test leg is a full fit. Self-check: the same loaders rebuild the 24-leg file and must match timescreen's
out/timescreen/blends/TS_A_full_24_n1bAB.csv (sha 4c81063c7e4d) to < 1e-6.
  python work/final22/build_final22.py
"""
import contextlib, glob, hashlib, io, json, runpy, sys
PLUS = "--plus-afw54" in sys.argv   # FINAL23 = FINAL22 + A_fw54 (N1b A cols + feature_weights 3x feature54)
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score as A

ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "out/final22"; OUT.mkdir(parents=True, exist_ok=True)
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(str(ROOT / "work/timescreen/blends.py"))
V, T, yv, C, IDS, H = g["V"], g["T"], g["yv"], g["C"], g["IDS"], g["H"]
N = 1_037_090

# drift-robust XGB families: exact full-refit members, each checked against its own chow result record
EXPECT = {"stablecore": {f"stablecore_s{s}": round(i * 1.2) for s, i in {30: 592, 31: 517, 32: 471, 33: 498, 34: 615, 35: 564}.items()},
          "drift_pruned": {f"driftall_s{s}": round(i * 1.2) for s, i in ((0, 352), (1, 260), (2, 273))},
          "bagcs": {f"bagcs_s{s}": round(i * 1.2) for s, i in ((10, 333), (11, 337), (12, 311), (13, 409), (14, 369))},
          "negds": {f"negds_s{s}": round(i * 1.2) for s, i in ((20, 278), (21, 280), (22, 320), (23, 355), (24, 272))},
          "dart": {"dart_s40h": 720}}
TF = dict(T)
for fam, mem in EXPECT.items():
    arrs = []
    for tag, rounds in mem.items():
        res = json.load(open(ROOT / f"out/timescreen/full/FULL_{tag}_result.json"))
        assert res.get("full") is True and res["rounds"] == rounds, (tag, res)
        assert res["nfit"] == 1_537_638 or (fam == "negds" and 76_553 < res["nfit"] < 1_537_638), (tag, res["nfit"])
        a = np.load(ROOT / f"out/timescreen/full/FULL_{tag}_test.npy").astype(np.float64)
        assert a.shape == (N,) and np.isfinite(a).all() and abs(a.mean() - res["test_mean"]) < 1e-6, tag
        arrs.append(a)
    TF[fam] = np.mean(arrs, 0); print(f"{fam:13s} {len(arrs)} full refits OK")

def csv_leg(path, sha12):
    f = ROOT / path; h = hashlib.sha256(f.read_bytes()).hexdigest()
    assert h.startswith(sha12), (path, h[:12])
    d = pd.read_csv(f); assert len(d) == N and d["id"].is_unique
    x = d.set_index("id")["watched"].reindex(IDS).to_numpy(np.float64); assert np.isfinite(x).all() and (x >= 0).all() and (x <= 1).all()
    return x

TF["n1bA"] = csv_leg("out/merge/test/n1b_A.csv", "be439b2e0a71"); V["n1bA"] = np.load(ROOT / "out/timescreen/n1b/A_past_va.npy").astype(np.float64)
TF["n1bB"] = csv_leg("out/merge/test/n1b_B.csv", "c252ccb8e885"); V["n1bB"] = np.load(ROOT / "out/timescreen/n1b/B_pastH_va.npy").astype(np.float64)
TF["fw54"] = csv_leg("out/merge/test/n2_fw54.csv", "f7889f352f42")
V["fw54"] = np.mean([np.load(ROOT / f"out/tabr/n2/V2/fw54_s{s}_va.npy").astype(np.float64) for s in (0, 1)], 0)

legs24 = C["B6_swap_ourxgb_for_new"] + ["n1bA", "n1bB"]; assert len(legs24) == 24 and "dart" in legs24
DROP = ["corrected_d5", "corrected_d8", "d3_101_bag"]
legs22 = [l for l in legs24 if l not in DROP] + ["fw54"]; assert len(legs22) == 22
if PLUS:
    TF["A_fw54"] = csv_leg("out/merge/test/n2_A_fw54.csv", "6932b3daf438")
    V["A_fw54"] = np.mean([np.load(ROOT / f"out/tabr/n2/V2/A_fw54_s{s}_va.npy").astype(np.float64) for s in (0, 1, 2)], 0)
    legs22 = legs22 + ["A_fw54"]; assert len(legs22) == 23
SWAPB = "--swap-bfw54" in sys.argv   # B_fw54 (N1b B cols + fw 3x feature54) replaces n1bB (V2 +0.000006, LOG 22:49)
if SWAPB:
    TF["B_fw54"] = csv_leg("out/merge/test/n2_B_fw54.csv", "cc8b8c58811f")
    V["B_fw54"] = np.mean([np.load(ROOT / f"out/tabr/n2/V2/B_fw54_s{s}_va.npy").astype(np.float64) for s in (0, 1, 2)], 0)
    legs22 = [l if l != "n1bB" else "B_fw54" for l in legs22]
SWAPBAG = "--swap-fwbag" in sys.argv   # fw-others 23:20: bagcs + feature_weights {feature54 1.5, latent_30_46 1.5} replaces bagcs
if SWAPBAG:
    arrs = []
    for sd, rounds in zip(range(10, 15), (482, 352, 481, 431, 418)):
        res = json.load(open(ROOT / f"out/fwbag/full/FULL_fwbag15x530_s{sd}_result.json"))
        assert res.get("full") is True and res["rounds"] == rounds and res["nfit"] == 1_537_638 and res["fw"] == {"15": 1.5, "530": 1.5}, (sd, res)
        a_ = np.load(ROOT / f"out/fwbag/full/FULL_fwbag15x530_s{sd}_test.npy").astype(np.float64)
        assert a_.shape == (N,) and np.isfinite(a_).all() and abs(a_.mean() - res["test_mean"]) < 1e-6, sd
        arrs.append(a_)
    TF["fwbag"] = np.mean(arrs, 0)
    V["fwbag"] = np.mean([np.load(ROOT / f"out/fwbag/fwbag15x530_s{sd}_v2.npy").astype(np.float64) for sd in range(10, 15)], 0)
    legs22 = [l if l != "bagcs" else "fwbag" for l in legs22]
TRI = "--plus-tri1" in sys.argv or "--plus-tri3" in sys.argv   # 23:25: 3 XGBs each weighting a different top column 2x
if TRI:
    tri = []
    for t, sd in (("tri530", 10), ("tri15", 11), ("tri541", 12)):
        res = json.load(open(ROOT / f"out/fwcore/tri/FULL_{t}_s{sd}_result.json"))
        assert res.get("full") is True and res["rounds"] == 420 and res["nfit"] == 1_537_638, (t, res)
        a_ = np.load(ROOT / f"out/fwcore/tri/FULL_{t}_s{sd}_test.npy").astype(np.float64)
        assert a_.shape == (N,) and np.isfinite(a_).all() and abs(a_.mean() - res["test_mean"]) < 1e-6, t
        TF[t] = a_; V[t] = np.load(ROOT / f"out/fwcore/tri/{t}_s{sd}_v2.npy").astype(np.float64); tri.append(t)
    if "--plus-tri1" in sys.argv:
        TF["tri"] = np.mean([TF[t] for t in tri], 0); V["tri"] = np.mean([V[t] for t in tri], 0); legs22 = legs22 + ["tri"]
    else: legs22 = legs22 + tri
mean = lambda ls, P: sum(P[l] for l in ls) / len(ls)

# self-check against timescreen's verified 24-leg file
t24 = pd.read_csv(ROOT / "out/timescreen/blends/TS_A_full_24_n1bAB.csv").set_index("id")["watched"].reindex(IDS).to_numpy()
diff = np.abs(mean(legs24, TF) - t24).max(); print(f"rebuild of the 24-leg file: max |diff| {diff:.2e}"); assert diff < 1e-6

pv, pt = mean(legs22, V), mean(legs22, TF); pv24 = mean(legs24, V)
ss = pd.read_csv(ROOT / "data/sharechat/sample_submission.csv")
assert len(pt) == len(ss) == N and np.isfinite(pt).all() and (pt > 0).all() and (pt < 1).all()
f = OUT / ((f"FINAL{len(legs22)}_tri{1 if '--plus-tri1' in sys.argv else 3}.csv" if TRI else "FINAL23c_bfw54_fwbag.csv" if SWAPBAG else "FINAL23b_bfw54.csv" if SWAPB else "FINAL23_drop3arsenxgb_fw54_afw54.csv") if PLUS else "FINAL22_drop3arsenxgb_fw54.csv"); pd.DataFrame({"id": IDS, "watched": pt}).to_csv(f, index=False)
chk = pd.read_csv(f); assert list(chk.columns) == ["id", "watched"] and chk["id"].is_unique and set(chk["id"]) == set(ss["id"])
s1 = pd.read_csv(ROOT / "out/merge/queue/1_all_eq.csv").set_index("id")["watched"].reindex(IDS).to_numpy()
blocks = np.array_split(np.arange(len(yv)), 8)
r = dict(file=str(f.relative_to(ROOT)), sha256=hashlib.sha256(f.read_bytes()).hexdigest(), legs=legs22, dropped=DROP, added=["fw54"],
         v2=A(yv, pv), h1=A(yv[:H], pv[:H]), h2=A(yv[H:], pv[H:]), d_vs_24=A(yv, pv) - A(yv, pv24),
         blocks_up_vs_24=int(sum(A(yv[b], pv[b]) > A(yv[b], pv24[b]) for b in blocks)),
         sp_vs_1_all_eq=float(spearmanr(pt, s1)[0]), sp_vs_24=float(spearmanr(pt, t24)[0]),
         range=[float(pt.min()), float(pt.max())], mean=float(pt.mean()), rebuild24_maxdiff=float(diff))
f22 = OUT / "FINAL22_drop3arsenxgb_fw54.csv"
if PLUS and f22.exists():
    p22 = pd.read_csv(f22).set_index("id")["watched"].reindex(IDS).to_numpy(); r["sp_vs_final22"] = float(spearmanr(pt, p22)[0])
    v22 = mean([l for l in legs22 if l != "A_fw54"], V); r["d_vs_final22"] = A(yv, pv) - A(yv, v22)
    r["blocks_up_vs_final22"] = int(sum(A(yv[b], pv[b]) > A(yv[b], v22[b]) for b in blocks))
f23 = OUT / "FINAL23_drop3arsenxgb_fw54_afw54.csv"
if SWAPB:
    v23 = mean([l if l != "B_fw54" else "n1bB" for l in legs22], V); r["d_vs_final23"] = A(yv, pv) - A(yv, v23)
    r["dh1_vs_final23"] = A(yv[:H], pv[:H]) - A(yv[:H], v23[:H]); r["dh2_vs_final23"] = A(yv[H:], pv[H:]) - A(yv[H:], v23[H:])
    r["blocks_up_vs_final23"] = int(sum(A(yv[b], pv[b]) > A(yv[b], v23[b]) for b in blocks))
if SWAPBAG:
    vb = mean([l if l != "fwbag" else "bagcs" for l in legs22], V); r["d_vs_final23b"] = A(yv, pv) - A(yv, vb)
    r["dh1_vs_final23b"] = A(yv[:H], pv[:H]) - A(yv[:H], vb[:H]); r["dh2_vs_final23b"] = A(yv[H:], pv[H:]) - A(yv[H:], vb[H:])
    r["blocks_up_vs_final23b"] = int(sum(A(yv[b], pv[b]) > A(yv[b], vb[b]) for b in blocks))
if TRI:
    vb = mean([l for l in legs22 if l not in ("tri", "tri530", "tri15", "tri541")], V); r["d_vs_final23c"] = A(yv, pv) - A(yv, vb)
    r["dh1_vs_final23c"] = A(yv[:H], pv[:H]) - A(yv[:H], vb[:H]); r["dh2_vs_final23c"] = A(yv[H:], pv[H:]) - A(yv[H:], vb[H:])
    r["blocks_up_vs_final23c"] = int(sum(A(yv[b], pv[b]) > A(yv[b], vb[b]) for b in blocks))
json.dump(r, open(ROOT / (("work/final22/final_tri.json" if TRI else "work/final22/final23c.json" if SWAPBAG else "work/final22/final23b.json" if SWAPB else "work/final22/final23.json") if PLUS else "work/final22/final22.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in r.items() if k != "legs"}, indent=1))
