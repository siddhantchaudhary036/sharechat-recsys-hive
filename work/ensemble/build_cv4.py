"""Build a test file from a sweep_cv4.json method (weights = mean of the 4 fold-fit weight vectors, already shrunk).
Every leg must have a FULL-refit test pred (P0 / P1 pools only). Checks: FINAL23c equal mean rebuilt to < 1e-6, ids,
rows, range. NOT submitted.
  python work/ensemble/build_cv4.py "<key from sweep_cv4.json>" <out name>
"""
import hashlib, json, sys, types
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / "out/ensemble"; N = 1_037_090
key, name = sys.argv[1], sys.argv[2]
meth = json.load(open(ROOT / "work/ensemble/sweep_cv4.json"))["methods"][key]; WT = meth["w_mean"]
logit = "| logit" in key
src = (ROOT / "work/merge/everything.py").read_text().split("# ---- \"everything\" ensembles")[0]
E = types.ModuleType("ev"); E.__file__ = str(ROOT / "work/merge/everything.py"); exec(compile(src, "everything.py", "exec"), E.__dict__)
IDS = E.IDS; T = {}
def csv_leg(path, sha12):
    f = ROOT / path; assert hashlib.sha256(f.read_bytes()).hexdigest().startswith(sha12), path
    d = pd.read_csv(f); assert len(d) == N and d["id"].is_unique
    return d.set_index("id")["watched"].reindex(IDS).to_numpy(np.float64)
def full_family(prefix, tags_rounds, fw=None):
    arrs = []
    for tag, rounds in tags_rounds:
        res = json.load(open(ROOT / f"{prefix}FULL_{tag}_result.json"))
        assert res.get("full") is True and res["rounds"] == rounds, (tag, res.get("rounds"))
        a = np.load(ROOT / f"{prefix}FULL_{tag}_test.npy").astype(np.float64)
        assert a.shape == (N,) and np.isfinite(a).all() and abs(a.mean() - res["test_mean"]) < 1e-6, tag; arrs.append(a)
    return np.mean(arrs, 0)
def bag(b, ver):
    ts = [E.load_test(b).astype(np.float64)]
    for s in (202, 303):
        vp = ROOT / f"out/arsen_{ver}_seeds/{b}/predictions/{b}_s{s}_valid.npy"; tp = vp.with_name(f"{b}_s{s}_test.npy")
        if vp.exists() and tp.exists(): ts.append(np.load(tp).astype(np.float64))
    return np.mean(ts, 0)
R12 = lambda d: [(t, round(i * 1.2)) for t, i in d]
L = {
 "cb": lambda: E.load_test("cb"), "nn": lambda: E.load_test("nn"), "tf": lambda: E.load_test("tf"), "xgb": lambda: E.load_test("xgb"),
 "dcn": lambda: E.load_test("dcn"), "lgb31ord": lambda: E.load_test("lgb31ord"), "realmlp": lambda: E.load_test("realmlp"),
 **{m: (lambda m=m: E.load_test(m)) for m in ("tabm_ple", "tabm_ple32", "tabm_rawple", "tabm_raw42", "tabm_raw48", "corrected_d5", "corrected_d8")},
 "mini101_bag": lambda: bag("mini101", "v2"), "miniraw101_bag": lambda: bag("miniraw101", "v2"), "minitop250_bag": lambda: bag("minitop250", "v2"),
 "d3_101_bag": lambda: bag("d3_101", "v2"), "corrected_cat_bag": lambda: bag("corrected_cat", "v1"),
 "stablecore": lambda: full_family("out/timescreen/full/", R12([(f"stablecore_s{s}", i) for s, i in {30: 592, 31: 517, 32: 471, 33: 498, 34: 615, 35: 564}.items()])),
 "drift_pruned": lambda: full_family("out/timescreen/full/", R12([(f"driftall_s{s}", i) for s, i in ((0, 352), (1, 260), (2, 273))])),
 "bagcs": lambda: full_family("out/timescreen/full/", R12([(f"bagcs_s{s}", i) for s, i in ((10, 333), (11, 337), (12, 311), (13, 409), (14, 369))])),
 "negds": lambda: full_family("out/timescreen/full/", R12([(f"negds_s{s}", i) for s, i in ((20, 278), (21, 280), (22, 320), (23, 355), (24, 272))])),
 "dart": lambda: full_family("out/timescreen/full/", [("dart_s40h", 720)]),
 "fwbag": lambda: full_family("out/fwbag/full/", list(zip([f"fwbag15x530_s{s}" for s in range(10, 15)], (482, 352, 481, 431, 418)))),
 "fwbag2x530": lambda: full_family("out/fwbag/full/", list(zip([f"fwbag2x530_s{s}" for s in range(10, 15)], (425, 406, 481, 389, 475)))),
 "n1bA": lambda: csv_leg("out/merge/test/n1b_A.csv", "be439b2e0a71"), "n1bB": lambda: csv_leg("out/merge/test/n1b_B.csv", "c252ccb8e885"),
 "fw54": lambda: csv_leg("out/merge/test/n2_fw54.csv", "f7889f352f42"), "A_fw54": lambda: csv_leg("out/merge/test/n2_A_fw54.csv", "6932b3daf438"),
 "B_fw54": lambda: csv_leg("out/merge/test/n2_B_fw54.csv", "cc8b8c58811f"), "n1": lambda: csv_leg("out/registry/n1_xgb/full/n1.csv", "49b25749180c"),
}
rec = json.load(open(ROOT / "work/final22/final23c.json")); P0 = rec["legs"]
need = sorted(set(WT) | set(P0)); missing = [l for l in need if l not in L]; assert not missing, f"no full refit loader: {missing}"
for l in need:
    T[l] = np.asarray(L[l](), np.float64); assert T[l].shape == (N,) and np.isfinite(T[l]).all() and (T[l] >= 0).all() and (T[l] <= 1).all(), l
f23c = pd.read_csv(ROOT / rec["file"].replace("\\", "/")).set_index("id")["watched"].reindex(IDS).to_numpy()
diff = np.abs(np.mean([T[l] for l in P0], 0) - f23c).max(); print(f"FINAL23c rebuild max |diff| {diff:.2e}"); assert diff < 1e-6
legs = list(WT); w = np.array([WT[l] for l in legs]); w = w / w.sum()
if logit:
    lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
    pt = 1 / (1 + np.exp(-sum(wi * lg(T[l]) for l, wi in zip(legs, w))))
else:
    pt = sum(wi * T[l] for l, wi in zip(legs, w))
assert np.isfinite(pt).all() and (pt > 0).all() and (pt < 1).all()
f = OUT / f"{name}.csv"; pd.DataFrame({"id": IDS, "watched": pt}).to_csv(f, index=False)
chk = pd.read_csv(f); ss = pd.read_csv(ROOT / "data/sharechat/sample_submission.csv")
assert list(chk.columns) == ["id", "watched"] and chk["id"].is_unique and len(chk) == N and set(chk["id"]) == set(ss["id"])
r = dict(key=key, file=str(f.relative_to(ROOT)), sha256=hashlib.sha256(f.read_bytes()).hexdigest(), weights=dict(zip(legs, map(float, w))),
         cv4_mean_d=meth["mean_d"], cv4_fold_d=meth["fold_d"], sp_vs_final23c=float(spearmanr(pt, f23c)[0]),
         range=[float(pt.min()), float(pt.max())], mean=float(pt.mean()), rebuild_maxdiff=float(diff))
(ROOT / f"work/ensemble/{name}.json").write_text(json.dumps(r, indent=1))
print(json.dumps({k: v for k, v in r.items() if k != "weights"}, indent=1))
