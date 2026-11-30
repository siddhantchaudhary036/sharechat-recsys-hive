"""fw-others EDA (23:45): why does feature_weights help, and on which legs should it?
(a) feature54 / latent_30_46 profile on V2, (b) substitutes (Spearman vs all 630 cols), (c) measured XGBoost weighted
column-sampling inclusion (synthetic: 1 informative col among 630, depth-1 trees -> root share = inclusion prob),
(d) per-leg usage of the two columns in saved full boosters (trees using the col / its expected inclusion)."""
import json, glob, re, numpy as np, xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score as A
keep = json.load(open("out/timescreen/upload/keep630_of767.json")); names = json.load(open("out/fe_hunt/full/names.json"))
X = np.load("out/fe_hunt/full/X_train.npy", mmap_mode="r"); y = np.load("out/sid/y.npy"); S, MID = 1_150_000, 1_343_819
R = {}
# (a) profile
for nm, pos in (("feature54", 15), ("latent_30_46", 530)):
    c = np.asarray(X[:, keep[pos]], dtype=np.float64); v = c[S:]; yv = y[S:]; f = np.nan_to_num(v, nan=np.nanmedian(v))
    a = lambda yy, xx: max(A(yy, xx), 1 - A(yy, xx)); h = MID - S
    R[nm] = dict(nan=float(np.isnan(c).mean()), nunique=int(len(np.unique(c[~np.isnan(c)]))), auc_v2=a(yv, f), auc_h1=a(yv[:h], f[:h]), auc_h2=a(yv[h:], f[h:]),
                 mean_fit=float(np.nanmean(c[:S])), mean_v2=float(np.nanmean(v)))
    print(nm, R[nm], flush=True)
# (b) substitutes on a 120k-row V2 sample
rng = np.random.default_rng(0); idx = np.sort(rng.choice(np.arange(S, len(y)), 120_000, replace=False))
Z = np.asarray(X[idx][:, keep], dtype=np.float32)
rk = np.apply_along_axis(lambda c: np.argsort(np.argsort(np.nan_to_num(c, nan=-1e9))), 0, Z).astype(np.float32)
rk -= rk.mean(0); rk /= (rk.std(0) + 1e-9); Cm = rk.T @ rk / len(rk)
for nm, pos in (("feature54", 15), ("latent_30_46", 530)):
    o = np.argsort(-np.abs(Cm[pos])); top = [(names[keep[j]], int(j), round(float(Cm[pos, j]), 3)) for j in o[1:7]]
    R[nm]["substitutes"] = top; print(nm, "substitutes", top, flush=True)
R["corr_54_530"] = float(Cm[15, 530]); print("spearman feature54 vs latent_30_46", R["corr_54_530"])
# (c) measured inclusion under weighted column sampling (xgboost %s, CPU hist)
n, m = 630, 4000; Xs = rng.normal(size=(m, n)).astype(np.float32); ys = (Xs[:, 0] + .3 * rng.normal(size=m) > 0).astype(np.float32)
inc = {}
for c in (.5, .6, .7):
    for w in (1, 1.5, 2, 3):
        d = xgb.DMatrix(Xs, label=ys); wt = np.ones(n, np.float32); wt[0] = w; d.set_info(feature_weights=wt)
        b = xgb.train(dict(tree_method="hist", max_depth=1, eta=1e-4, colsample_bytree=c, seed=1, objective="binary:logistic"), d, 1500)
        roots = [int(re.match(r"0:\[f(\d+)<", t).group(1)) for t in b.get_dump()]; p = float(np.mean([r == 0 for r in roots]))
        inc[f"c{c}_w{w}"] = dict(measured=round(p, 3), formula=round(1 - (1 - c) ** w, 3)); print("inclusion", c, w, inc[f"c{c}_w{w}"], flush=True)
R["inclusion"] = inc; R["xgb_version"] = xgb.__version__
# (d) per-leg usage in saved boosters
core = [i for i, j in enumerate(keep) if j < 685]; legs = {}
for fam, cols, cs, npt in (("bagcs", None, .6, 1), ("negds", None, .7, 1), ("driftall", None, .7, 1), ("dart", None, .7, 1), ("stablecore", core, .5, 3)):
    p54 = 15; p530 = 530 if cols is None else core.index(530) if 530 in core else None
    n_t = 0; u54 = u530 = r54 = r530 = 0
    for pth in sorted(glob.glob(f"out/timescreen/full/FULL_{fam}_s*_model.json")):
        b = xgb.Booster(); b.load_model(pth)
        for t in b.get_dump():
            n_t += 1; s = set(re.findall(r"\[f(\d+)<", t)); root = re.match(r"0:\[f(\d+)<", t)
            u54 += str(p54) in s; u530 += p530 is not None and str(p530) in s
            if root: r54 += root.group(1) == str(p54); r530 += p530 is not None and root.group(1) == str(p530)
    legs[fam] = dict(colsample=cs, num_parallel_tree=npt, trees=n_t, use54=round(u54 / n_t, 3), use54_given_avail=round(u54 / n_t / cs, 3),
                     use530=round(u530 / n_t, 3), use530_given_avail=round(u530 / n_t / cs, 3), root54=round(r54 / n_t, 3), root530=round(r530 / n_t, 3),
                     per_round_inclusion54=round(1 - (1 - cs) ** npt, 3))
    print(fam, legs[fam], flush=True)
R["legs"] = legs
json.dump(R, open("work/fwcore/fw_eda.json", "w"), indent=1)
