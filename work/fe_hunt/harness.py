"""Cheap CPU XGB harness for feature hunting (Siddhant 2026-11-25: find the missing feature idea, test on CPU).

Contract: V2 fold. Fit = a fixed random 450k-row sample of train rows [0, 1,150,000); valid = ALL V2 rows
[1,150,000, 1,537,638). Score = sklearn AUC on all V2 rows, plus first half (h1) and second half (h2).
Base (= champion c6e2cc71 base, 685 cols) = sid cache numerics (584) + 49 user x video cross dots
+ 49 latent sums dot(u_a,v_b)+f(a+7)+f(b+7) + 3 ages. Arms add columns from feats.py; everything is row-local
or a fit-window-only statistic. Same rows, same seed, same params for every arm -> paired comparisons.

  python work/fe_hunt/harness.py build                 # cache base matrices to out/fe_hunt/
  python work/fe_hunt/harness.py run <arm> [seed]      # base + arm (arm 'base' = nothing added)
"""
import json, sys, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]; O = ROOT / "out/sid"; C = ROOT / "out/fe_hunt"; C.mkdir(parents=True, exist_ok=True)
RES = ROOT / "work/fe_hunt/results/runs.jsonl"
S, N, MID, NFIT = 1_150_000, 1_537_638, 1_343_819, 450_000
ART = json.load(open(O / "eda_artifacts.json")); NUM = ART["NUM_COLS"]; STR = ART["STR_COLS"]; COL = {c: j for j, c in enumerate(NUM)}
DROP_STR = {"feature2", "feature4", "feature5", "feature15", "feature18", "feature23", "feature24"}  # user/date/const + item/author IDs (as Arsen)


def rows():
    fit = np.sort(np.random.default_rng(0).choice(S, NFIT, replace=False))
    return fit, np.arange(S, N)


def raw(idx):
    """Raw cache slices for given row ids: num (n,584) float32, codes (n,23), emb (n,448), tms (n,)"""
    return (np.asarray(np.load(O / "tr_num.npy", mmap_mode="r")[idx]), np.asarray(np.load(O / "tr_codes.npy", mmap_mode="r")[idx]),
            np.asarray(np.load(O / "tr_emb.npy", mmap_mode="r")[idx]), np.load(O / "tr_tms.npy")[idx])


def base_block(num, codes, emb, tms):
    cols, names = [num], list(NUM)
    # no string codes: the real champion base (685 cols) has none; ordinal ID codes made the harness overfit at ~80 trees
    E = emb.reshape(len(emb), 14, 32); dots, lat, nm1, nm2 = [], [], [], []
    for a in range(7):
        for b in range(7, 14):
            d = np.einsum("ij,ij->i", E[:, a], E[:, b]); dots.append(d)
            lat.append(d + num[:, COL[f"feature{33 + a}"]] + num[:, COL[f"feature{47 + b - 7}"]])
            nm1.append(f"dot_{26 + a}_{33 + b}"); nm2.append(f"latent_{26 + a}_{33 + b}")
    cols += [np.column_stack(dots), np.column_stack(lat)]; names += nm1 + nm2
    now = tms.astype(np.float64) / 1000.0; ages = []
    for i in (57, 58, 59):
        r = num[:, COL[f"feature{i}"]].astype(np.float64); ep = np.where(r > 1e11, r / 1000.0, r); ages.append((now - ep) / 86400)
    cols.append(np.column_stack(ages)); names += ["age57", "age58", "age59"]
    return np.column_stack(cols).astype(np.float32), names


def build():
    fit, val = rows()
    for tag, idx in (("fit", fit), ("val", val)):
        t0 = time.time(); X, names = base_block(*raw(idx)); np.save(C / f"base_{tag}.npy", X)
        print(tag, X.shape, f"{time.time() - t0:.0f}s", flush=True)
    y = np.load(O / "y.npy"); np.save(C / "y_fit.npy", y[fit]); np.save(C / "y_val.npy", y[val])
    (C / "base_names.json").write_text(json.dumps(names))


CHAMP = ROOT / "work/fe_hunt/results/champion.json"     # list of accepted arms (greedy, any positive V2 gain)


def arm_cols(a, feats):
    """Feature columns of one arm, cached to out/fe_hunt/arm_<a>_{fit,val}.npy (arm code is never edited after caching:
    a changed recipe gets a new arm name)."""
    pf, pv, pn = C / f"arm_{a}_fit.npy", C / f"arm_{a}_val.npy", C / f"arm_{a}_names.json"
    if pn.exists():
        d = json.loads(pn.read_text())
        return (np.load(pf), np.load(pv), d["names"], d["drop"]) if d["names"] else (None, None, [], d["drop"])
    F, V, nm, dr = feats.make(a)
    if nm: np.save(pf, F.astype(np.float32)); np.save(pv, V.astype(np.float32))
    pn.write_text(json.dumps(dict(names=nm, drop=dr)))
    return (F.astype(np.float32), V.astype(np.float32), nm, dr) if nm else (None, None, [], dr)


PARAMS = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", max_depth=6, eta=0.1, subsample=0.85,
              colsample_bytree=0.7, reg_lambda=10, min_child_weight=20, max_bin=128, nthread=8)   # champion c6e2cc71 except eta/forest/bins


def run(arm, seed=0):
    import xgboost as xgb, feats
    Xf, Xv = np.load(C / "base_fit.npy"), np.load(C / "base_val.npy"); names = json.loads((C / "base_names.json").read_text())
    yf, yv = np.load(C / "y_fit.npy"), np.load(C / "y_val.npy")
    champ = json.loads(CHAMP.read_text()) if CHAMP.exists() else []
    drop, add_n = [], []
    for a in champ + ([] if arm == "base" else arm.split("+")):
        af, av, an, dr = arm_cols(a, feats); drop += dr
        if an:
            Xf = np.hstack([Xf, af]); Xv = np.hstack([Xv, av]); names += an
            if a not in champ: add_n += an
    if drop:
        k = [j for j, n in enumerate(names) if n not in set(drop)]; Xf, Xv = Xf[:, k], Xv[:, k]; names = [names[j] for j in k]
    t0 = time.time()
    df = xgb.DMatrix(Xf, label=yf, missing=np.nan); dv = xgb.DMatrix(Xv, label=yv, missing=np.nan)
    b = xgb.train({**PARAMS, "seed": seed}, df, 3000, evals=[(dv, "v")], early_stopping_rounds=60, verbose_eval=False)
    p = b.predict(dv, iteration_range=(0, b.best_iteration + 1)); h = MID - S
    r = dict(arm=arm, seed=seed, auc=roc_auc_score(yv, p), h1=roc_auc_score(yv[:h], p[:h]), h2=roc_auc_score(yv[h:], p[h:]),
             iters=b.best_iteration + 1, ncol=Xf.shape[1], minutes=round((time.time() - t0) / 60, 1), at=time.strftime("%H:%M"))
    gain = b.get_score(importance_type="total_gain"); tot = sum(gain.values())
    new = set(add_n); r["champ"] = champ
    r["new_gain_share"] = round(sum(v for k, v in gain.items() if names[int(k[1:])] in new) / tot, 4) if new else 0.0
    if new:   # per-new-feature gain share, for pruning/deepening
        r["top_new"] = sorted(((names[int(k[1:])], round(v / tot, 4)) for k, v in gain.items() if names[int(k[1:])] in new),
                              key=lambda t: -t[1])[:15]
    with open(RES, "a") as f: f.write(json.dumps(r) + "\n")
    np.save(C / f"pred_{arm}_s{seed}.npy", p.astype(np.float32))
    print(json.dumps(r), flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    if sys.argv[1] == "build": build()
    else: run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
