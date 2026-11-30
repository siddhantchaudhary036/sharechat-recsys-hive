"""Counter stress test (Siddhant 2026-11-25): are the popularity counters feature255-286 a mechanism for the CV->public gap?

Observation that prompted it: feature279 median ~5.1M on the first test night vs ~400k on most train nights.
Test: take the SAVED V2 XGB booster (sid XGB 6c981dcf, out/realmlp/xgb/6c981dcf__V2_s0.ubj, 685 cols, fit [0,1.15M)),
perturb feature255-286 on the V2 valid rows [1.15M, N), rebuild engineered columns, re-predict, compare AUC.
Engineered columns of this booster (hour, emb-null flags, 49 emb_cross dots, 49 latent sums) do not read 255-286,
so the rebuild is the identity for them (asserted below by name).
Also: test-side sensitivity (how much test preds move when the counters are put on the train scale), and a drift
scan over all 584 numerics (test first night vs hour-matched train nights), weighted by booster gain.

  python work/fe_hunt/counter_stress.py      # ~10 min CPU, writes work/fe_hunt/results/counter_stress.json
"""
import json, time
from pathlib import Path
import numpy as np, xgboost as xgb
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]; O = ROOT / "out/sid"
S, N, MID = 1_150_000, 1_537_638, 1_343_819
OUT = ROOT / "work/fe_hunt/results/counter_stress.json"
CTR = [f"feature{i}" for i in range(255, 287)]
R = {}


def main():
    t0 = time.time()
    b = xgb.Booster(); b.load_model(str(ROOT / "out/realmlp/xgb/6c981dcf__V2_s0.ubj")); b.set_param({"nthread": 8})
    names = b.feature_names; assert len(names) == 685
    meta = json.loads((ROOT / "out/realmlp/v2/meta.json").read_text())["num_names"]; assert meta[:685] == names
    ci = [names.index(c) for c in CTR]
    eng = [n for n in names if not n.startswith("feature")]          # hour, emb nulls, dot_*, latent_*
    assert all(not any(c in n for c in CTR) for n in eng), "an engineered column reads a counter"
    X = np.asarray(np.load(ROOT / "out/realmlp/v2/X.npy", mmap_mode="r")[S:N, :685])
    y = np.load(O / "y.npy")[S:N]; h = MID - S
    gain = dict(json.loads((ROOT / "out/realmlp/xgb/gain_V2.json").read_text())["gain"]); tot = sum(gain.values())
    R["booster"] = dict(file="out/realmlp/xgb/6c981dcf__V2_s0.ubj", rounds=b.num_boosted_rounds(), ncol=685,
                        counter_gain_share=round(sum(gain.get(c, 0) for c in CTR) / tot, 5))

    def pred(Xm):
        return b.predict(xgb.DMatrix(Xm, missing=np.nan, feature_names=names))

    def score(tag, Xm, note=""):
        p = pred(Xm); r = dict(auc=roc_auc_score(y, p), h1=roc_auc_score(y[:h], p[:h]), h2=roc_auc_score(y[h:], p[h:]),
                               mean_p=float(p.mean()), note=note)
        if "base" in R.get("v2", {}):
            p0 = R["_p0"]; r["d_auc"] = r["auc"] - R["v2"]["base"]["auc"]
            r["spearman_vs_base"] = float(spearmanr(p0, p).correlation)
            lg = lambda q: np.log(q / (1 - q)); r["mean_abs_dlogit"] = float(np.abs(lg(p) - lg(p0)).mean())
        else:
            R["_p0"] = p
        R.setdefault("v2", {})[tag] = r
        print(tag, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}, f"{time.time() - t0:.0f}s", flush=True)

    score("base", X)
    rng = np.random.default_rng(0)
    for tag, f, rows, note in [
        ("x12_all", 12, None, "requested: all 32 counters x12 on every V2 row"),
        ("x12_13pct", 12, rng.random(len(X)) < 0.13, "x12 on a random 13% of V2 rows (test share at the 5M level)"),
        ("x3_all", 3, None, "milder shift"),
        ("div12_all", 1 / 12, None, "shift down (400k->33k level)"),
        ("x100_all", 100, None, "far beyond anything in train"),
    ]:
        Xm = X.copy(); r_ = slice(None) if rows is None else rows
        Xm[np.ix_(np.arange(len(X))[r_], ci)] *= f; score(tag, Xm, note)
    Xm = X.copy(); Xm[:, names.index("feature279")] *= 12; score("x12_f279_only", Xm, "feature279 alone x12")
    Xm = X.copy(); Xm[:, ci] = Xm[rng.permutation(len(X))][:, ci]; score("shuffle_block", Xm, "block permuted across rows (info destroyed)")
    Xm = X.copy(); Xm[:, ci] = np.nan; score("nan_block", Xm, "block set missing")

    # level structure: V2 rows by feature279 level
    f279 = X[:, names.index("feature279")]
    R["v2_f279_levels"] = {k: int(m.sum()) for k, m in
                           [("<150k", f279 < 1.5e5), ("150k-1.5M", (f279 >= 1.5e5) & (f279 < 1.5e6)), (">=1.5M", f279 >= 1.5e6)]}
    trf = np.load(O / "tr_num.npy", mmap_mode="r")[:S, json.loads((O / "eda_artifacts.json").read_text())["NUM_COLS"].index("feature279")]
    R["fit_f279_levels"] = {"<150k": int((trf < 1.5e5).sum()), "150k-1.5M": int(((trf >= 1.5e5) & (trf < 1.5e6)).sum()),
                            ">=1.5M": int((trf >= 1.5e6).sum()), "max": float(np.nanmax(trf))}

    # test side: put the >=1.5M-level test rows on the train-typical scale (/12) and see how far test preds move
    del X
    mt = json.loads((ROOT / "out/realmlp/full/meta.json").read_text())["num_names"]; assert mt[:685] == names
    Xt = np.asarray(np.load(ROOT / "out/realmlp/full/X_te.npy", mmap_mode="r")[:, :685])
    p_te = pred(Xt); hi = Xt[:, names.index("feature279")] >= 1.5e6
    Xm = Xt.copy(); Xm[np.ix_(np.where(hi)[0], ci)] /= 12; p_m = pred(Xm)
    lg = lambda q: np.log(q / (1 - q))
    R["test"] = dict(n=len(Xt), n_5M_level=int(hi.sum()), share_5M_level=round(float(hi.mean()), 4),
                     spearman_all=float(spearmanr(p_te, p_m).correlation),
                     spearman_5M_rows=float(spearmanr(p_te[hi], p_m[hi]).correlation),
                     mean_abs_dlogit_5M_rows=float(np.abs(lg(p_te[hi]) - lg(p_m[hi])).mean()),
                     mean_p_5M_rows_raw=float(p_te[hi].mean()), mean_p_5M_rows_scaled=float(p_m[hi].mean()),
                     mean_p_other_rows=float(p_te[~hi].mean()))
    print("test", R["test"], flush=True)

    # drift scan over all 584 numerics: test first night (5M-level rows) vs train rows at the same hours, gain-weighted
    NUM = json.loads((O / "eda_artifacts.json").read_text())["NUM_COLS"]
    tr = np.load(O / "tr_num.npy", mmap_mode="r"); te = np.load(O / "te_num.npy", mmap_mode="r")
    ttr = np.load(O / "tr_tms.npy") // 1000; tte = np.load(O / "te_tms.npy") // 1000; t0s = ttr.min()
    wtr = (ttr - t0s) // 21600; wte = (tte - t0s) // 21600
    A = np.asarray(te[np.isin(wte, [12, 13])]); B = np.asarray(tr[np.isin(wtr, [4, 5, 8, 9])])   # same clock hours
    ma, mb = np.nanmedian(A, 0), np.nanmedian(B, 0)
    ratio = np.where(np.abs(mb) > 0, ma / np.where(mb == 0, 1, mb), np.nan)
    rows = [(NUM[j], float(ratio[j]), round(gain.get(NUM[j], 0) / tot, 5)) for j in range(len(NUM))
            if np.isfinite(ratio[j]) and (ratio[j] > 3 or ratio[j] < 1 / 3)]
    rows.sort(key=lambda t: -t[2])
    R["drift_scan"] = dict(n_cols_shift_gt3x=len(rows), gain_share_of_those=round(sum(g for _, _, g in rows), 5),
                           counters_255_286_in_list=sum(1 for n, _, _ in rows if n in CTR), top_by_gain=rows[:20])
    print("drift", R["drift_scan"]["n_cols_shift_gt3x"], R["drift_scan"]["gain_share_of_those"], rows[:8], flush=True)
    R.pop("_p0"); OUT.write_text(json.dumps(R, indent=1)); print("wrote", OUT, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
