"""EDA round 2 (Siddhant 19:00: find more untried ideas from what worked). CPU, train-only.
1. Per-column univariate drift (AUC fit-sample vs V2) and label signal (|AUC-.5| in fit sample and in V2) for all 685
   champion-base columns -> are the 8 flagged blocks too coarse?
2. Clock-hour normalisation (train statistics only: per feature3-hour mean/std from the fit sample) of every drifting
   column: does it kill the drift and keep the label signal?
Writes work/timescreen/results/eda2_cols.csv + prints a summary.   python work/timescreen/eda2.py
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A

ROOT = Path(__file__).resolve().parents[2]; C = ROOT / "out/fe_hunt"; R = ROOT / "work/timescreen/results"
sys.path.insert(0, str(ROOT / "work/timescreen")); sys.argv = ["x"]; import screen
NAMES = json.loads((C / "base_names.json").read_text()); B = screen.blocks()
blk = {j: b for b, cols in B.items() for j in cols}; flagged = set(json.load(open(R / "drop_driftall.json")))
Xf, Xv = np.load(C / "base_fit.npy", mmap_mode="r"), np.load(C / "base_val.npy", mmap_mode="r")
yf, yv = np.load(C / "y_fit.npy"), np.load(C / "y_val.npy")
rg = np.random.default_rng(3); a = rg.choice(len(yf), 150_000, replace=False); b = rg.choice(len(yv), 150_000, replace=False)
ya = np.r_[np.zeros(len(a)), np.ones(len(b))]
hcol = NAMES.index("feature3"); hf, hv = np.asarray(Xf[:, hcol]), np.asarray(Xv[:, hcol])


def uauc(y, x):
    x = np.nan_to_num(np.asarray(x, np.float64), nan=-1e30)
    if np.unique(x).size < 2: return 0.5
    return A(y, x)


def hournorm(xf, xv):
    """z-score by clock hour with fit-sample statistics (train-only)."""
    zf, zv = np.full_like(xf, np.nan, np.float64), np.full_like(xv, np.nan, np.float64)
    for h in np.unique(hf[np.isfinite(hf)]):
        mf = hf == h; m, s = np.nanmean(xf[mf]), np.nanstd(xf[mf]) + 1e-9
        zf[mf] = (xf[mf] - m) / s; mv = hv == h; zv[mv] = (xv[mv] - m) / s
    return zf, zv


rows = []
for j, n in enumerate(NAMES):
    xf, xv = np.asarray(Xf[:, j], np.float64), np.asarray(Xv[:, j], np.float64)
    adv = uauc(ya, np.r_[xf[a], xv[b]]); adv = max(adv, 1 - adv)
    lf = uauc(yf, xf); lv = uauc(yv, xv)
    r = dict(col=n, block=blk.get(j, "?"), flagged=j in flagged, adv=adv, sig_fit=abs(lf - .5), sig_v2=abs(lv - .5),
             same_sign=(lf - .5) * (lv - .5) > 0)
    if adv >= 0.6 and n != "feature3":
        zf, zv = hournorm(xf, xv); an = uauc(ya, np.r_[zf[a], zv[b]]); r.update(adv_hn=max(an, 1 - an),
                                                                                 sig_v2_hn=abs(uauc(yv, zv) - .5))
    rows.append(r)
D = pd.DataFrame(rows); D.to_csv(R / "eda2_cols.csv", index=False)
pd.set_option("display.width", 200)
print("columns by univariate drift AUC:", D.adv.describe().round(3).to_dict())
print("\nflagged-block cols:", D.flagged.sum(), "| with adv < 0.6:", int((D.flagged & (D.adv < .6)).sum()),
      "| unflagged cols with adv >= 0.7:", int((~D.flagged & (D.adv >= .7)).sum()))
print("\nunflagged, adv >= 0.7:\n", D[~D.flagged & (D.adv >= .7)].sort_values("adv", ascending=False)[["col", "block", "adv", "sig_fit", "sig_v2"]].head(25).to_string())
print("\nflagged, adv < 0.6 (stable cols inside dropped blocks):\n", D[D.flagged & (D.adv < .6)][["col", "block", "adv", "sig_fit", "sig_v2"]].sort_values("sig_v2", ascending=False).head(20).to_string())
print("\nsign flips fit->V2 with sig >= .01:", D[(~D.same_sign) & (D.sig_fit >= .01)][["col", "block", "adv", "sig_fit", "sig_v2"]].to_string())
H = D.dropna(subset=["adv_hn"])
print(f"\nhour-normalised drifting cols (adv>=.6): {len(H)} | median adv {H.adv.median():.3f} -> {H.adv_hn.median():.3f} | "
      f"median V2 signal {H.sig_v2.median():.4f} -> {H.sig_v2_hn.median():.4f}")
print(H.sort_values("adv", ascending=False)[["col", "block", "adv", "adv_hn", "sig_v2", "sig_v2_hn"]].head(25).to_string())
