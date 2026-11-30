"""Ideas 1+2 from ai-deep-research (Siddhant 2026-11-25 16:40: "test em now and fast"). CPU, local, train-only.

Uses the fe_hunt harness cache (champion c6e2cc71 base, 685 cols): fit = fixed 450k sample of rows [0, 1.15M),
late = all V2 rows [1.15M, N). Train-internal only (no test rows).

  screen  : per feature block
            (1) time consistency (IEEE-CIS 1st): tiny XGB on the block alone, fit on 80% of the fit sample,
                AUC on the other 20% (in-window) and on V2 (late). Flag: late <= 0.505 while in-window >= 0.52,
                or (late-.5)/(in-.5) < 0.5.
            (2) early-vs-late drift (Upstage RecSys'23): classifier fit-sample vs V2 on the block alone. Flag AUC >= 0.75.
  ablate  : harness XGB (same params/rows as fe_hunt) on base, base minus every flagged block, base minus each flagged
            block (seed 0); a block passes if removal costs < 0.0002 V2 AUC.

  python work/timescreen/screen.py screen
  python work/timescreen/screen.py ablate [seeds]
"""
import json, re, sys, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]; C = ROOT / "out/fe_hunt"; R = ROOT / "work/timescreen/results"; R.mkdir(parents=True, exist_ok=True)
S, N, MID = 1_150_000, 1_537_638, 1_343_819
NAMES = json.loads((C / "base_names.json").read_text())


def blocks():
    fn = {}
    for j, n in enumerate(NAMES):
        m = re.fullmatch(r"feature(\d+)", n)
        if m: fn[int(m.group(1))] = j
    def rng(a, b): return [fn[i] for i in range(a, b) if i in fn]
    B = {"hour_f3": rng(3, 4), "ubias_33_39": rng(33, 40), "vbias_47_53": rng(47, 54), "misc_54_56": rng(54, 57),
         "ts_57_59": rng(57, 60), "ages": [NAMES.index(f"age{i}") for i in (57, 58, 59)]}
    for a in range(60, 190, 13): B[f"win_{a}_{a + 12}"] = rng(a, a + 13)
    for a in range(190, 255, 13): B[f"cnt_{a}_{min(a + 12, 254)}"] = rng(a, min(a + 13, 255))
    B["cyc_255_270"] = rng(255, 271); B["cyc_271_286"] = rng(271, 287)
    for a in range(287, 313, 13): B[f"mid_{a}_{a + 12}"] = rng(a, min(a + 13, 313))
    for a in range(313, 408, 14): B[f"deep_{a}_{min(a + 13, 407)}"] = rng(a, min(a + 14, 408))
    B["author_408_419"] = rng(408, 420)
    for a in range(420, 588, 14): B[f"deep_{a}_{a + 13}"] = rng(a, a + 14)
    B["deep_588_622"] = rng(588, 623)
    B["dots"] = [j for j, n in enumerate(NAMES) if n.startswith("dot_")]
    B["latent"] = [j for j, n in enumerate(NAMES) if n.startswith("latent_")]
    B = {k: v for k, v in B.items() if v}
    covered = sorted(set(j for v in B.values() for j in v))
    assert len(covered) == sum(len(v) for v in B.values()), "overlapping blocks"
    miss = [NAMES[j] for j in range(len(NAMES)) if j not in set(covered)]
    if miss: B["rest"] = [NAMES.index(n) for n in miss]
    return B


def screen():
    import xgboost as xgb
    Xf, Xv = np.load(C / "base_fit.npy", mmap_mode="r"), np.load(C / "base_val.npy", mmap_mode="r")
    yf, yv = np.load(C / "y_fit.npy"), np.load(C / "y_val.npy")
    rg = np.random.default_rng(7); tr = rg.random(len(yf)) < 0.8; ho = ~tr
    a_f = rg.choice(len(yf), 150_000, replace=False); a_v = rg.choice(len(yv), 150_000, replace=False)
    P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", max_depth=4, eta=0.2, subsample=0.8,
             min_child_weight=50, max_bin=64, nthread=8, seed=0)
    out = []
    for name, cols in blocks().items():
        t0 = time.time(); F = np.asarray(Xf[:, cols]); V = np.asarray(Xv[:, cols])
        b = xgb.train(P, xgb.DMatrix(F[tr], label=yf[tr], missing=np.nan), 120)
        a_in = roc_auc_score(yf[ho], b.predict(xgb.DMatrix(F[ho], missing=np.nan)))
        pv = b.predict(xgb.DMatrix(V, missing=np.nan)); a_late = roc_auc_score(yv, pv)
        h = MID - S; a_h1, a_h2 = roc_auc_score(yv[:h], pv[:h]), roc_auc_score(yv[h:], pv[h:])
        # adversarial: early (fit sample) = 0, late (V2) = 1
        A = np.vstack([F[a_f], V[a_v]]); ya = np.r_[np.zeros(len(a_f)), np.ones(len(a_v))]
        sp = rg.random(len(ya)) < 0.5
        ba = xgb.train(P, xgb.DMatrix(A[sp], label=ya[sp], missing=np.nan), 80)
        a_adv = roc_auc_score(ya[~sp], ba.predict(xgb.DMatrix(A[~sp], missing=np.nan)))
        ratio = (a_late - 0.5) / max(a_in - 0.5, 1e-6)
        flag_tc = (a_late <= 0.505 and a_in >= 0.52) or (a_in >= 0.52 and ratio < 0.5)
        r = dict(block=name, ncol=len(cols), auc_in=round(a_in, 5), auc_late=round(a_late, 5), late_h1=round(a_h1, 5),
                 late_h2=round(a_h2, 5), ratio=round(ratio, 3), adv=round(a_adv, 4), flag_tc=bool(flag_tc),
                 flag_adv=bool(a_adv >= 0.75), sec=round(time.time() - t0, 1))
        out.append(r); print(json.dumps(r), flush=True)
    (R / "screen.json").write_text(json.dumps(out, indent=1))


PARAMS = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", max_depth=6, eta=0.1, subsample=0.85,
              colsample_bytree=0.7, reg_lambda=10, min_child_weight=20, max_bin=128, nthread=8)   # = fe_hunt harness


def fit_drop(tag, drop, seed, Xf, Xv, yf, yv):
    import xgboost as xgb
    keep = np.array([j for j in range(Xf.shape[1]) if j not in set(drop)])
    t0 = time.time()
    df = xgb.DMatrix(Xf[:, keep], label=yf, missing=np.nan); dv = xgb.DMatrix(Xv[:, keep], label=yv, missing=np.nan)
    b = xgb.train({**PARAMS, "seed": seed}, df, 3000, evals=[(dv, "v")], early_stopping_rounds=60, verbose_eval=False)
    p = b.predict(dv, iteration_range=(0, b.best_iteration + 1)); h = MID - S
    r = dict(arm=tag, seed=seed, auc=roc_auc_score(yv, p), h1=roc_auc_score(yv[:h], p[:h]), h2=roc_auc_score(yv[h:], p[h:]),
             iters=b.best_iteration + 1, ncol=len(keep), minutes=round((time.time() - t0) / 60, 1), at=time.strftime("%H:%M"))
    with open(R / "ablate.jsonl", "a") as f: f.write(json.dumps(r) + "\n")
    np.save(R / f"pred_{tag}_s{seed}.npy", p.astype(np.float32)); print(json.dumps(r), flush=True)
    return r


def ablate(seeds=(0,)):
    sc = json.loads((R / "screen.json").read_text()); B = blocks()
    fl = [r["block"] for r in sc if r["flag_tc"] or r["flag_adv"]]
    print("flagged:", fl, flush=True)
    Xf, Xv = np.load(C / "base_fit.npy"), np.load(C / "base_val.npy"); yf, yv = np.load(C / "y_fit.npy"), np.load(C / "y_val.npy")
    done = set()
    if (R / "ablate.jsonl").exists():
        done = {(json.loads(l)["arm"], json.loads(l)["seed"]) for l in open(R / "ablate.jsonl")}
    arms = [("base", [])] + [("drop_all_flagged", [j for b in fl for j in B[b]])] + [(f"drop_{b}", B[b]) for b in fl]
    for s in seeds:
        for tag, d in arms:
            if (tag, s) not in done: fit_drop(tag, d, s, Xf, Xv, yf, yv)


if __name__ == "__main__":
    if sys.argv[1] == "screen": screen()
    else: ablate(tuple(int(x) for x in sys.argv[2].split(",")) if len(sys.argv) > 2 else (0,))
