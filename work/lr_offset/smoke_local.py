"""Mechanics smoke (CPU, 100k fit / 100k valid, numeric cols): base_margin is used in train/ES/predict, base_score not added."""
import json, numpy as np, xgboost as xgb
from pathlib import Path
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parents[2]; F = 1_150_000
y = np.load(ROOT / "out/sid/y.npy").astype(np.int8); s = np.load(ROOT / "out/lr_offset/lr_logit_tr.npy")
Xn = np.load(ROOT / "out/sid/tr_num.npy", mmap_mode="r"); rng = np.random.default_rng(1)
fs = np.sort(rng.choice(F, 50_000, replace=False)); vs = np.sort(rng.choice(np.arange(F, len(y)), 50_000, replace=False))
Xs, Xv = np.asarray(Xn[fs], np.float32), np.asarray(Xn[vs], np.float32)
P = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", eta=0.3, max_depth=6, subsample=0.8,
         colsample_bytree=0.5, reg_lambda=10, max_bin=128, nthread=4, seed=0)
res = {"offset_only": float(roc_auc_score(y[vs], s[vs]))}
for arm in ("ctrl", "offset"):
    o = arm == "offset"
    dtr = xgb.QuantileDMatrix(Xs, label=y[fs], base_margin=s[fs] if o else None, max_bin=128)
    dva = xgb.QuantileDMatrix(Xv, label=y[vs], base_margin=s[vs] if o else None, ref=dtr, max_bin=128)
    b = xgb.train(P, dtr, 300, evals=[(dva, "va")], early_stopping_rounds=30, verbose_eval=False)
    it = (0, b.best_iteration + 1); pv = b.predict(dva, iteration_range=it)
    res[arm] = dict(auc=float(roc_auc_score(y[vs], pv)), best_iter=int(b.best_iteration + 1),
                    base_score=json.loads(b.save_config())["learner"]["learner_model_param"]["base_score"])
    if o:
        m_full = b.predict(dva, output_margin=True, iteration_range=it)
        m_nob = b.predict(xgb.DMatrix(Xv), output_margin=True, iteration_range=it)   # trees + base_score
        res["full_minus_nobm_minus_s"] = [float(np.min(m_full - m_nob - s[vs])), float(np.max(m_full - m_nob - s[vs]))]
        res["trees_only_auc"] = float(roc_auc_score(y[vs], m_full - s[vs]))
    print(arm, res[arm], flush=True)
print(json.dumps(res, indent=1)); json.dump(res, open(ROOT / "work/lr_offset/results/smoke_local.json", "w"), indent=1)
