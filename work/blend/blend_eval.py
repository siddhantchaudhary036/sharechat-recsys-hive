"""Blend evaluation for the DCN x TabM blend path.

For each requested fold, loads the delivered c5 (TabM) validation preds
(preds/c5_<fold>_va.npy) and the DCN preds matched by --dcn-pattern
(a path containing {fold}; if several files match, they are averaged in
probability space = a seed/config bag). Reports per fold: c5 solo AUC,
DCN solo AUC, Pearson/Spearman correlation, equal-weight probability
and logit blends, and the best grid weight (diagnostic only -- weights
are never adopted from the fold they are reported on). Appends one
JSON line to blend_results.jsonl.

Usage:
  blend_eval.py --tag it1 --folds V2 --dcn-pattern 'preds/dcn_{fold}_s0.npy'
  blend_eval.py --tag it3 --folds K1,V1,K3,V2 --dcn-pattern 'preds/dcn_{fold}_bag2.npy'
"""
from __future__ import annotations
import argparse, glob, json
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def load_dcn(pattern, fold):
    files = sorted(glob.glob(pattern.format(fold=fold)))
    if not files:
        raise FileNotFoundError(f"no DCN preds for fold {fold}: {pattern}")
    ps = [np.load(f).astype(np.float64) for f in files]
    return np.mean(ps, axis=0), files


def eval_fold(fold, pattern):
    y = np.load(f"preds/y_{fold}.npy").astype(np.float64)
    c5 = np.load(f"preds/c5_{fold}_va.npy").astype(np.float64)
    dcn, files = load_dcn(pattern, fold)
    assert len(y) == len(c5) == len(dcn), (fold, len(y), len(c5), len(dcn))
    a_c5 = roc_auc_score(y, c5)
    a_dcn = roc_auc_score(y, dcn)
    r_p = float(pearsonr(c5, dcn)[0])
    r_s = float(spearmanr(c5, dcn)[0])
    out = {"fold": fold, "n": int(len(y)), "dcn_files": files,
           "auc_c5": round(float(a_c5), 5), "auc_dcn": round(float(a_dcn), 5),
           "pearson": round(r_p, 4), "spearman": round(r_s, 4)}
    for rule in ("prob", "logit"):
        if rule == "prob":
            A, B = c5, dcn
        else:
            A, B = logit(c5), logit(dcn)
        eq = roc_auc_score(y, 0.5 * A + 0.5 * B)
        best_w, best_a = None, -1.0
        for w in np.arange(0.05, 0.96, 0.05):
            a = roc_auc_score(y, (1 - w) * A + w * B)
            if a > best_a:
                best_a, best_w = a, float(w)
        out[f"blend_{rule}_eq"] = round(float(eq), 5)
        out[f"blend_{rule}_eq_delta"] = round(float(eq - a_c5), 5)
        out[f"blend_{rule}_bestw"] = round(best_w, 2)
        out[f"blend_{rule}_best_auc"] = round(float(best_a), 5)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--dcn-pattern", required=True)
    args = ap.parse_args()
    folds = [f.strip() for f in args.folds.split(",")]
    rows = [eval_fold(f, args.dcn_pattern) for f in folds]
    rec = {"tag": args.tag, "folds": rows}
    if len(rows) > 1:
        agg = {}
        for k in ("auc_c5", "auc_dcn", "blend_prob_eq", "blend_logit_eq",
                  "blend_prob_eq_delta", "blend_logit_eq_delta"):
            agg[f"mean_{k}"] = round(float(np.mean([r[k] for r in rows])), 5)
        agg["folds_up_logit_eq"] = int(sum(
            r["blend_logit_eq_delta"] > 0 for r in rows))
        agg["folds_up_prob_eq"] = int(sum(
            r["blend_prob_eq_delta"] > 0 for r in rows))
        rec["aggregate"] = agg
    with open("blend_results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
