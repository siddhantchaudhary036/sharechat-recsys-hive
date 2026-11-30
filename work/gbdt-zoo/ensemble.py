"""Diversity analysis + ensembling for GBDT zoo OOF predictions.

Inputs: a directory holding zoo outputs — oof_<tag>.npy, tail_<tag>.npy,
test_<tag>.npy per run and meta.npz (y, perm in time-sorted train order).

Analyses (all in probability space — rank transforms are banned):
  * per-model OOF AUC (full + per-fold-block) and tail-OOT AUC
  * pairwise diversity: Pearson/Spearman correlation of OOF preds,
    mean absolute disagreement, per-row cross-model std (ensemble entropy)
  * leave-one-out blend delta for the simple average of all models
  * blends: (a) top-k simple average by OOF AUC, (b) greedy Caruana
    selection with replacement on OOF AUC, (c) logistic stacking with
    honest block-CV (stacker trained on other time blocks only)

Outputs: ensemble_report.md in the input dir + blend_<name>_oof.npy /
blend_<name>_test.npy for the best blend found.

Usage: ensemble.py <pred_dir> [tag,tag,...]   (default: all tags found)
"""
import json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

N_BLOCKS = 5


def load_pool(d, tags=None):
    if tags is None:
        tags = sorted(f[4:-4] for f in os.listdir(d)
                      if f.startswith("oof_") and f.endswith(".npy"))
    meta = np.load(os.path.join(d, "meta.npz"))
    y, perm = meta["y"], meta["perm"]
    pool = {}
    for t in tags:
        pool[t] = {
            "oof": np.load(os.path.join(d, f"oof_{t}.npy")).astype(np.float64),
            "test": np.load(os.path.join(d, f"test_{t}.npy")).astype(np.float64),
        }
        tp = os.path.join(d, f"tail_{t}.npy")
        if os.path.exists(tp):
            pool[t]["tail"] = np.load(tp).astype(np.float64)
        jf = os.path.join(d, f"zoo_{t}.json")
        if os.path.exists(jf):
            pool[t]["json"] = json.load(open(jf))
    return pool, y, perm


def block_bounds(n, k=N_BLOCKS):
    return np.linspace(0, n, k + 1).astype(int)


def greedy_caruana(P, y, max_iter=50):
    """Greedy ensemble selection with replacement, maximizing OOF AUC."""
    tags = list(P)
    cur, counts = None, {t: 0 for t in tags}
    best_auc = -1.0
    for _ in range(max_iter):
        cand_best, cand_tag = -1.0, None
        for t in tags:
            trial = P[t] if cur is None else (cur * sum(counts.values()) + P[t]) / (sum(counts.values()) + 1)
            a = roc_auc_score(y, trial)
            if a > cand_best:
                cand_best, cand_tag = a, t
        if cand_best <= best_auc + 1e-6:
            break
        counts[cand_tag] += 1
        cur = P[cand_tag] if cur is None else (cur * (sum(counts.values()) - 1) + P[cand_tag]) / sum(counts.values())
        best_auc = cand_best
    return counts, best_auc, cur


def stacking_cv(P, y):
    """Logistic stacking with time-block CV honesty."""
    tags = list(P)
    X = np.stack([P[t] for t in tags], axis=1)
    n = len(y)
    b = block_bounds(n)
    pred = np.full(n, np.nan)
    for f in range(N_BLOCKS):
        va = np.arange(b[f], b[f + 1])
        tr = np.concatenate([np.arange(0, b[f]), np.arange(b[f + 1], n)])
        m = LogisticRegression(C=1.0, max_iter=1000)
        m.fit(X[tr], y[tr])
        pred[va] = m.predict_proba(X[va])[:, 1]
    m_full = LogisticRegression(C=1.0, max_iter=1000).fit(X, y)
    return roc_auc_score(y, pred), m_full, tags


def main():
    d = sys.argv[1]
    tags = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    pool, y, perm = load_pool(d, tags)
    tags = list(pool)
    n = len(y)
    lines = [f"# Ensemble / diversity report — {len(tags)} models\n"]
    lines.append("## Individual (OOF = all train rows, harness folds)\n")
    lines.append("| tag | OOF AUC | tail-OOT AUC | CV (json) |")
    lines.append("|---|---|---|---|")
    aucs = {}
    for t in tags:
        a = roc_auc_score(y, pool[t]["oof"])
        aucs[t] = a
        tail_a = "-"
        if "tail" in pool[t]:
            m = ~np.isnan(pool[t]["tail"])
            tail_a = f"{roc_auc_score(y[m], pool[t]['tail'][m]):.5f}"
        cv = pool[t].get("json", {}).get("cv_mean")
        lines.append(f"| {t} | {a:.5f} | {tail_a} | {cv if cv else '-'} |")
    order = sorted(tags, key=lambda t: -aucs[t])

    lines.append("\n## Diversity (on OOF predictions)\n")
    lines.append("Pairwise Pearson r / mean|Δp|:\n")
    lines.append("| | " + " | ".join(order) + " |")
    lines.append("|---|" + "---|" * len(order))
    for t1 in order:
        row = []
        for t2 in order:
            r = np.corrcoef(pool[t1]["oof"], pool[t2]["oof"])[0, 1]
            md = np.mean(np.abs(pool[t1]["oof"] - pool[t2]["oof"]))
            row.append(f"{r:.3f} / {md:.3f}")
        lines.append(f"| {t1} | " + " | ".join(row) + " |")
    stack = np.stack([pool[t]["oof"] for t in tags], axis=1)
    lines.append(f"\nMean per-row cross-model std (ensemble entropy): "
                 f"{stack.std(axis=1).mean():.4f}; mean pairwise |Δp| overall: "
                 f"{np.mean([np.mean(np.abs(pool[a]['oof']-pool[b]['oof'])) for i,a in enumerate(tags) for b in tags[i+1:]]):.4f}")

    lines.append("\n## Blends\n")
    # (a) top-k simple averages
    results = {}
    for k in range(2, len(order) + 1):
        sel = order[:k]
        blend = np.mean([pool[t]["oof"] for t in sel], axis=0)
        results[f"top{k}_avg"] = (roc_auc_score(y, blend), sel, blend)
        lines.append(f"- top-{k} average {sel}: OOF AUC {results[f'top{k}_avg'][0]:.5f}")
    # leave-one-out delta on the all-model average
    all_blend = np.mean([pool[t]["oof"] for t in tags], axis=0)
    all_auc = roc_auc_score(y, all_blend)
    lines.append(f"- ALL average: OOF AUC {all_auc:.5f}")
    lines.append("\nLeave-one-out (all-average minus model):")
    for t in tags:
        rest = [pool[u]["oof"] for u in tags if u != t]
        d_auc = roc_auc_score(y, np.mean(rest, axis=0)) - all_auc
        lines.append(f"- without {t}: Δ {d_auc:+.5f} (negative = model helps the blend)")
    # (b) greedy Caruana
    P = {t: pool[t]["oof"] for t in tags}
    counts, g_auc, g_oof = greedy_caruana(P, y)
    sel = {t: c for t, c in counts.items() if c > 0}
    results["greedy"] = (g_auc, sel, g_oof)
    lines.append(f"- greedy Caruana (with replacement): OOF AUC {g_auc:.5f}, weights {sel}")
    # (c) stacking
    s_auc, m_full, s_tags = stacking_cv(P, y)
    lines.append(f"- logistic stacking (block-CV honest): AUC {s_auc:.5f}, "
                 f"coefs {dict(zip(s_tags, np.round(m_full.coef_[0], 3)))}")

    # best blend -> test predictions
    cand = {k: v for k, v in results.items()}
    best_name = max(cand, key=lambda k: cand[k][0])
    if s_auc > cand[best_name][0]:
        Xt = np.stack([pool[t]["test"] for t in s_tags], axis=1)
        test_blend = m_full.predict_proba(Xt)[:, 1]
        np.save(os.path.join(d, "blend_stacking_oof.npy"),
                m_full.predict_proba(np.stack([P[t] for t in s_tags], axis=1))[:, 1].astype(np.float32))
        np.save(os.path.join(d, "blend_stacking_test.npy"), test_blend.astype(np.float32))
        lines.append(f"\n**Best: stacking (block-CV {s_auc:.5f})** — saved blend_stacking_{{oof,test}}.npy")
    else:
        _, sel, oof_blend = cand[best_name]
        if isinstance(sel, dict):
            tot = sum(sel.values())
            test_blend = sum(pool[t]["test"] * c for t, c in sel.items()) / tot
        else:
            test_blend = np.mean([pool[t]["test"] for t in sel], axis=0)
        np.save(os.path.join(d, f"blend_{best_name}_oof.npy"), oof_blend.astype(np.float32))
        np.save(os.path.join(d, f"blend_{best_name}_test.npy"), test_blend.astype(np.float32))
        lines.append(f"\n**Best: {best_name} (OOF {cand[best_name][0]:.5f})** — "
                     f"saved blend_{best_name}_{{oof,test}}.npy; test mean={test_blend.mean():.4f}")
    lines.append(f"\nBest single: {order[0]} OOF {aucs[order[0]]:.5f}")
    report = "\n".join(lines) + "\n"
    with open(os.path.join(d, "ensemble_report.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
