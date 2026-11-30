"""Fair blend check at proxy scale: TabM (nn-pipeline's champion recipe c4 = bins32 + k32, imported read-only from
work/nn-pipeline/nn_modal.py) and XGB (sid's params, hist) trained on EXACTLY the proxy's 120k K3-fit rows and
inputs (same _prepare: 795 numeric inputs + 16 categorical codes [+ embeddings for TabM]), scored on the same 60k
K3-valid rows as proxy_cpu.py. Then correlations and probability-average blends with the proxy transformer preds
(results/proxy_preds/<key>.npy) when they exist.
All three models use oracle early stopping on the same valid rows (as in every fold run), so the comparison is fair
but optimistic in absolute terms. CPU, this laptop, $0.
Usage (from work/transformer/):  python -u proxy_blend.py <cache_dir> [train|report] [transformer keys ...]
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
PRED = f"{HERE}/results/proxy_preds"; os.makedirs(PRED, exist_ok=True)
N_FIT, N_VA, F = 120_000, 60_000, 1_000_000


def rows(N):
    r = np.random.default_rng(0)                       # identical draw to proxy_cpu.py
    fit = np.sort(r.choice(F, N_FIT, replace=False)); va_pos = np.sort(r.choice(N - F, N_VA, replace=False))
    return fit, F + va_pos


def compact(cache):
    """The proxy's 180k rows after _prepare (fit statistics from rows [0, 1M) as in the fold run), cached as npz."""
    path = f"{cache}/proxy_rows_K3.npz"
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True); return {k: z[k] for k in z.files}
    import tf_data
    from tf_train import DEFAULT
    tf_data.V = cache; tf_data.OUT = f"{cache}/nn"
    D = tf_data._prepare(F, DEFAULT, "tr")
    y = np.load(f"{cache}/cache/y.npy").astype(np.float32)
    fit, va = rows(len(y)); rr = np.concatenate([fit, va])
    out = dict(X=D["X"][rr], Emb=D["Emb"][rr], embnull=D["embnull"][rr], cats=D["cats"][rr], y=y[rr],
               edges=D["edges"], miss_idx=D["miss_idx"], card=np.array(D["card"]), names=np.array(D["names"]),
               cat_cols=np.array(D["cat_cols"]), is_top=D["is_top"][rr])
    np.savez(path, **out)
    return out


def train(cache):
    import torch
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    Z = compact(cache); y = Z["y"]; fit, va = np.arange(N_FIT), np.arange(N_FIT, N_FIT + N_VA); yv = y[va]
    from sklearn.metrics import roc_auc_score as auc
    # --- XGB (sid's params; eta 0.05 for 120k rows; early stopping on the valid rows like the NNs)
    if not os.path.exists(f"{PRED}/xgb_120k.npy"):
        import xgboost as xgb
        t = time.time(); Xx = np.hstack([Z["X"], Z["cats"].astype(np.float32)])
        dtr = xgb.DMatrix(Xx[fit], y[fit]); dva = xgb.DMatrix(Xx[va], yv)
        p = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", eta=0.05, max_depth=8,
                 min_child_weight=5, subsample=0.8, colsample_bytree=0.5, reg_lambda=10.0, max_bin=256,
                 nthread=max(1, (os.cpu_count() or 2) // 2), seed=0)
        b = xgb.train(p, dtr, 3000, evals=[(dva, "va")], early_stopping_rounds=100, verbose_eval=200)
        px = b.predict(dva, iteration_range=(0, b.best_iteration + 1))
        np.save(f"{PRED}/xgb_120k.npy", px.astype(np.float32))
        print(f"XGB 120k: auc {auc(yv, px):.5f} best_iter {b.best_iteration} {time.time()-t:.0f}s", flush=True)
    # --- TabM c4 (bins32 + k32), nn-pipeline code imported read-only, one seed like the proxy transformer
    if not os.path.exists(f"{PRED}/tabm_120k.npy"):
        os.environ["NN_LOCAL"] = "1"
        sys.path.insert(0, os.path.join(ROOT, "work", "nn-pipeline"))
        import nn_modal
        # batch 1024 (recipe: 2048): the (batch, k=32, ~6.5k) first-layer tensors are ~1.7 GB at 2048 and crashed this
        # laptop twice at the Windows commit limit next to the proxy run; 1024 = the proxy transformer's batch too
        cfg = {**nn_modal.DEFAULT, "n_bins": 32, "k": 32, "seeds": [0], "batch": 1024, "warmup": 70}   # warmup 300 steps = 0.6 epoch at 1M rows -> 70 at 120k
        D = dict(X=Z["X"].copy(), Emb=Z["Emb"].copy(), embnull=Z["embnull"], cats=Z["cats"], edges=Z["edges"],
                 miss_idx=Z["miss_idx"], card=[int(c) for c in Z["card"]], names=list(Z["names"]),
                 cat_cols=list(Z["cat_cols"]), is_top=Z["is_top"])
        t = time.time(); G = nn_modal._to_gpu(dict(D), y, "cpu")
        r, pt, _ = nn_modal._run_seed(D, G, fit, cfg, 0, cfg["epochs"], va, yv, tag="tabm120k")
        np.save(f"{PRED}/tabm_120k.npy", np.asarray(pt, np.float32))
        print(f"TabM 120k: auc {auc(yv, pt):.5f} best_epoch {r['best_epoch']} {time.time()-t:.0f}s", flush=True)


def report(cache, keys):
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score as auc
    y = np.load(f"{cache}/cache/y.npy").astype(np.float32); _, va = rows(len(y)); yv = y[va]
    P = {"xgb": f"{PRED}/xgb_120k.npy", "tabm": f"{PRED}/tabm_120k.npy"}
    P.update({f"tf:{k}": f"{PRED}/{k}.npy" for k in keys})
    P = {k: np.load(v) for k, v in P.items() if os.path.exists(v)}
    names = list(P); out = dict(auc={k: auc(yv, v) for k, v in P.items()}, pearson={}, spearman={}, blend={})
    print("AUC on the 60k K3-valid rows (all trained on the same 120k rows):",
          {k: round(v, 5) for k, v in out["auc"].items()})
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            out["pearson"][f"{a}~{b}"] = float(np.corrcoef(P[a], P[b])[0, 1])
            out["spearman"][f"{a}~{b}"] = float(spearmanr(P[a], P[b])[0])
            g = {round(w, 1): auc(yv, (1 - w) * P[a] + w * P[b]) for w in np.arange(0.0, 1.01, 0.1)}
            wb = max(g, key=g.get)
            out["blend"][f"{a}+{b}"] = dict(best_w_second=wb, auc=g[wb], gain_vs_best_single=g[wb] - max(g[0.0], g[1.0]))
            print(f"{a:>14s} ~ {b:<14s} pearson {out['pearson'][f'{a}~{b}']:.3f} spearman {out['spearman'][f'{a}~{b}']:.3f} | "
                  f"best 2-way blend {g[wb]:.5f} (w {b}={wb}) gain {g[wb] - max(g[0.0], g[1.0]):+.5f}")
    tfk = [k for k in names if k.startswith("tf:")]
    if "xgb" in P and "tabm" in P:
        base = max(auc(yv, (1 - w) * P["tabm"] + w * P["xgb"]) for w in np.arange(0.0, 1.01, 0.1))
        out["tabm_xgb_best"] = base
        for k in tfk:
            g = {(round(wt, 1), round(wx, 1)): auc(yv, wt * P[k] + wx * P["xgb"] + (1 - wt - wx) * P["tabm"])
                 for wt in np.arange(0.0, 1.01, 0.1) for wx in np.arange(0.0, 1.01 - wt, 0.1)}
            best = max(g, key=g.get)
            out["blend"][f"3way:{k}"] = dict(w_tf_xgb=best, auc=g[best], gain_vs_tabm_xgb=g[best] - base)
            print(f"3-way TabM+XGB+{k}: {g[best]:.5f} at (w_tf, w_xgb)={best} | best TabM+XGB {base:.5f} | "
                  f"gain from adding the transformer {g[best] - base:+.5f}")
    json.dump(out, open(f"{HERE}/results/proxy_blend.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    cache, mode = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "train")
    if mode == "train":
        train(cache)
    report(cache, sys.argv[3:] if len(sys.argv) > 3 else ["tf_sup"])
