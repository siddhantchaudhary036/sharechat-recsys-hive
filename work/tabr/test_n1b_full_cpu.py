"""CPU test of n1b_core.run_full_core: synthetic train/test, real XGB on CPU; checks csv, batch-independence, rules."""
import json, os, sys, tempfile, shutil
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "sid")]
import n1b_core as C, sid_xgb_modal as S
rng = np.random.default_rng(1); N, M = 5000, 1200
names = ["feature54", "feature418", "feature53", "feature430", "feature515", "feature416", "feature417", "feature428",
         "feature429"] + [f"feature{i}" for i in range(900, 931)]
Xtr = rng.normal(size=(N, len(names))).astype(np.float32); Xte = rng.normal(size=(M, len(names))).astype(np.float32)
y = (rng.random(N) < 1 / (1 + np.exp(-(Xtr[:, 1] * 1.5 - 3)))).astype(np.float32)
ttr = np.sort(rng.uniform(0, 72, N)); tte = rng.uniform(72, 150, M)
Etr = rng.normal(size=(N, 448)).astype(np.float32); Ete = rng.normal(size=(M, 448)).astype(np.float32)
Etr[rng.random(N) < 0.01, :224] = 0; Ete[rng.random(M) < 0.01, :224] = 0
ids = np.array([f"id{i}" for i in range(M)], dtype=object)
cfg = {"seeds": [0, 1], "lr": 0.1, "params": {"max_depth": 3}}; params = {**S._base_params(cfg), "device": "cpu"}
for rule, kind in (("B", "std"), ("A", "C")):
    out = tempfile.mkdtemp()
    r = C.run_full_core(Xtr, Xte, names, [False] * len(names), y, ttr, tte, Etr, Ete, ids, names[1:] + names[:1], cfg, params,
                        rule, 40, out, "cpu", kind=kind, log=lambda *a: None)
    sub = pd.read_csv(f"{out}/n1b.csv"); assert len(sub) == M and (sub["id"].values == ids).all() and sub["watched"].between(0, 1).all()
    assert all(v < 1e-4 for v in r["batch_indep"].values())
    print(rule, kind, {k: r[k] for k in ("rows", "mean", "seed_corr", "batch_indep", "n_feat")})
    r2 = C.run_full_core(Xtr, Xte, names, [False] * len(names), y, ttr, tte, Etr, Ete, ids, names[1:] + names[:1], cfg, params,
                         rule, 40, out, "cpu", kind=kind, log=lambda *a: None)       # resume: everything cached
    assert abs(r2["mean"] - r["mean"]) < 1e-12; shutil.rmtree(out, ignore_errors=True)
print("FULL OK")
