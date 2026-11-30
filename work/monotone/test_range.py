"""How often do the 29 constrained features leave the training range? V2 rows vs fit [0,1.15M); test sample vs all train.
Usage (repo root): python work/monotone/test_range.py -> work/monotone/results/test_range.json"""
import json, sys
import numpy as np
sys.path.insert(0, "work/drift"); from common import NUM, UI, VI, _tr, _te, N
col = {n: i for i, n in enumerate(NUM)}
dirs = json.load(open("work/monotone/results/directions.json"))["feats"]; names = [n for n, v in dirs.items() if v["dir"]]


def cols(src, n_rows):
    out = np.empty((n_rows, len(names)), np.float32)
    for s in range(0, n_rows, 100_000):
        e = min(s + 100_000, n_rows); X = np.asarray(src["num"][s:e]); E = np.nan_to_num(np.asarray(src["emb"][s:e], dtype=np.float32))
        for j, n in enumerate(names):
            if n.startswith("latent_"):
                p, q = int(n[8]), int(n[11])
                out[s:e, j] = (E[:, UI[p]*32:(UI[p]+1)*32] * E[:, VI[q]*32:(VI[q]+1)*32]).sum(1) + X[:, col[f"feature{33+p}"]] + X[:, col[f"feature{47+q}"]]
            else: out[s:e, j] = X[:, col[n]]
    return out


Tr = cols(_tr, N); Te = cols(_te, len(_te["num"])); F = 1_150_000
res = {}
for tag, ref, Q in (("V2_vs_fit", Tr[:F], Tr[F:]), ("test_vs_train", Tr, Te)):
    lo, hi = np.nanmin(ref, 0), np.nanmax(ref, 0); q1, q99 = np.nanquantile(ref, 0.005, 0), np.nanquantile(ref, 0.995, 0)
    out = (Q < lo) | (Q > hi); tl = (Q < q1) | (Q > q99)
    res[tag] = dict(n=len(Q), any_outside=float(out.any(1).mean()), any_tail05=float(tl.any(1).mean()),
                    per_feat_outside={n: float(out[:, j].mean()) for j, n in enumerate(names) if out[:, j].mean() > 0})
    print(tag, f"rows {len(Q)}: any outside range {res[tag]['any_outside']:.5f}, any in 0.5% tails {res[tag]['any_tail05']:.4f}")
    print("   per feature outside >0:", {k: round(v, 5) for k, v in res[tag]["per_feat_outside"].items()})
json.dump(res, open("work/monotone/results/test_range.json", "w"), indent=1)
