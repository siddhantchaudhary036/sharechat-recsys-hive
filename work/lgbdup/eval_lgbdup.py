"""Score the LightGBM copy-column twins (lgb31ord on caches with 0 / 1 / 2 extra copies of feature54, same container
recipe, chow lgb-dup54): V2 solo, h1 / h2, 8 blocks, paired vs c0 (plain, same hardware) and vs Arsen's original; then the
swap of lgb31ord inside FINAL23b's 23-leg equal probability mean (V2 legs rebuilt as in work/final22/build_final22.py).
  python work/lgbdup/eval_lgbdup.py   -> work/lgbdup/eval_lgbdup.json
"""
import contextlib, io, json, runpy
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score as A
ROOT = Path(__file__).resolve().parents[2]
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(str(ROOT / "work/timescreen/blends.py"))
V, yv, H = g["V"], g["yv"], g["H"]
V["n1bA"] = np.load(ROOT / "out/timescreen/n1b/A_past_va.npy").astype(np.float64)
for k, ss in (("fw54", (0, 1)), ("A_fw54", (0, 1, 2)), ("B_fw54", (0, 1, 2))):
    V[k] = np.mean([np.load(ROOT / f"out/tabr/n2/V2/{k}_s{s}_va.npy").astype(np.float64) for s in ss], 0)
legs = json.load(open(ROOT / "work/final22/final23b.json"))["legs"]; assert len(legs) == 23 and "lgb31ord" in legs
mean = lambda P: sum(P.get(l, V[l]) for l in legs) / len(legs)
base = mean({}); a0 = A(yv, base); print(f"FINAL23b V2 rebuild {a0:.6f} (file record 0.841926)")
blocks = np.array_split(np.arange(len(yv)), 8)
st = lambda p: dict(v2=A(yv, p), h1=A(yv[:H], p[:H]), h2=A(yv[H:], p[H:]), blk=[A(yv[b], p[b]) for b in blocks])
P = {v: np.load(ROOT / f"out/lgbdup/lgb31ord_{v}/predictions/lgb31ord_{v}_valid.npy").astype(np.float64)
     for v in ("c0", "c1", "c2") if (ROOT / f"out/lgbdup/lgb31ord_{v}/predictions/lgb31ord_{v}_valid.npy").exists()}
res = {"final23b_v2": a0, "orig": st(V["lgb31ord"])}
print(f"orig lgb31ord {res['orig']['v2']:.5f}")
for v, p in P.items():
    assert len(p) == len(yv); s = st(p); r = dict(solo=s)
    for ref_name, ref in (("c0", P.get("c0")), ("orig", V["lgb31ord"])):
        if ref is None or (ref_name == "c0" and v == "c0"): continue
        t = st(ref); r[f"d_vs_{ref_name}"] = {k: s[k] - t[k] for k in ("v2", "h1", "h2")}
        r[f"blk_up_vs_{ref_name}"] = int(sum(x > y for x, y in zip(s["blk"], t["blk"])))
    bp = mean({"lgb31ord": p}); r["swap_vs_final23b"] = A(yv, bp) - a0
    r["swap_h1"] = A(yv[:H], bp[:H]) - A(yv[:H], base[:H]); r["swap_h2"] = A(yv[H:], bp[H:]) - A(yv[H:], base[H:])
    r["swap_blocks_up"] = int(sum(A(yv[b], bp[b]) > A(yv[b], base[b]) for b in blocks))
    if "c0" in P and v != "c0":
        bc = mean({"lgb31ord": P["c0"]}); r["swap_paired_vs_c0"] = A(yv, bp) - A(yv, bc)
    res[v] = r
    print(v, f"solo {s['v2']:.5f} h1 {s['h1']:.5f} h2 {s['h2']:.5f}", {k: (round(x["v2"], 6) if isinstance(x, dict) and "v2" in x else x) for k, x in r.items() if k != "solo"})
(ROOT / "work/lgbdup/eval_lgbdup.json").write_text(json.dumps(res, indent=1, default=float))
