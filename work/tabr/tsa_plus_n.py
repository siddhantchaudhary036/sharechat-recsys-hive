"""V2 check (CPU, writes nothing but a JSON): what N1b A / B and N2 fw54 add on top of timescreen's TS_A composition.
Rebuilds TS_A's legs with work/timescreen/blends.py's own loaders (exec'd up to its candidate loop)."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score as A
ROOT = Path(__file__).resolve().parents[2]
src = (ROOT / "work/timescreen/blends.py").read_text(encoding="utf-8").split("blocks = np.array_split")[0]
src = src.replace('ROOT = Path(__file__).resolve().parents[2]', f'ROOT = Path(r"{ROOT}")')
g = {"__name__": "tsa"}; exec(compile(src, "blends.py", "exec"), g)
V, yv, C, eqb = g["V"], g["yv"], g["C"], g["eqb"]
ts = C["B6_swap_ourxgb_for_new"]                       # = TS_A (B6 incl. dart; LOG 18:50)
blocks = np.array_split(np.arange(len(yv)), 8)
V["n1b_A"] = np.load(ROOT / "out/tabr/n1b/V2/A_past_va.npy").astype(np.float64)
V["n1b_B"] = np.load(ROOT / "out/tabr/n1b/V2/B_pastH_va.npy").astype(np.float64)
V["n2_fw54"] = np.mean([np.load(ROOT / f"out/tabr/n2/V2/fw54_s{s}_va.npy").astype(np.float64) for s in (0, 1)], 0)
ref = eqb(ts, V); a0 = A(yv, ref); b0 = [A(yv[b], ref[b]) for b in blocks]
out = {"TS_A_legs": ts, "TS_A_v2": a0}
print(f"TS_A ({len(ts)} legs) V2 {a0:.6f}")
for name, extra in (("+A", ["n1b_A"]), ("+B", ["n1b_B"]), ("+A+B", ["n1b_A", "n1b_B"]), ("+fw54", ["n2_fw54"]),
                    ("+A+B+fw54", ["n1b_A", "n1b_B", "n2_fw54"]), ("+A+fw54", ["n1b_A", "n2_fw54"])):
    p = eqb(ts + extra, V); d = A(yv, p) - a0; bp = sum(A(yv[b], p[b]) > s for b, s in zip(blocks, b0))
    out[name] = dict(d=d, blocks=int(bp)); print(f"  TS_A {name:12s} {d:+.6f}  ({bp}/8)")
(ROOT / "work/tabr/results/tsa_plus_n.json").write_text(json.dumps(out, indent=1, default=float))
