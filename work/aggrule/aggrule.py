"""Sam's report idea 1: row-local aggregation rules over TS_A's 22 legs. CPU, V2 only, no submission files written.
Each rule uses only one row's 22 leg outputs (no cross-row ranks, no test statistics, no fitted weights).
Rule picked on h1 only, judged on h2 + 8 V2 time blocks. Reference = probability mean (TS_A, V2 0.84184).
  python work/aggrule/aggrule.py     -> work/aggrule/results/aggrule.json
"""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score as A

ROOT = Path(__file__).resolve().parents[2]
src = (ROOT / "work/timescreen/blends.py").read_text().split("if S1: C[\"ref_S1_all19\"] = S1")[0]
g = {"__file__": str(ROOT / "work/timescreen/blends.py"), "__name__": "x"}; exec(compile(src, "blends.py", "exec"), g)
V, C, yv, H = g["V"], g["C"], g["yv"], g["H"]
legs = C["B6_swap_ourxgb_for_new"]; assert len(legs) == 22, len(legs)   # = TS_A (B6 incl. dart)
P = np.clip(np.column_stack([V[l] for l in legs]), 1e-7, 1 - 1e-7)      # (387638, 22)
N = len(yv); h1, h2 = slice(0, H), slice(H, N); blocks = np.array_split(np.arange(N), 8)
Z = np.log(P / (1 - P)); Ps = np.sort(P, axis=1)

R = {}
for p in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0): R[f"power p={p:g}"] = np.mean(P ** p, 1) ** (1 / p)
R["geometric (p->0)"] = np.exp(np.mean(np.log(P), 1))
R["logit mean"] = np.mean(Z, 1)
R["trim 1 each end"] = Ps[:, 1:-1].mean(1)
R["trim 2 each end"] = Ps[:, 2:-2].mean(1)
R["median"] = np.median(P, 1)
R["noisy-or 1-prod(1-p)^(1/n)"] = 1 - np.exp(np.mean(np.log1p(-P), 1))   # power mean on 1-p (diagnostic)
ref = R["power p=1"]
auc = lambda s, m: A(yv[m], s[m])
rb = dict(v2=auc(ref, slice(None)), h1=auc(ref, h1), h2=auc(ref, h2), blk=[auc(ref, b) for b in blocks])
out = {"legs": legs, "ref_prob_mean": rb, "rules": {}}
print(f"ref prob mean (TS_A): V2 {rb['v2']:.5f} h1 {rb['h1']:.5f} h2 {rb['h2']:.5f}")
print(f"{'rule':30s} {'V2':>8s} {'dV2':>9s} {'dh1':>9s} {'dh2':>9s} {'blk+':>5s}")
for k, s in R.items():
    r = dict(v2=auc(s, slice(None)), h1=auc(s, h1), h2=auc(s, h2))
    r["dv2"], r["dh1"], r["dh2"] = r["v2"] - rb["v2"], r["h1"] - rb["h1"], r["h2"] - rb["h2"]
    r["blk_d"] = [auc(s, b) - x for b, x in zip(blocks, rb["blk"])]; r["blk_pos"] = int(sum(d > 0 for d in r["blk_d"]))
    out["rules"][k] = r
    print(f"{k:30s} {r['v2']:.5f} {r['dv2']:+.6f} {r['dh1']:+.6f} {r['dh2']:+.6f} {r['blk_pos']:4d}/8")

# fine p sweep (power mean), diagnostic for the shape of the curve
print("\npower-mean p sweep:")
out["p_sweep"] = {}
for p in (0.75, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0):
    s = np.mean(P ** p, 1) ** (1 / p)
    d = (auc(s, h1) - rb["h1"], auc(s, h2) - rb["h2"]); out["p_sweep"][p] = d
    print(f"  p={p:<5g} dh1 {d[0]:+.6f} dh2 {d[1]:+.6f}")

cand = [k for k in R if k != "power p=1" and not k.startswith("noisy")]
pick = max(cand, key=lambda k: out["rules"][k]["dh1"]); r = out["rules"][pick]
gate = r["dh1"] > 0 and r["dh2"] >= 3e-5 and r["blk_pos"] >= 6
out["h1_pick"] = pick; out["gate_pass"] = bool(gate)
print(f"\nh1 pick: {pick} | dh1 {r['dh1']:+.6f} dh2 {r['dh2']:+.6f} blocks {r['blk_pos']}/8 "
      f"{[round(x, 6) for x in r['blk_d']]} -> {'PASS' if gate else 'FAIL'}")
(ROOT / "work/aggrule/results/aggrule.json").write_text(json.dumps(out, indent=1, default=float))
