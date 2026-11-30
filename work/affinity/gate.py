"""Blend gate for the affinity leg (CPU, V2 only). TS_A = B6_swap_ourxgb_for_new (22 legs, V2 0.84184), loaded through
work/timescreen/blends.py (exec'd without its write section, as segment_audit.py does).
Leg `aff` = probability mean of out/affinity/scaff_<src>_s*_v2.npy. Reports solo (vs paired stablecore seeds) and
equal-mean blends: TS_A + aff (23 legs) and TS_A with `stablecore` swapped for `aff`.
  python work/affinity/gate.py [src=v2]
"""
import glob, json, os, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score as A

ROOT = Path(__file__).resolve().parents[2]; src_tag = sys.argv[1] if len(sys.argv) > 1 else "v2"
code = (ROOT / "work/timescreen/blends.py").read_text().split("if S1: C[\"ref_S1_all19\"] = S1")[0]
g = {"__file__": str(ROOT / "work/timescreen/blends.py"), "__name__": "x"}; exec(compile(code, "blends.py", "exec"), g)
V, C, yv, H = g["V"], g["C"], g["yv"], g["H"]; ts = C["B6_swap_ourxgb_for_new"]; assert len(ts) == 22, len(ts)
blocks = np.array_split(np.arange(len(yv)), 8)
def sc(p): return dict(v2=A(yv, p), h1=A(yv[:H], p[:H]), h2=A(yv[H:], p[H:]), blk=[A(yv[b], p[b]) for b in blocks])
files = sorted(glob.glob(str(ROOT / f"out/affinity/{os.environ.get("PFX", "scaff")}_{src_tag}_s*_v2.npy"))); assert files
seeds = [int(Path(f).stem.split("_s")[-1].split("_")[0]) for f in files]
aff = np.mean([np.load(f).astype(np.float64) for f in files], 0)
ctl_files = [ROOT / f"out/timescreen/chow/stablecore_s{s}_v2.npy" for s in seeds]
out = {"files": [Path(f).name for f in files], "solo": {}, "blend": {}}
if all(f.exists() for f in ctl_files):
    ctl = np.mean([np.load(f).astype(np.float64) for f in ctl_files], 0); a, c = sc(aff), sc(ctl)
    out["solo"] = dict(aff=a, paired_stablecore=c, d=a["v2"] - c["v2"], dh1=a["h1"] - c["h1"], dh2=a["h2"] - c["h2"],
                       blk_pos=int(sum(x > y for x, y in zip(a["blk"], c["blk"]))))
    print(f"solo aff {a['v2']:.5f} vs paired stablecore {c['v2']:.5f}: d {out['solo']['d']:+.5f} h1 {out['solo']['dh1']:+.5f} "
          f"h2 {out['solo']['dh2']:+.5f} blocks+ {out['solo']['blk_pos']}/8")
V["aff"] = aff; ref = sc(sum(V[l] for l in ts) / 22); out["blend"]["TS_A"] = ref
print(f"TS_A {ref['v2']:.5f} h1 {ref['h1']:.5f} h2 {ref['h2']:.5f}")
for name, legs in (("TS_A+aff", ts + ["aff"]), ("TS_A_swap_stablecore_for_aff", [l if l != "stablecore" else "aff" for l in ts])):
    p = sum(V[l] for l in legs) / len(legs); r = sc(p)
    r.update(d=r["v2"] - ref["v2"], dh1=r["h1"] - ref["h1"], dh2=r["h2"] - ref["h2"], blk_pos=int(sum(x > y for x, y in zip(r["blk"], ref["blk"]))))
    out["blend"][name] = r
    print(f"{name:30s} {r['v2']:.5f} d {r['d']:+.6f} h1 {r['dh1']:+.6f} h2 {r['dh2']:+.6f} blocks+ {r['blk_pos']}/8")
(ROOT / f"work/affinity/results/gate_{os.environ.get("PFX", "scaff")}_{src_tag}.json").write_text(json.dumps(out, indent=1))
