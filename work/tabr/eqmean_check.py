"""Equal-weight PROBABILITY-mean value of every saved TabR-family V2 pred (CPU only, no weight search).

Pools (V2 valid rows [1.15M, N); labels out/sid/y.npy):
  legs22 = every leg in work/merge/legs.json with V2 preds, loaded exactly like v2arm_check.leg()
           (multi-file leg = weighted logit mean), then sigmoid -> probability; pool = plain mean of probabilities.
  sub19  = the composition of the public-best submission 1_all_eq.csv (0.83529): ours 4 + Arsen v2 5 + Arsen v1 8
           + tabr2 + realmlp (v2_r2_ep24), V2 side built like work/merge/build_subs.py (sanity: LOG says V2 0.84174).
Per candidate: delta of ADDING it as one more equal leg, and of SWAPPING it in for tabr2 (TabR arms) or for xgb
(N1 arms, which are XGB variants); tabr2 / merge-2 tabr: delta of REMOVING them.
Deltas on all V2 rows and on V2 half 2 [1,343,819, N); sign count over 8 contiguous time blocks of V2 as a noise read.
TabR arms: logit mean over out/tabr/screen/<arm>/V2/s*_ep5_va.npy -> sigmoid. N1 arms: out/tabr/n1/V2/<arm>_va.npy.
Usage: python work/tabr/eqmean_check.py  -> work/tabr/results/eqmean_check.json
"""
import glob, json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
SPEC = json.loads((ROOT / "work/merge/legs.json").read_text())
y = np.load(ROOT / "out/sid/y.npy").astype(np.int8); S = 1_150_000; CUT = 1_343_819
yv = y[S:]; NV = len(yv); H = CUT - S
BLOCKS = np.array_split(np.arange(NV), 8)


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def sig(z): return 1 / (1 + np.exp(-z))


def leg(name):                                   # same convention as v2arm_check.leg, returned as probability
    zs, ws = [], []
    for pat, w in SPEC[name]["fold"]:
        for p in sorted(ROOT.glob(pat.format(f="V2"))): zs.append(logit(np.load(p))); ws.append(w)
    return sig(sum(w * z for w, z in zip(ws, zs)) / sum(ws)) if zs else None


def arm(name):
    fs = sorted(glob.glob(str(ROOT / f"out/tabr/screen/{name}/V2/s*_ep5_va.npy"))); assert fs, name
    return sig(np.mean([logit(np.load(f)) for f in fs], 0)), len(fs)


def scores(p):
    return dict(all=roc_auc_score(yv, p), h2=roc_auc_score(yv[H:], p[H:]),
                blocks=[roc_auc_score(yv[b], p[b]) for b in BLOCKS])


def delta(a, b):                                 # b - a
    db = [x - w for w, x in zip(a["blocks"], b["blocks"])]
    return dict(d_all=b["all"] - a["all"], d_h2=b["h2"] - a["h2"], blocks_pos=int(sum(d > 0 for d in db)),
                auc_all=b["all"], auc_h2=b["h2"])


def pmean(P): return np.mean(np.stack(list(P.values())), 0)


L = {k: leg(k) for k in SPEC}; L = {k: v for k, v in L.items() if v is not None and len(v) == NV}
rm = ROOT / "out/realmlp/runs/v2_r2_ep24/va_pred.npy"
sub19_names = ["xgb", "cb", "nn", "tf", "d3_101", "lgb31ord", "mini101", "miniraw101", "minitop250", "corrected_d5",
               "corrected_d8", "corrected_cat", "tabm_ple", "tabm_ple32", "tabm_rawple", "tabm_raw42", "tabm_raw48",
               "tabr2"]
POOLS = {"legs22": dict(L)}
if rm.exists():
    POOLS["sub19"] = {**{k: L[k] for k in sub19_names}, "realmlp": np.load(rm).astype(np.float64)}

CAND = {}
for a in ["A3", "B0_ctrl", "B1_resid", "B1b_resid_init", "B2_past", "B3_cf", "B4_keyf", "C23_past_cf"]:
    CAND[a], n = arm(a)
for a in ["n1", "gate", "prune", "gate_prune"]:
    CAND["N1_" + a] = np.load(ROOT / f"out/tabr/n1/V2/{a}_va.npy").astype(np.float64)
ctrl = np.load(ROOT / "out/tabr/n1/V2/ctrl_va.npy")

out = dict(note=__doc__.split("\n")[0], rows=dict(v2=NV, h2_start=CUT), legs22=sorted(L), solo={}, pools={})
out["n1_ctrl_equals_xgb_maxdiff"] = float(np.abs(ctrl - L["xgb"]).max())
for k, p in {**{k: L[k] for k in ("tabr", "tabr2", "xgb", "nn")}, **CAND}.items():
    s = scores(p); out["solo"][k] = dict(all=s["all"], h2=s["h2"])
print("solo:", {k: round(v["all"], 5) for k, v in out["solo"].items()})

for pn, P in POOLS.items():
    base = scores(pmean(P)); r = dict(n_legs=len(P), base_all=base["all"], base_h2=base["h2"], remove={}, add={},
                                     swap={})
    zb = logit(pmean(P))
    for k in ("tabr2", "tabr"):
        if k in P: r["remove"][k] = delta(base, scores(pmean({l: v for l, v in P.items() if l != k})))
    if "tabr2" in P and "tabr" in P:
        r["remove"]["tabr2+tabr"] = delta(base, scores(pmean({l: v for l, v in P.items() if l not in ("tabr", "tabr2")})))
    for c, p in CAND.items():
        r["add"][c] = delta(base, scores(pmean({**P, c: p})))
        r["add"][c]["corr_logit_vs_pool"] = float(np.corrcoef(logit(p), zb)[0, 1])
        tgt = "xgb" if c.startswith("N1_") else "tabr2"
        if tgt in P:
            r["swap"][f"{c}->{tgt}"] = delta(base, scores(pmean({**{l: v for l, v in P.items() if l != tgt}, c: p})))
    out["pools"][pn] = r
    print(f"\n[{pn}] {len(P)} legs  base all {base['all']:.6f}  h2 {base['h2']:.6f}")
    for grp in ("remove", "add", "swap"):
        for c, d in r[grp].items():
            print(f"  {grp:6s} {c:28s} d_all {d['d_all']:+.6f}  d_h2 {d['d_h2']:+.6f}  blocks+ {d['blocks_pos']}/8")

# free extra: tabr2 (A3) epoch choice + snapshot bag, from the saved ep3/ep4/ep5 V2 preds (2 seeds each)
ep = {}
for e in (3, 4, 5):
    fs = sorted(glob.glob(str(ROOT / f"out/tabr/screen/A3/V2/s*_ep{e}_va.npy"))); ep[f"ep{e}"] = np.mean([logit(np.load(f)) for f in fs], 0)
ep["snap345"] = np.mean([ep["ep3"], ep["ep4"], ep["ep5"]], 0)
out["a3_epochs"] = {}
for k, z in ep.items():
    p = sig(z); s = scores(p); r = dict(solo_all=s["all"], solo_h2=s["h2"])
    for pn, P in POOLS.items():
        b = scores(pmean(P)); r[f"{pn}_swap_tabr2"] = delta(b, scores(pmean({**{l: v for l, v in P.items() if l != "tabr2"}, k: p})))
    out["a3_epochs"][k] = r
    print(f"A3 {k:8s} solo {s['all']:.5f} h2 {s['h2']:.5f} | " + " ".join(
        f"{pn} swap d_all {r[f'{pn}_swap_tabr2']['d_all']:+.6f}" for pn in POOLS))

(ROOT / "work/tabr/results/eqmean_check.json").write_text(json.dumps(out, indent=1))
print("\nwrote work/tabr/results/eqmean_check.json")
