"""CPU evaluation of the N1b V2 run (equal weights only; Caruana is banned) + the report's pass table.

Reads (after downloading from bruno sid-sharechat:/tabr2/n1b/V2 unless --no-download):
  summary_v2.json / summary_armC.json, {arm}_va.npy, ph_{arm}_{L*}.npy, step0_prune_{L*}.npy, v2_video_k10_sim.npy.
Pools exactly as work/tabr/eqmean_check.py: sub19 = the public-best composition (V2 0.841745). Candidates enter as
sub19 - tabr2 + cand (the recommended composition), and sub19 + cand. N1 at the same horizon = the shipped N1's saved
prune boosters (step0), a proxy (N1's own V2 booster was not saved).
Per candidate and horizon key (L0, L12, L24, L36, L36w23): solo AUC, delta vs ctrl XGB (constant across L), equal-mean
deltas, 8-block sign count, video-sim quintile deltas; paired row-bootstrap SE of slopes L36 - L0.
Usage: python work/tabr/n1b_eval.py [--no-download] [--dir out/tabr/n1b/V2]
"""
import argparse, glob, json, os, subprocess
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument("--no-download", action="store_true"); ap.add_argument("--dir", default="out/tabr/n1b/V2")
ap.add_argument("--boot", type=int, default=200); args = ap.parse_args()
DIR = ROOT / args.dir; DIR.mkdir(parents=True, exist_ok=True)
KEYS = ["L0", "L12", "L24", "L36", "L36w23"]
if not args.no_download:
    env = {**os.environ, "MODAL_PROFILE": os.environ.get("N1B_PROFILE", "modal-acct-k"), "PYTHONIOENCODING": "utf-8"}
    ls = subprocess.run(["modal", "volume", "ls", "sid-sharechat", "tabr2/n1b/V2"], env=env, capture_output=True, text=True).stdout.split()
    for f in ls:
        b = f.split("/")[-1]
        if b.endswith(".json") or b.endswith("_va.npy") or b.startswith("ph_A") or b.startswith("ph_B") or b.startswith("ph_C") \
                or b.startswith("step0_prune_") or b == "v2_video_k10_sim.npy":
            subprocess.run(["modal", "volume", "get", "--force", "sid-sharechat", f, str(DIR)], env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

SPEC = json.loads((ROOT / "work/merge/legs.json").read_text())
y = np.load(ROOT / "out/sid/y.npy").astype(np.int8); S0 = 1_150_000; CUT = 1_343_819; yv = y[S0:]; NV = len(yv)
BLOCKS = np.array_split(np.arange(NV), 8)
logit = lambda p: np.log(np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6) / (1 - np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)))
sig = lambda z: 1 / (1 + np.exp(-z))


def leg(name):
    zs, ws = [], []
    for pat, w in SPEC[name]["fold"]:
        for p in sorted(ROOT.glob(pat.format(f="V2"))): zs.append(logit(np.load(p))); ws.append(w)
    return sig(sum(w * z for w, z in zip(ws, zs)) / sum(ws)) if zs else None


sub19_names = ["xgb", "cb", "nn", "tf", "d3_101", "lgb31ord", "mini101", "miniraw101", "minitop250", "corrected_d5",
               "corrected_d8", "corrected_cat", "tabm_ple", "tabm_ple32", "tabm_rawple", "tabm_raw42", "tabm_raw48", "tabr2"]
L = {k: leg(k) for k in sub19_names}
sub19 = {**L, "realmlp": np.load(ROOT / "out/realmlp/runs/v2_r2_ep24/va_pred.npy").astype(np.float64)}
base_sum = np.sum(np.stack(list(sub19.values())), 0); nb = len(sub19)
ctrl = np.load(ROOT / "out/tabr/n1/V2/ctrl_va.npy").astype(np.float64)
pm_sub19 = base_sum / nb; pm_minus = (base_sum - sub19["tabr2"]) / (nb - 1)


def comps(p):          # equal-prob means: (sub19 - tabr2 + cand), (sub19 + cand)
    return (base_sum - sub19["tabr2"] + p) / nb, (base_sum + p) / (nb + 1)


def auc_all_blocks(p, rows=None):
    r = np.arange(NV) if rows is None else rows
    return roc_auc_score(yv[r], p[r]), [roc_auc_score(yv[b], p[b]) for b in BLOCKS] if rows is None else None


def load_cand():
    C = {}
    for f in sorted(glob.glob(str(DIR / "step0_prune_*.npy"))):
        C.setdefault("N1prune", {})[Path(f).stem.split("_")[-1]] = np.load(f).astype(np.float64)
    for js in sorted(glob.glob(str(DIR / "*.json"))):
        arm = Path(js).stem
        if arm.startswith("summary"): continue
        d = {"L0": np.load(DIR / f"{arm}_va.npy").astype(np.float64)}
        for k in KEYS[1:]:
            fp = DIR / f"ph_{arm}_{k}.npy"
            if fp.exists(): d[k] = np.load(fp).astype(np.float64)
        C[arm] = d
    return C


C = load_cand(); assert C, f"no candidate preds in {DIR}"
a_ctrl = roc_auc_score(yv, ctrl); a_sub19 = roc_auc_score(yv, pm_sub19); a_minus = roc_auc_score(yv, pm_minus)
blk_sub19 = [roc_auc_score(yv[b], pm_sub19[b]) for b in BLOCKS]
res = dict(ref=dict(ctrl=a_ctrl, sub19=a_sub19, sub19_minus_tabr2=a_minus), cand={})
vsim = np.load(DIR / "v2_video_k10_sim.npy") if (DIR / "v2_video_k10_sim.npy").exists() else None
for cand, d in C.items():
    rc = {}
    for k, p in d.items():
        swap, add = comps(p)
        e = dict(solo=roc_auc_score(yv, p), d_ctrl=roc_auc_score(yv, p) - a_ctrl,
                 eq_swap_tabr2=roc_auc_score(yv, swap) - a_sub19, eq_add=roc_auc_score(yv, add) - a_sub19)
        bs = [roc_auc_score(yv[b], swap[b]) - s for b, s in zip(BLOCKS, blk_sub19)]; e["eq_swap_blocks_pos"] = int(sum(x > 0 for x in bs))
        if vsim is not None and k in ("L0", "L36"):
            ok = np.isfinite(vsim); qs = np.nanquantile(vsim[ok], [0, .2, .4, .6, .8, 1.0])
            e["quintile_d_ctrl"] = [float(roc_auc_score(yv[m], p[m]) - roc_auc_score(yv[m], ctrl[m]))
                                    for m in [ok & (vsim >= qs[i]) & (vsim <= qs[i + 1]) for i in range(5)]]
        rc[k] = e
    res["cand"][cand] = rc

# paired bootstrap SE of slopes (L36 - L0) for solo d_ctrl and eq_swap, per candidate, and of the difference vs N1prune
rng = np.random.default_rng(0); B = args.boot
def slope_boot(d):
    if not ("L0" in d and "L36" in d): return None
    s0, s36 = comps(d["L0"])[0], comps(d["L36"])[0]; out = []
    for _ in range(B):
        r = rng.integers(0, NV, NV)
        out.append([(roc_auc_score(yv[r], d["L36"][r]) - roc_auc_score(yv[r], d["L0"][r])),
                    (roc_auc_score(yv[r], s36[r]) - roc_auc_score(yv[r], s0[r]))])
    return np.array(out)
boots = {c: slope_boot(d) for c, d in C.items()}
for c, bt in boots.items():
    if bt is None: continue
    rc = res["cand"][c]; rc["slope"] = dict(solo=rc["L36"]["solo"] - rc["L0"]["solo"], solo_se=float(bt[:, 0].std()),
                                           eq=rc["L36"]["eq_swap_tabr2"] - rc["L0"]["eq_swap_tabr2"], eq_se=float(bt[:, 1].std()))

# pass table (report section 'A paired pseudo-horizon fold')
summ = {}
for f in ("summary_v2.json", "summary_armC.json"):
    if (DIR / f).exists(): summ.update(json.load(open(DIR / f)))
N1_SOLO = 0.84073; n1 = res["cand"].get("N1prune")
def checks(c):
    rc = res["cand"][c]; out = {}
    out["solo_L0>=N1(0.84073)-0.0001"] = rc["L0"]["solo"] >= N1_SOLO - 0.0001
    out["eq_swap_L0>=0 & >=5/8 blocks"] = rc["L0"]["eq_swap_tabr2"] >= 0 and rc["L0"]["eq_swap_blocks_pos"] >= 5
    if n1 and "slope" in rc and "slope" in n1:
        diff = rc["slope"]["eq"] - n1["slope"]["eq"]; se = (rc["slope"]["eq_se"] ** 2 + n1["slope"]["eq_se"] ** 2) ** 0.5
        out["slope flatter than N1 by >2 SE"] = bool(diff > 2 * se); out["_slope_diff/se"] = round(diff / (se or 1e-9), 2)
    for k in ("L24", "L36"):
        if n1 and k in rc and k in n1:
            out[f"eq_swap_{k}>N1 & >0"] = rc[k]["eq_swap_tabr2"] >= n1[k]["eq_swap_tabr2"] and rc[k]["eq_swap_tabr2"] > 0
    rule = "A" if c.startswith("A") else ("B" if c.startswith("B") else None)
    if rule and f"shift_{rule}" in summ:
        out["shift<=0.01SD"] = all(abs(v["shift_sd"]) <= 0.01 for v in summ[f"shift_{rule}"].values())
    return out
res["pass"] = {c: checks(c) for c in res["cand"] if c != "N1prune"}
if "A_past" in res["cand"] and "B_pastH" in res["cand"]:
    pa, pb = res["pass"]["A_past"], res["pass"]["B_pastH"]
    res["choose_B"] = bool(pb.get("slope flatter than N1 by >2 SE", False) and all(pb.get(f"eq_swap_{k}>N1 & >0", False) for k in ("L24", "L36"))
                           and res["cand"]["B_pastH"]["L0"]["solo"] >= res["cand"]["A_past"]["L0"]["solo"] - 0.0001)
if n1:
    res["step0_drop_N1_tonight"] = any(n1[k]["eq_swap_tabr2"] <= 0 for k in ("L24", "L36") if k in n1)
(ROOT / "work/tabr/results/n1b_eval.json").write_text(json.dumps(res, indent=1, default=float))

print(f"ctrl {a_ctrl:.5f} | sub19 {a_sub19:.6f} | sub19-tabr2 {a_minus:.6f}")
for c, rc in res["cand"].items():
    print(f"\n{c}:  key | solo | d_ctrl | eq(sub19-tabr2+c) d | blocks+ | eq(sub19+c) d")
    for k in KEYS:
        if k in rc:
            e = rc[k]; print(f"   {k:7s} {e['solo']:.5f} {e['d_ctrl']:+.5f} {e['eq_swap_tabr2']:+.6f} {e['eq_swap_blocks_pos']}/8 {e['eq_add']:+.6f}")
    if "slope" in rc: print(f"   slope L36-L0: solo {rc['slope']['solo']:+.5f} (se {rc['slope']['solo_se']:.5f})  eq {rc['slope']['eq']:+.6f} (se {rc['slope']['eq_se']:.6f})")
    if "quintile_d_ctrl" in rc.get("L0", {}): print("   quintile d_ctrl L0:", [round(x, 5) for x in rc["L0"]["quintile_d_ctrl"]])
for c, p in res.get("pass", {}).items(): print("PASS TABLE", c, p)
if "choose_B" in res: print("choose B over A:", res["choose_B"])
if "step0_drop_N1_tonight" in res: print("STEP 0 -> drop N1 from tonight's blends:", res["step0_drop_N1_tonight"])
