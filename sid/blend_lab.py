"""CatBoost-next-to-XGB blend lab + embedding pass (sid/PLAN_catboost_blend.md). Modal modal-acct-b, ONE L4 at a time.
  python sid/blend_lab.py setup                  CPU: deploy + new feature blocks on the 4 folds
  python sid/blend_lab.py run <step> [folds]     one GPU container for the step's configs (default folds K3,V2)
  python sid/blend_lab.py report <step>          tables from saved results
State/spend: out/sid/blend_lab_state.json."""
import os, sys, json, time, hashlib, subprocess
os.environ["MODAL_PROFILE"] = "modal-acct-b"; os.environ["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"
os.environ["PYTHONIOENCODING"] = "utf-8"
from pathlib import Path
import numpy as np, modal

ROOT = Path(r"~\Downloads\ML-Competitions\sharechat-recsys")
STATE = ROOT / "out/sid/blend_lab_state.json"; BUDGET = 5.0
RATE_GPU = 0.80 + 4 * 0.047 + 48 * 0.008; RATE_CPU = 16 * 0.047 + 128 * 0.008
FOLDS = ["K1", "V1", "K3", "V2"]; SCREEN = ["K3", "V2"]
XGB = json.loads((ROOT / "out/sid/greedy_state.json").read_text())["champion"]["cfg"]   # greedy champion 0.83988
EMB_DIMS = XGB["drop"]
NEW_BLOCKS = ["cat_codes_usable", "emb_pca", "emb_km", "emb_km_te", "emb_xstats"]

def key(c):
    ks = ["model", "blocks", "drop", "params", "cb_params", "lr", "seeds", "rounds", "es", "half_life_h"]
    return hashlib.md5(json.dumps({k: c.get(k) for k in ks}, sort_keys=True, default=str).encode()).hexdigest()[:8]

def xgb_key():   # must equal greedy.py's cfg_key for the champion (its results already sit on the volume)
    c = dict(XGB); c.setdefault("seeds", [0, 1])
    ks = ["blocks", "drop", "params", "lr", "seeds", "half_life_h", "monotone", "augment", "finetune", "feature_weights", "rounds", "es"]
    return hashlib.md5(json.dumps({k: c.get(k) for k in ks}, sort_keys=True, default=str).encode()).hexdigest()[:8]
HX = xgb_key()

CB0 = dict(model="cb", blocks=list(XGB["blocks"]), drop=EMB_DIMS, seeds=[0], lr=0.08, rounds=4000, es=150, blend_ref=HX)
def cbv(**kw):
    c = dict(CB0); c.update(kw); return c
def xgbv(*blocks):
    c = dict(XGB); c["blocks"] = list(XGB["blocks"]) + list(blocks); c["seeds"] = [0, 1]; return c

STEPS = {
    # step 1: save the XGB champion's fold models + CatBoost baseline on the same features
    "s1": {"xgb_save": dict(XGB, seeds=[0, 1], save_model=True), "cb_base": cbv()},
    # step 2: embedding pass on XGB (one block each vs the champion)
    "s2": {"x_km_te": xgbv("emb_km_te"), "x_pca": xgbv("emb_pca"), "x_xstats": xgbv("emb_xstats")},
    # step 3: CatBoost diversity screens (one change each vs cb_base), judged by the blend
    "s3": {"cb_cats": cbv(blocks=list(XGB["blocks"]) + ["cat_codes_usable"]),
           "cb_km": cbv(blocks=list(XGB["blocks"]) + ["emb_km"]),
           "cb_raw": cbv(drop=[]),
           "cb_d6": cbv(cb_params={"depth": 6}), "cb_d10": cbv(cb_params={"depth": 10})},
    # step 3b: the ID categoricals de-correlate CatBoost (corr 0.936) but overfit (44 trees): no category crosses, slower LR
    "s3b": {"cb_cats_c1": cbv(blocks=list(XGB["blocks"]) + ["cat_codes_usable"], cb_params={"max_ctr_complexity": 1}),
            "cb_cats_c1_lr03": cbv(blocks=list(XGB["blocks"]) + ["cat_codes_usable"], cb_params={"max_ctr_complexity": 1}, lr=0.03)},
    # step 4: lr 0.03 was the lever: is it LR alone, and does the raw-embedding view (lowest corr) stack with it?
    "s4": {"cb_lr03": cbv(lr=0.03),
           "cb_raw_lr03": cbv(drop=[], lr=0.03),
           "cb_cats_c1_raw_lr03": cbv(blocks=list(XGB["blocks"]) + ["cat_codes_usable"], drop=[], cb_params={"max_ctr_complexity": 1}, lr=0.03),
           "x_pca_kmte": xgbv("emb_pca", "emb_km_te")},
}
# step 5: 4-fold confirmation of the screen winners (run on K1,V1; K3,V2 already on the volume, same keys)
STEPS["s5"] = {k: STEPS[s][k] for s, k in [("s4", "x_pca_kmte"), ("s2", "x_pca"), ("s3b", "cb_cats_c1_lr03"), ("s4", "cb_lr03")]}

def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {"spend": [], "notes": []}
def spent(st): return sum(x["usd"] for x in st["spend"])

vol = modal.Volume.from_name("sid-sharechat")
def vj(p):
    try: return json.loads(b"".join(vol.read_file(p)))
    except Exception: return None

def setup():
    st = load_state()
    r = subprocess.run([sys.executable, "-m", "modal", "deploy", "sid_xgb_modal.py"], cwd=ROOT / "sid", env=os.environ,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(r.stdout[-200:], r.stderr[-400:]); assert r.returncode == 0
    for f in FOLDS:     # one CPU container at a time
        t = time.time(); res = modal.Function.from_name("sid-xgb", "build_features").spawn(f, NEW_BLOCKS).get(timeout=3 * 3600)
        mins = (time.time() - t) / 60; st["spend"].append({"what": f"build {f}", "usd": mins / 60 * RATE_CPU})
        print(f"features {f}: {res['built']} ({mins:.1f} min)", flush=True)
    STATE.write_text(json.dumps(st, indent=1)); print(f"spend so far ${spent(st):.2f}")

def workspace_idle():
    r = subprocess.run(["modal", "container", "list", "--json"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=os.environ)
    try: n = len(json.loads(r.stdout))
    except Exception: print("cannot read container list"); return False
    if n: print(f"WORKSPACE BUSY ({n} containers), not launching")
    return n == 0

def run(step, folds):
    st = load_state()
    if spent(st) > BUDGET - 0.4: print(f"BUDGET STOP: spent ${spent(st):.2f} of ${BUDGET}"); return
    cfgs = STEPS[step]; by_fold = {f: [] for f in folds}
    for lab, c in cfgs.items():
        h = HX if lab == "xgb_save" else key(c)
        for f in folds: by_fold[f].append(dict(c, name=f"{h}__{f}", wave="CV", scheme=f))
    if not workspace_idle(): sys.exit(1)
    print(f"{time.strftime('%H:%M:%S')} ONE L4 container: step {step}, folds {folds}, {sum(map(len, by_fold.values()))} runs", flush=True)
    res = modal.Function.from_name("sid-xgb", "train_cv").spawn(folds, by_fold).get(timeout=12 * 3600)
    usd = res["total_min"] / 60 * RATE_GPU; st["spend"].append({"what": f"{step} {folds}", "usd": usd})
    STATE.write_text(json.dumps(st, indent=1))
    print(f"container {res['total_min']:.1f} min ≈ ${usd:.2f}; total spend ${spent(st):.2f} / ${BUDGET}")
    report(step, folds)

def report(step, folds=None):
    folds = folds or SCREEN; cfgs = STEPS[step]
    ref = {f: vj(f"results/CV/{HX}__{f}.json") for f in folds}
    print(f"\nXGB champion ({HX}) fold AUC: " + ", ".join(f"{f} {ref[f]['auc']:.5f}" for f in folds if ref[f]))
    for lab, c in cfgs.items():
        if lab == "xgb_save": continue
        h = key(c); rs = {f: vj(f"results/CV/{h}__{f}.json") for f in folds}
        if any(not r or r.get("status") != "ok" for r in rs.values()):
            print(f"{lab}: missing/failed", [f for f in folds if not rs[f] or rs[f].get("status") != "ok"],
                  str((rs[folds[0]] or {}).get("error", ""))[-500:]); continue
        a = np.array([rs[f]["auc"] for f in folds]); r0 = np.array([ref[f]["auc"] for f in folds])
        if c.get("model") == "cb":
            ws = sorted(rs[folds[0]]["blend"]["blend"])
            bl = {w: np.array([rs[f]["blend"]["blend"][w] for f in folds]) for w in ws}
            # honest blend: weight picked on the OTHER folds, scored on the held-out one
            lofo = []
            for i, f in enumerate(folds):
                others = [j for j in range(len(folds)) if j != i]
                wbest = max(ws, key=lambda w: bl[w][others].mean()); lofo.append(bl[wbest][i])
            lofo = np.array(lofo); d = lofo - r0
            print(f"{lab:10s} CB AUC {a.mean():.5f} | corr(logit) {np.mean([rs[f]['blend']['pearson_logit'] for f in folds]):.4f} "
                  f"spearman {np.mean([rs[f]['blend']['spearman'] for f in folds]):.4f} | blend w0.3 {bl['0.3'].mean():.5f} "
                  f"w0.5 {bl['0.5'].mean():.5f} best-w {max(ws, key=lambda w: bl[w].mean())} | honest LOFO blend {lofo.mean():.5f} "
                  f"Δ vs XGB {d.mean():+.5f} ({int((d > 0).sum())}/{len(folds)} up) | iters {np.mean([np.mean(rs[f]['best_iters']) for f in folds]):.0f}")
        else:
            d = a - r0
            print(f"{lab:10s} XGB AUC {a.mean():.5f}  Δ vs champion {d.mean():+.5f}  folds {np.round(d, 5).tolist()}  up {int((d > 0).sum())}/{len(folds)}")

# step 6: push the two CatBoost levers further (lower LR; deeper trees = lowest corr at lr .08)
CATS = list(XGB["blocks"]) + ["cat_codes_usable"]
STEPS["s6"] = {"cb_cats_c1_lr015": cbv(blocks=CATS, cb_params={"max_ctr_complexity": 1}, lr=0.015, rounds=8000, es=300),
               "cb_cats_c1_d10_lr03": cbv(blocks=CATS, cb_params={"max_ctr_complexity": 1, "depth": 10}, lr=0.03)}

# step 7: 4-fold confirmation of lr .015 (K1,V1; K3,V2 done)
STEPS["s7"] = {"cb_cats_c1_lr015": STEPS["s6"]["cb_cats_c1_lr015"]}

# step 8: LR still paying (.08 -> .03 -> .015): one more halving
STEPS["s8"] = {"cb_cats_c1_lr008": cbv(blocks=CATS, cb_params={"max_ctr_complexity": 1}, lr=0.008, rounds=16000, es=500)}

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "setup": setup()
    elif cmd == "run": run(sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else SCREEN)
    elif cmd == "report": report(sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else None)
