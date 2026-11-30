"""3 LightGBM legs (different ID encodings + params) next to the sid XGB+pca champion; Modal CPU, ONE container at a time.
  python sid/lgb_lab.py build              CPU: missing ID blocks (cnt_core, cnt_all, te, cross_te) on the 4 folds, one at a time
  python sid/lgb_lab.py smoke [fold]       CPU: all 3 configs on a 100k/50k slice of one fold (default K3) -> timing + wiring check
  python sid/lgb_lab.py run [folds] [cfgs] CPU: full folds (default all 4, all 3 configs); resumable, checkpoint per (cfg, fold)
  python sid/lgb_lab.py report             per-config fold AUC + blend stats vs XGB
  python sid/lgb_lab.py blend              local (free) honest ensembling: XGB, CatBoost, LGB legs; weights picked leave-one-fold-out
State/spend: out/sid/lgb_lab_state.json."""
import os, sys, json, time, subprocess
os.environ["MODAL_PROFILE"] = "modal-acct-b"; os.environ["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"
os.environ["PYTHONIOENCODING"] = "utf-8"; sys.stdout.reconfigure(encoding="utf-8"); sys.stderr.reconfigure(encoding="utf-8")
from pathlib import Path
import numpy as np, modal

ROOT = Path(r"~\Downloads\ML-Competitions\sharechat-recsys")
STATE = ROOT / "out/sid/lgb_lab_state.json"; CACHE = ROOT / "out/sid/blend_preds"; CACHE.mkdir(parents=True, exist_ok=True)
FOLDS = ["K1", "V1", "K3", "V2"]; FIT = {"K1": 600_000, "V1": 800_000, "K3": 1_000_000, "V2": 1_150_000}
CFGS = ["A_native", "B_count", "C_te"]; XGB_REF, CB_REF = "1771ead8", "092d9e81"
RATE_CPU_BUILD = 16 * 0.047 + 128 * 0.008; RATE_CPU_TRAIN = 16 * 0.047 + 64 * 0.008     # $/h (Modal list prices)
BUDGET = 8.0
vol = modal.Volume.from_name("sid-sharechat")


def load_state(): return json.loads(STATE.read_text()) if STATE.exists() else {"spend": []}
def spent(st): return sum(x["usd"] for x in st["spend"])
def save_spend(st, what, mins, rate):
    st["spend"].append({"what": what, "minutes": round(mins, 1), "usd": round(mins / 60 * rate, 3)})
    STATE.write_text(json.dumps(st, indent=1)); print(f"{what}: {mins:.1f} min ≈ ${mins / 60 * rate:.2f}; total ${spent(st):.2f} / ${BUDGET}")

def vj(p):
    try: return json.loads(b"".join(vol.read_file(p)))
    except Exception: return None

MAX_CPU = 3   # Siddhant 2026-11-24 23:2x: modal-acct-b may run <= 1 GPU + <= 3 CPU containers at once (replaces 1-at-a-time)

def capacity(n_new, wait_s=300):
    """True once running containers + n_new <= MAX_CPU (any running container, GPU included, counts against the CPU cap)."""
    t0 = time.time()
    while True:
        r = subprocess.run(["modal", "container", "list", "--json"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=os.environ)
        try: n = len(json.loads(r.stdout))
        except Exception: print("cannot read container list"); return False
        if n + n_new <= MAX_CPU: return True
        if time.time() - t0 > wait_s:
            print(f"WORKSPACE FULL ({n} running + {n_new} new > {MAX_CPU}), not launching"); return False
        time.sleep(15)

def deploy():
    r = subprocess.run([sys.executable, "-m", "modal", "deploy", "sid_lgb_modal.py"], cwd=ROOT / "sid", env=os.environ,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(r.stdout[-300:], r.stderr[-600:]); assert r.returncode == 0

def build():
    st = load_state(); need = ["cnt_core", "cnt_all", "te", "cross_te"]
    todo = [f for f in FOLDS if not all(vj(f"feat/{f}/{b}.json") for b in need)]
    print("folds to build:", todo, flush=True)
    for i in range(0, len(todo), MAX_CPU):          # up to MAX_CPU CPU containers side by side
        grp = todo[i:i + MAX_CPU]
        if not capacity(len(grp)): sys.exit(1)
        t = time.time(); calls = {f: modal.Function.from_name("sid-xgb", "build_features").spawn(f, need) for f in grp}
        for f, c in calls.items():
            res = c.get(timeout=3 * 3600); print(f"features {f}: built {res['built']}", flush=True)
        save_spend(st, f"build {grp}", (time.time() - t) / 60 * len(grp), RATE_CPU_BUILD)

def train(folds, cfgs, smoke=0):
    st = load_state()
    if spent(st) > BUDGET - 1.0: print(f"BUDGET STOP: ${spent(st):.2f} of ${BUDGET}"); return
    k = min(MAX_CPU, len(folds))
    if not capacity(k): sys.exit(1)
    deploy()
    print(f"{time.strftime('%H:%M:%S')} {k} CPU container(s) (max_containers=3, one call per fold): folds {folds}, "
          f"configs {cfgs}, smoke={smoke}", flush=True)
    t = time.time(); fn = modal.Function.from_name("sid-lgb", "train_lgb")
    calls = {f: fn.spawn([f], cfgs, smoke) for f in folds}
    res = {"runs": [], "total_min": 0.0}
    for f, c in calls.items():
        r = c.get(timeout=12 * 3600); res["runs"] += r["runs"]; res["total_min"] += r["total_min"]
        print(f"  fold {f} container done: {r['total_min']:.1f} min", flush=True)
    save_spend(st, f"{'smoke' if smoke else 'run'} {folds} {cfgs}", res["total_min"], RATE_CPU_TRAIN)
    print(f"wall clock {(time.time() - t) / 60:.1f} min")
    for r in res["runs"]:
        print(f"  {r['fold']} {r['name']:9s} {r['status']} auc {r.get('auc') or 0:.5f} iter {r.get('best_iter')} "
              f"{r.get('minutes') or 0:.1f} min ({(r.get('sec_per_iter') or 0):.2f} s/iter)")
        if r["status"] != "ok": print(str((vj(f"results/{'LGB_smoke' if smoke else 'LGB'}/{r['name']}__{r['fold']}.json") or {}).get("error"))[-1200:])

def report():
    xr = {f: vj(f"results/CV/{XGB_REF}__{f}.json")["auc"] for f in FOLDS}
    print(f"XGB+pca ({XGB_REF}): " + "  ".join(f"{f} {xr[f]:.5f}" for f in FOLDS) + f"  mean {np.mean(list(xr.values())):.5f}")
    for n in CFGS:
        rs = {f: vj(f"results/LGB/{n}__{f}.json") for f in FOLDS}
        ok = [f for f in FOLDS if rs[f] and rs[f].get("status") == "ok"]
        if not ok: print(f"{n}: no results"); continue
        a = np.array([rs[f]["auc"] for f in ok]); d = a - np.array([xr[f] for f in ok])
        cor = np.mean([rs[f]["blend_xgb"]["pearson_logit"] for f in ok])
        b3 = np.array([rs[f]["blend_xgb"]["blend"]["0.3"] for f in ok]) - np.array([xr[f] for f in ok])
        print(f"{n:9s} folds {ok}: AUC {a.mean():.5f} ({' '.join(f'{x:.5f}' for x in a)}) Δ vs XGB {d.mean():+.5f} | corr {cor:.4f} | "
              f"XGB+0.3·LGB Δ {b3.mean():+.5f} ({(b3 > 0).sum()}/{len(ok)} up) | iters {[rs[f]['best_iter'] for f in ok]} "
              f"| {np.mean([rs[f]['minutes'] for f in ok]):.1f} min/fold")

# ---------------------------------------------------------------------------------------------- local blending (free)
def get(rel):
    p = CACHE / rel.replace("/", "__")
    if not p.exists(): p.write_bytes(b"".join(vol.read_file(rel)))
    return np.load(p)

def logit(p): p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def zstd(z): return (z - z.mean()) / z.std()      # per-leg logit standardisation: weights compare scales fairly

def blend():
    from sklearn.metrics import roc_auc_score as auc
    y = get("cache/y.npy"); N = len(y)
    legs = {"xgb": f"results/CV/{XGB_REF}__{{f}}_va.npy", "cb": f"results/CV/{CB_REF}__{{f}}_va.npy",
            **{n: f"results/LGB/{n}__{{f}}_va.npy" for n in CFGS}}
    Z, Y = {}, {}
    for f in FOLDS:
        Y[f] = y[FIT[f]:N]; Z[f] = {}
        for k, pat in legs.items():
            try: Z[f][k] = zstd(logit(get(pat.format(f=f))))
            except Exception: pass
    names = [k for k in legs if all(k in Z[f] for f in FOLDS)]
    print("legs with all 4 folds:", names)
    print("\nstandalone AUC / corr(logit) with xgb")
    for k in names:
        a = [auc(Y[f], Z[f][k]) for f in FOLDS]; c = [np.corrcoef(Z[f][k], Z[f]["xgb"])[0, 1] for f in FOLDS]
        print(f"  {k:9s} {np.mean(a):.5f}  ({' '.join(f'{x:.5f}' for x in a)})  corr {np.mean(c):.4f}")

    def score(w, f): return auc(Y[f], sum(w[k] * Z[f][k] for k in w if w[k]))
    def caruana(pool, fs, steps=25):       # greedy forward selection with replacement, starts from xgb
        cnt = {k: 0 for k in pool}; cnt["xgb"] = 1
        best = np.mean([score(cnt, f) for f in fs])
        for _ in range(steps):
            cand = []
            for k in pool:
                c = dict(cnt); c[k] += 1; cand.append((np.mean([score(c, f) for f in fs]), k))
            s, k = max(cand)
            if s <= best + 1e-7: break
            best = s; cnt[k] += 1
        tot = sum(cnt.values()); return {k: v / tot for k, v in cnt.items()}

    def honest(pool, label):
        ref = {f: auc(Y[f], Z[f]["xgb"]) for f in FOLDS}; out = []
        for f in FOLDS:
            w = caruana(pool, [g for g in FOLDS if g != f]); out.append((f, w, score(w, f)))
        d = np.array([s - ref[f] for f, _, s in out])
        wavg = {k: np.mean([w[k] for _, w, _ in out]) for k in pool}
        print(f"\n{label}: honest LOFO blend {np.mean([s for *_, s in out]):.5f}  Δ vs XGB {d.mean():+.5f} "
              f"({(d > 0).sum()}/4 up)  folds {' '.join(f'{x:+.5f}' for x in d)}")
        print("   mean weights: " + "  ".join(f"{k} {v:.2f}" for k, v in wavg.items() if v > 0))
        return {f: s for f, _, s in out}

    base = honest(["xgb", "cb"], "XGB + CatBoost (current best pair)")
    for n in [k for k in names if k in CFGS]:
        honest(["xgb", n], f"XGB + {n}")
    lg = [k for k in names if k in CFGS]
    if lg:
        honest(["xgb"] + lg, "XGB + all LGB")
        full = honest(["xgb", "cb"] + lg, "XGB + CatBoost + all LGB")
        d = np.array([full[f] - base[f] for f in FOLDS])
        print(f"\n>>> all-legs vs XGB+CatBoost: Δ {d.mean():+.5f} ({(d > 0).sum()}/4 folds up)  "
              f"keep rule (≥+0.0001, ≥3/4): {'PASS' if d.mean() >= 1e-4 and (d > 0).sum() >= 3 else 'FAIL'}")

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build": build()
    elif cmd == "smoke": train([sys.argv[2] if len(sys.argv) > 2 else "K3"], CFGS, smoke=100_000)
    elif cmd == "run":
        train(sys.argv[2].split(",") if len(sys.argv) > 2 else FOLDS, sys.argv[3].split(",") if len(sys.argv) > 3 else CFGS)
    elif cmd == "report": report()
    elif cmd == "blend": blend()
