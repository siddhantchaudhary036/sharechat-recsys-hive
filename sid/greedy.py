"""Greedy one-change-at-a-time XGBoost improvement on Modal (modal-acct-b, ONE L4 at a time).
  python greedy.py setup             CPU only: data, cache, needed feature blocks (idempotent)
  python greedy.py run <step>        one GPU container: champion (if its L4 result is missing) + ONE candidate, 4 folds
  python greedy.py show              champion + history
State: out/sid/greedy_state.json. Results: Modal volume results/CV + local out/sid/xgb_results_L4/."""
import os, sys, json, time, hashlib, subprocess
os.environ["MODAL_PROFILE"] = "modal-acct-b"; os.environ["MODAL_IMAGE_BUILDER_VERSION"] = "2025.06"
os.environ["PYTHONIOENCODING"] = "utf-8"
from pathlib import Path
import numpy as np, modal

ROOT = Path(r"~\Downloads\ML-Competitions\sharechat-recsys")
STATE = ROOT / "out/sid/greedy_state.json"; LOCAL = ROOT / "out/sid/xgb_results_L4"; LOCAL.mkdir(parents=True, exist_ok=True)
FOLDS = ["K1", "V1", "K3", "V2"]; KEEP_DELTA = 0.0001   # lowered from 0.0003 by Sid (2026-11-23 22:4x): keep small consistent gains
RATE_PER_H = 0.80 + 4 * 0.047 + 48 * 0.008          # L4 + 4 cores + 48 GiB  (~$1.37/h)
EMB_DIMS = [f"feature{i}_d{d}" for i in list(range(26, 33)) + list(range(40, 47)) for d in range(32)]
START = {"blocks": ["base", "emb_cross"], "drop": EMB_DIMS}      # = 8d31351f (0.83816 on H100)
NEED_BLOCKS = ["emb_cross", "latent", "rates", "lag28", "dates", "norms14"]

def with_params(c, **kw): return dict(c, params={**c.get("params", {}), **kw})
def add_blocks(c, *b): return dict(c, blocks=c["blocks"] + [x for x in b if x not in c["blocks"]])
STEPS = {   # candidate = f(champion). Order agreed with Sid: forest3, lr05, then FE, then shape/regularisation
    "forest3": lambda c: with_params(c, num_parallel_tree=3),
    "lr05":    lambda c: dict(c, lr=0.05),
    "latent":  lambda c: add_blocks(c, "latent"),
    "rates":   lambda c: add_blocks(c, "rates"),
    "lag28":   lambda c: add_blocks(c, "lag28"),
    "dates":   lambda c: add_blocks(c, "dates"),
    "dates_noraw": lambda c: dict(add_blocks(c, "dates"), drop=list(c.get("drop", [])) + ["feature57", "feature58", "feature59"]),
    "norms14": lambda c: add_blocks(c, "norms14"),
    "depth6":  lambda c: with_params(c, max_depth=6),
    "arsen_reg": lambda c: dict(with_params(c, min_child_weight=20, subsample=0.85, colsample_bytree=0.7), lr=0.03, es=150),
}

def cfg_key(c):
    keys = ["blocks", "drop", "params", "lr", "seeds", "half_life_h", "monotone", "augment", "finetune", "feature_weights", "rounds", "es"]
    return hashlib.md5(json.dumps({k: c.get(k) for k in keys}, sort_keys=True, default=str).encode()).hexdigest()[:8]

def load_state():
    if STATE.exists(): return json.loads(STATE.read_text())
    return {"champion": {"label": "8d31351f", "cfg": START, "fold_auc": None}, "history": []}

def modal_cli(*a):
    return subprocess.run(["modal", *a], capture_output=True, text=True, encoding="utf-8", errors="replace", env=os.environ)

def workspace_idle():
    r = modal_cli("app", "list", "--json")
    try: apps = json.loads(r.stdout)
    except Exception: print("could not read app list:", r.stdout[-300:], r.stderr[-300:]); return False
    busy = [a for a in apps if str(a.get("Tasks", "0")) not in ("0", "")]
    if busy: print("WORKSPACE BUSY, not launching:", [(a.get("Description"), a.get("Tasks")) for a in busy])
    return not busy

vol = modal.Volume.from_name("sid-sharechat", create_if_missing=True)
def vol_json(p):
    try: return json.loads(b"".join(vol.read_file(p)))
    except Exception: return None

def fold_results(c):
    c = dict(c); c.setdefault("seeds", [0, 1]); h = cfg_key(c); out = {}
    for f in FOLDS:
        r = vol_json(f"results/CV/{h}__{f}.json")
        if r: (LOCAL / f"{h}__{f}.json").write_text(json.dumps(r))
        out[f] = r
    return h, out

def setup():
    try: have = [Path(e.path).name for e in vol.listdir("raw")]
    except Exception: have = []
    need = [f for f in ["train.parquet", "test.parquet", "sample_submission.csv"] if f not in have]
    if need:
        t = time.time()
        with vol.batch_upload() as b:
            for f in need: b.put_file(str(ROOT / "data/sharechat" / f), f"/raw/{f}")
        print(f"uploaded {need} in {time.time()-t:.0f}s")
    r = subprocess.run([sys.executable, "-m", "modal", "deploy", "sid_xgb_modal.py"], cwd=ROOT / "sid", env=os.environ,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(r.stdout[-300:], r.stderr[-500:]); assert r.returncode == 0
    t = time.time(); meta = modal.Function.from_name("sid-xgb", "build_cache").spawn().get(timeout=3 * 3600)
    print(f"cache ready ({(time.time()-t)/60:.1f} min): {meta['n_tr']:,} train rows")
    for s in FOLDS:      # one CPU container at a time
        t = time.time(); r = modal.Function.from_name("sid-xgb", "build_features").spawn(s, NEED_BLOCKS).get(timeout=3 * 3600)
        print(f"features {s} ({(time.time()-t)/60:.1f} min): {r['built']}")

def run(step):
    st = load_state(); ch = st["champion"]; cand_cfg = STEPS[step](ch["cfg"])
    todo = {"champion": ch["cfg"], step: cand_cfg}
    jobs = {f: [] for f in FOLDS}
    for label, c in todo.items():
        c = dict(c); c.setdefault("seeds", [0, 1]); h = cfg_key(c)
        for f in FOLDS:
            r = vol_json(f"results/CV/{h}__{f}.json")
            if not r or r.get("status") != "ok": jobs[f].append(dict(c, name=f"{h}__{f}", wave="CV", scheme=f))
    n = sum(len(v) for v in jobs.values())
    if n:
        if not workspace_idle(): sys.exit(1)
        print(f"{time.strftime('%H:%M:%S')} launching ONE L4 container: {n} fold-runs ({step} vs champion {ch['label']})", flush=True)
        res = modal.Function.from_name("sid-xgb", "train_cv").spawn(FOLDS, jobs).get(timeout=12 * 3600)
        print(f"  container done in {res['total_min']:.1f} min ≈ ${res['total_min']/60*RATE_PER_H:.2f}")
    hc, rc = fold_results(ch["cfg"]); hn, rn = fold_results(cand_cfg)
    bad = [f for f in FOLDS if not rc[f] or rc[f].get("status") != "ok" or not rn[f] or rn[f].get("status") != "ok"]
    if bad:
        print("FAILED folds:", bad); [print(str((rn[f] or {}).get("error", ""))[-800:]) for f in bad[:1]]; return
    a0 = np.array([rc[f]["auc"] for f in FOLDS]); a1 = np.array([rn[f]["auc"] for f in FOLDS]); d = a1 - a0
    keep = bool(d.mean() >= KEEP_DELTA and (d > 0).sum() >= 3)
    row = dict(step=step, cand=hn, champ=hc, champ_auc=float(a0.mean()), cand_auc=float(a1.mean()), d_mean=float(d.mean()),
               d_folds=dict(zip(FOLDS, map(float, d))), up=int((d > 0).sum()), keep=keep,
               iters=float(np.mean([np.mean(rn[f]["best_iters"]) for f in FOLDS])),
               gpu_min=float(sum(rn[f]["minutes"] for f in FOLDS)), time=time.strftime("%Y-%m-%d %H:%M"))
    st["champion"]["fold_auc"] = dict(zip(FOLDS, map(float, a0)))
    st["history"].append(row)
    print(f"\n{step}: champion {a0.mean():.5f} -> candidate {a1.mean():.5f}  Δ {d.mean():+.5f}  folds {np.round(d, 5).tolist()}  "
          f"up {int((d > 0).sum())}/4  best_iter {row['iters']:.0f}  -> {'KEEP (new champion)' if keep else 'discard'}")
    if keep:
        st["champion"] = {"label": f"{ch['label']}+{step}", "cfg": cand_cfg, "fold_auc": dict(zip(FOLDS, map(float, a1)))}
    STATE.write_text(json.dumps(st, indent=1, default=str))

def show():
    st = load_state(); print("champion:", st["champion"]["label"], st["champion"].get("fold_auc"))
    for h in st["history"]: print(f"  {h['step']:12s} Δ {h['d_mean']:+.5f} up {h['up']}/4 -> {'KEEP' if h['keep'] else 'discard'}  ({h['cand_auc']:.5f})")

if __name__ == "__main__":
    {"setup": setup, "show": show}.get(sys.argv[1], lambda: run(sys.argv[2]))() if sys.argv[1] != "run" else run(sys.argv[2])
