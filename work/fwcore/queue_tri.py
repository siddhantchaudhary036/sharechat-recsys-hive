"""Siddhant 23:25: 3 XGBs, each favouring a different top column (bagcs recipe, all 630 cols, colsample .6 / subsample .8,
feature_weights 2x on ONE column each: latent_30_46 (pos 530), feature54 (15), latent_32_43 (541); starve_analysis.json).
V2 runs and full refits launched TOGETHER (deadline); full rounds fixed at 420 (= mean bagcs best_iter 352 x 1.2).
  python work/fwcore/queue_tri.py
"""
import json, time
from pathlib import Path
import modal
ROOT = Path(__file__).resolve().parents[2]; LOG = ROOT / "work/fwcore/runs_tri.jsonl"
BAG = dict(colsample_bytree=.6, subsample=.8)
ARMS = [("tri530", 530, 10), ("tri15", 15, 11), ("tri541", 541, 12)]
JOBS = [(f"{t}_s{s}", dict(seed=s, over=BAG, fw={p: 2.0})) for t, p, s in ARMS]
JOBS += [(f"FULL_{t}_s{s}", dict(seed=s, over=BAG, fw={p: 2.0}, full_rounds=420)) for t, p, s in ARMS]
f = modal.Function.from_name("fwcore-xgb", "run")
live = {t: (f.spawn(t, **kw), time.time()) for t, kw in JOBS}; print(time.strftime("%H:%M:%S"), "spawned", len(live), flush=True)
while live:
    time.sleep(10)
    for t, (fc, t0) in list(live.items()):
        try: r = fc.get(timeout=0)
        except TimeoutError: continue
        except Exception as e: r = dict(tag=t, error=str(e)[:300])
        r["wall_min"] = round((time.time() - t0) / 60, 1)
        with open(LOG, "a") as fh: fh.write(json.dumps(r) + "\n")
        print(time.strftime("%H:%M:%S"), t, {k: r.get(k) for k in ("auc", "h1", "h2", "iters", "rounds", "test_mean", "error")}, flush=True); del live[t]
print("queue done", flush=True)
