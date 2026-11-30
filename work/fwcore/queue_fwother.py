"""fw-others 23:40: feature_weights {feature54 (15): 1.5, latent_30_46 (530): 1.5} on negds + drift_pruned (all 630 cols, colsample .7 default).
Each seed's full refit (rounds = own V2 best_iter x 1.2) is spawned as soon as its V2 run finishes (deadline).
  python work/fwcore/queue_fwother.py
"""
import json, time
from pathlib import Path
import modal
ROOT = Path(__file__).resolve().parents[2]; LOG = ROOT / "work/fwcore/runs_fwother.jsonl"
FW = {15: 1.5, 530: 1.5}
JOBS = {f"fwneg_s{s}": dict(seed=s, neg_frac=.4, fw=FW) for s in (20, 21, 22, 23, 24)}
JOBS.update({f"fwdrift_s{s}": dict(seed=s, fw=FW) for s in (0, 1, 2)})
f = modal.Function.from_name("fwcore-xgb", "run")
live = {t: (f.spawn(t, **kw), time.time()) for t, kw in JOBS.items()}; print(time.strftime("%H:%M"), "spawned", list(live), flush=True)
while live:
    time.sleep(10)
    for t, (fc, t0) in list(live.items()):
        try: r = fc.get(timeout=0)
        except TimeoutError: continue
        except Exception as e: r = dict(tag=t, error=str(e)[:300])
        r["wall_min"] = round((time.time() - t0) / 60, 1)
        with open(LOG, "a") as fh: fh.write(json.dumps(r) + "\n")
        print(time.strftime("%H:%M"), t, {k: r.get(k) for k in ("auc", "h1", "h2", "iters", "rounds", "test_mean", "error")}, flush=True); del live[t]
        if not t.startswith("FULL_") and "iters" in r:
            ft = "FULL_" + t; live[ft] = (f.spawn(ft, **JOBS[t], full_rounds=round(r["iters"] * 1.2)), time.time()); print("  spawn", ft, round(r["iters"] * 1.2), flush=True)
print("queue done", flush=True)
