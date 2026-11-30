"""Spawn fwcore jobs on chow (no GPU cap, Siddhant 20:43) and record results. One driver.
  python work/fwcore/queue_fw.py v2        # 12 V2 runs: stable core + fw54 2x / 3x, seeds 30-35
  python work/fwcore/queue_fw.py full <w>  # 6 full refits of the winning weight, rounds = own V2 best_iter x 1.2
"""
import json, sys, time
from pathlib import Path
import modal
ROOT = Path(__file__).resolve().parents[2]; LOG = ROOT / "work/fwcore/runs.jsonl"
keep = json.load(open(ROOT / "out/timescreen/upload/keep630_of767.json")); core = [i for i, j in enumerate(keep) if j < 685]
F54 = 15                                   # position of feature54 inside the 548 stable-core columns (asserted below)
names = json.load(open(ROOT / "out/fe_hunt/full/names.json")); assert names[keep[core[F54]]] == "feature54"
SC = dict(min_child_weight=80, colsample_bytree=.5, num_parallel_tree=3)
SEEDS = (30, 31, 32, 33, 34, 35)
mode = sys.argv[1]
if mode == "v2":
    JOBS = [(f"fwsc{w}_s{s}", dict(seed=s, keep_only=core, over=SC, fw={F54: w})) for w in (2, 3) for s in SEEDS]
else:
    w = int(sys.argv[2]); done = {json.loads(l)["tag"]: json.loads(l) for l in open(LOG)}
    JOBS = [(f"FULL_fwsc{w}_s{s}", dict(seed=s, keep_only=core, over=SC, fw={F54: w}, full_rounds=round(done[f"fwsc{w}_s{s}"]["iters"] * 1.2))) for s in SEEDS]
f = modal.Function.from_name("fwcore-xgb", "run")
live = {t: (f.spawn(t, **kw), time.time()) for t, kw in JOBS}; print(time.strftime("%H:%M"), "spawned", len(live), flush=True)
while live:
    time.sleep(15)
    for t, (fc, t0) in list(live.items()):
        try: r = fc.get(timeout=0)
        except TimeoutError: continue
        except Exception as e: r = dict(tag=t, error=str(e)[:300])
        r["wall_min"] = round((time.time() - t0) / 60, 1)
        with open(LOG, "a") as fh: fh.write(json.dumps(r) + "\n")
        print(time.strftime("%H:%M"), t, {k: r.get(k) for k in ("auc", "h1", "h2", "iters", "rounds", "error")}, flush=True); del live[t]
print("queue done", flush=True)
