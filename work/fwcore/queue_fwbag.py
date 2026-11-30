"""fw-others (Claude Code, 22:57): bagcs (all 630 cols, colsample .6, subsample .8) + feature_weights, on chow app fwcore-xgb.
  python work/fwcore/queue_fwbag.py v2                 # w 1.5 / 2 on feature54, seeds 10-14
  python work/fwcore/queue_fwbag.py full <wtag>        # 5 full refits, rounds = own V2 best_iter x 1.2 (wtag 15 or 2)
  python work/fwcore/queue_fwbag.py v2x <pos> <w>      # optional second column: fw54 best w + column <pos> weight <w>
"""
import json, sys, time
from pathlib import Path
import modal
ROOT = Path(__file__).resolve().parents[2]; LOG = ROOT / "work/fwcore/runs_fwbag.jsonl"
keep = json.load(open(ROOT / "out/timescreen/upload/keep630_of767.json"))
names = json.load(open(ROOT / "out/fe_hunt/full/names.json")); F54 = 15; assert names[keep[F54]] == "feature54"
BAG = dict(colsample_bytree=.6, subsample=.8); SEEDS = (10, 11, 12, 13, 14)
WT = {"15": 1.5, "2": 2.0}
mode = sys.argv[1]
if mode == "v2":
    JOBS = [(f"fwbag{k}_s{s}", dict(seed=s, over=BAG, fw={F54: w})) for k, w in WT.items() for s in SEEDS]
elif mode == "full":
    k = sys.argv[2]; done = {json.loads(l)["tag"]: json.loads(l) for l in open(LOG)}
    FW = {F54: WT[k.split("x")[0]]}
    if "x" in k: FW[int(k.split("x")[1])] = 1.5        # second column (latent_30_46 = 530) at 1.5
    JOBS = [(f"FULL_fwbag{k}_s{s}", dict(seed=s, over=BAG, fw=FW, full_rounds=round(done[f"fwbag{k}_s{s}"]["iters"] * 1.2))) for s in SEEDS]
else:
    pos, w, k = int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    JOBS = [(f"fwbag{k}x{pos}_s{s}", dict(seed=s, over=BAG, fw={F54: WT[k], pos: w})) for s in SEEDS]
f = modal.Function.from_name("fwcore-xgb", "run")
live = {t: (f.spawn(t, **kw), time.time()) for t, kw in JOBS}; print(time.strftime("%H:%M"), "spawned", list(live), flush=True)
while live:
    time.sleep(15)
    for t, (fc, t0) in list(live.items()):
        try: r = fc.get(timeout=0)
        except TimeoutError: continue
        except Exception as e: r = dict(tag=t, error=str(e)[:300])
        r["wall_min"] = round((time.time() - t0) / 60, 1)
        with open(LOG, "a") as fh: fh.write(json.dumps(r) + "\n")
        print(time.strftime("%H:%M"), t, {k: r.get(k) for k in ("auc", "h1", "h2", "iters", "rounds", "test_mean", "error")}, flush=True); del live[t]
print("queue done", flush=True)
