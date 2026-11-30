"""Queue driver for chow_xgb.run: <= 3 jobs in flight (pending counts as running), budget guard on estimated spend.
Estimated cost per job = minutes * $0.025/min (L4 $0.80/h + 4 CPU + 40 GB RAM ~ $1.5/h), plus the results' own minutes.
Stops launching when the estimate reaches BUDGET (Siddhant: keep >= $10 on chow, ~$27.6 left at 17:20 -> cap $12).
Appends every result to work/timescreen/results/chow_runs.jsonl.   python work/timescreen/queue_chow.py
"""
import json, os, time
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parents[2]; R = ROOT / "work/timescreen/results"; LOG = R / "chow_runs.jsonl"
BUDGET, RATE, MAXJ = 12.0, 0.025, 3
keep = json.load(open(ROOT / "out/timescreen/upload/keep630_of767.json"))
core = [i for i, j in enumerate(keep) if j < 685]                      # stable core: champion base minus flagged blocks
JOBS = [("driftall_s0_chk", dict(seed=0)),                            # must reproduce bruno V2 0.840481 (matrix check)
        ("driftall_s2", dict(seed=2))]
JOBS += [(f"bagcs_s{10 + s}", dict(seed=10 + s, over=dict(colsample_bytree=.6, subsample=.8))) for s in range(5)]       # idea 5a
JOBS += [(f"negds_s{20 + s}", dict(seed=20 + s, neg_frac=.4)) for s in range(5)]                                       # idea 5b
JOBS += [("stablecore_s30", dict(seed=30, keep_only=core, over=dict(min_child_weight=80, colsample_bytree=.5, num_parallel_tree=3)))]  # idea 4
JOBS += [("dart_s40", dict(seed=40, rounds=600, over=dict(booster="dart", eta=.1, rate_drop=.1, skip_drop=.5, sample_type="uniform")))]  # report s4 #1

f = modal.Function.from_name("ts-chow-xgb", "run")
done = {json.loads(l)["tag"] for l in open(LOG)} if LOG.exists() else set()
todo = [j for j in JOBS if j[0] not in done]; live = {}; spent = sum(json.loads(l).get("minutes", 0) for l in open(LOG)) * RATE if LOG.exists() else 0.0
print(f"{len(todo)} jobs to run, est. spent so far ${spent:.2f}", flush=True)
while todo or live:
    while todo and len(live) < MAXJ and spent + RATE * 6 * (len(live) + 1) < BUDGET:
        tag, kw = todo.pop(0); live[tag] = (f.spawn(tag, **kw), time.time()); print(time.strftime("%H:%M"), "spawn", tag, flush=True)
    if not live: print("budget guard: stop launching", flush=True); break
    time.sleep(20)
    for tag, (fc, t0) in list(live.items()):
        try: r = fc.get(timeout=0)
        except TimeoutError: continue
        except Exception as e:
            r = dict(tag=tag, error=str(e)[:300], minutes=round((time.time() - t0) / 60, 1))
        r["wall_min"] = round((time.time() - t0) / 60, 1); spent += RATE * r["wall_min"]
        with open(LOG, "a") as fh: fh.write(json.dumps(r) + "\n")
        print(time.strftime("%H:%M"), tag, "auc" in r and f"V2 {r['auc']:.5f} h1 {r['h1']:.5f} h2 {r['h2']:.5f} it {r['iters']}" or r,
              f"| est spent ${spent:.2f}", flush=True)
        del live[tag]
print("queue done, est spent", round(spent, 2), flush=True)
