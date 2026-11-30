"""Second chow batch (after stablecore_s30 V2 0.84109): stable-core seeds + a stable-core-params-on-630-cols arm.
Same driver rules as queue_chow.py (<= MAXJ in flight, budget guard shared via chow_runs.jsonl).
  python work/timescreen/queue_chow2.py <maxj>"""
import json, sys, time
from pathlib import Path
import modal
sys.argv += [] ; ROOT = Path(__file__).resolve().parents[2]; LOG = ROOT / "work/timescreen/results/chow_runs.jsonl"
MAXJ = int(sys.argv[1]) if len(sys.argv) > 1 else 2; BUDGET, RATE = 12.0, 0.025
keep = json.load(open(ROOT / "out/timescreen/upload/keep630_of767.json")); core = [i for i, j in enumerate(keep) if j < 685]
SC = dict(min_child_weight=80, colsample_bytree=.5, num_parallel_tree=3)
JOBS = [(f"stablecore_s{s}", dict(seed=s, keep_only=core, over=SC)) for s in (31, 32)]
JOBS += [("sc630_s50", dict(seed=50, over=SC))]                                     # same params, all 630 cols (fe cols kept)
# batch 3 (18:32, after sc630 0.84094 < core 0.84106): one change each on the stable core
JOBS += [("screg_s61", dict(seed=61, keep_only=core, over=dict(SC, min_child_weight=160, colsample_bytree=.4))),
         ("scf5_s62", dict(seed=62, keep_only=core, over=dict(SC, num_parallel_tree=5)))]
# batch 4 (Siddhant 18:55: "3 more seeds"): stable-core seeds 33-35
JOBS += [(f"stablecore_s{s}", dict(seed=s, keep_only=core, over=SC)) for s in (33, 34, 35)]
# batch 5 (EDA round 3, 19:20): stable core minus the raw absolute timestamps feature57/58/59 (ages kept), 2 seeds
names767 = json.load(open(ROOT / "out/fe_hunt/full/names.json"))
nots = [i for i in core if names767[keep[i]] not in ("feature57", "feature58", "feature59")]
JOBS += [(f"scnots_s{s}", dict(seed=s, keep_only=nots, over=SC)) for s in (70, 71)]
# batch 6 (EDA round 3): stable core + 2 train-fitted PCA components of each of the 8 dropped blocks (16 cols), 2 seeds
JOBS += [(f"scpca_s{s}", dict(seed=s, keep_only=core, over=SC, extra="PCA16")) for s in (72, 73)]
# batch 7 (round 2, idea #4): stable core + N1b arm A past-only neighbour cols (66 user + 66 video + 2 ages), V2 only
JOBS += [(f"scn1b_s{s}", dict(seed=s, keep_only=core, over=SC, extra="N1BA")) for s in (80, 81)]
if len(sys.argv) > 2 and sys.argv[2] != "cb": JOBS = [j for j in JOBS if j[0].startswith(sys.argv[2])]   # optional tag-prefix filter
# batch 8 (idea #5): numeric CatBoost on the stable core (separate app ts-chow-cb)
CB = [("cbcore_s90", dict(seed=90, keep_only=core))]
f = modal.Function.from_name("ts-chow-xgb", "run")
if len(sys.argv) > 2 and sys.argv[2] == "cb": JOBS = CB; f = modal.Function.from_name("ts-chow-cb", "run")
done = {json.loads(l)["tag"] for l in open(LOG)}; spent = sum(json.loads(l).get("wall_min", 0) for l in open(LOG)) * RATE
todo = [j for j in JOBS if j[0] not in done]; live = {}
while todo or live:
    while todo and len(live) < MAXJ and spent < BUDGET - 1:
        t, kw = todo.pop(0); live[t] = (f.spawn(t, **kw), time.time()); print(time.strftime("%H:%M"), "spawn", t, flush=True)
    time.sleep(20)
    for t, (fc, t0) in list(live.items()):
        try: r = fc.get(timeout=0)
        except TimeoutError: continue
        except Exception as e: r = dict(tag=t, error=str(e)[:300])
        r["wall_min"] = round((time.time() - t0) / 60, 1); spent += RATE * r["wall_min"]
        with open(LOG, "a") as fh: fh.write(json.dumps(r) + "\n")
        print(time.strftime("%H:%M"), t, "auc" in r and f"V2 {r['auc']:.5f} h1 {r['h1']:.5f} h2 {r['h2']:.5f} it {r['iters']}" or r, f"| est spent ${spent:.2f}", flush=True)
        del live[t]
print("queue2 done", round(spent, 2), flush=True)
