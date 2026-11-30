"""FULL refits of TS_A's drift-robust XGB legs on chow (Siddhant 20:05: "start refits ... best possible models/settings;
this is going in the final submission ensemble"). Every member = the exact verified V2 recipe and seed, refit on ALL
1,537,638 train rows with rounds = its own V2 best_iter x 1.2 (DART: fixed 600, no early stopping in V2 either -> x1.2).
<= 3 GPUs in flight, one driver. Results -> work/timescreen/results/full_runs.jsonl; test preds + models on chow
ts-sharechat:/out/FULL_<tag>_*.   python work/timescreen/queue_full.py
"""
import json, sys, time
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parents[2]; LOG = ROOT / "work/timescreen/results/full_runs.jsonl"; MAXJ, SCALE = (int(sys.argv[1]) if len(sys.argv) > 1 else 3), 1.2   # 20:33: 2 (arsen-prune session needs 1 chow slot)
keep = json.load(open(ROOT / "out/timescreen/upload/keep630_of767.json")); core = [i for i, j in enumerate(keep) if j < 685]
SC = dict(min_child_weight=80, colsample_bytree=.5, num_parallel_tree=3); BAG = dict(colsample_bytree=.6, subsample=.8)
DART = dict(booster="dart", eta=.1, rate_drop=.1, skip_drop=.5, sample_type="uniform")
IT = {30: 592, 31: 517, 32: 471, 33: 498, 34: 615, 35: 564}                        # stable core V2 best iters
JOBS = [(f"FULL_stablecore_s{s}", dict(seed=s, keep_only=core, over=SC, full_rounds=round(IT[s] * SCALE))) for s in IT]
JOBS += [(f"FULL_driftall_s{s}", dict(seed=s, full_rounds=round(i * SCALE))) for s, i in ((0, 352), (1, 260), (2, 273))]
JOBS += [(f"FULL_bagcs_s{s}", dict(seed=s, over=BAG, full_rounds=round(i * SCALE))) for s, i in ((10, 333), (11, 337), (12, 311), (13, 409), (14, 369))]
JOBS += [(f"FULL_negds_s{s}", dict(seed=s, neg_frac=.4, full_rounds=round(i * SCALE))) for s, i in ((20, 278), (21, 280), (22, 320), (23, 355), (24, 272))]
JOBS += [("FULL_dart_s40", dict(seed=40, over=DART, full_rounds=round(600 * SCALE)))]
f = modal.Function.from_name("ts-chow-xgb", "run")
done = {json.loads(l)["tag"] for l in open(LOG) if "error" not in l} if LOG.exists() else set()
skip = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else set()   # tags still in flight from a stopped driver
todo = [j for j in JOBS if j[0] not in done and j[0] not in skip]; live = {}
def busy():   # every ts-chow-xgb call on chow (incl. ones spawned by a stopped driver): backlog + runners
    st = f.get_current_stats(); return st.backlog + st.num_total_runners
print(time.strftime("%H:%M"), len(todo), "full refits to run", flush=True)
while todo or live or busy():
    while todo and len(live) < MAXJ and busy() < MAXJ:
        t, kw = todo.pop(0); live[t] = (f.spawn(t, **kw), time.time()); print(time.strftime("%H:%M"), "spawn", t, kw["full_rounds"], flush=True)
    time.sleep(20)
    for t, (fc, t0) in list(live.items()):
        try: r = fc.get(timeout=0)
        except TimeoutError: continue
        except Exception as e: r = dict(tag=t, error=str(e)[:300])
        r["wall_min"] = round((time.time() - t0) / 60, 1)
        with open(LOG, "a") as fh: fh.write(json.dumps(r) + "\n")
        print(time.strftime("%H:%M"), t, r.get("error") or f"rounds {r['rounds']} test_mean {r['test_mean']:.5f} {r['minutes']} min", flush=True)
        del live[t]
print(time.strftime("%H:%M"), "full refits done", flush=True)
