"""Third chow batch (Siddhant 2026-11-25 ~18:35): ONE arm, XGB rank:pairwise, global (no qid / no request groups, legal).
Control = driftall_s0 (same 630 cols, same PARAMS, seed 0, binary:logistic): V2 0.84048 / chk 0.84054.
pair_method "mean" = sampled pairs over all rows (the default "topk" only pairs the top 32 of the one group).
  MODAL_PROFILE=modal-acct-c python work/timescreen/queue_chow3.py"""
import json, time
from pathlib import Path
import modal
ROOT = Path(__file__).resolve().parents[2]; LOG = ROOT / "work/timescreen/results/chow_runs.jsonl"
TAG = "rankpw_s0b"  # rankpw_s0 = AUC 0.5, 1 iter: lambdarank_normalization scaled grad/hess by ~log2(S)/S on one 1.15M-row group, so hess < min_child_weight 20 and no tree split
KW = dict(seed=0, over=dict(objective="rank:pairwise", lambdarank_pair_method="mean", lambdarank_num_pair_per_sample=8, lambdarank_normalization=False))
if TAG in {json.loads(l)["tag"] for l in open(LOG)}: raise SystemExit("already done")
f = modal.Function.from_name("ts-chow-xgb", "run")
t0 = time.time(); fc = f.spawn(TAG, **KW); print(time.strftime("%H:%M"), "spawn", TAG, KW, flush=True)
try: r = fc.get(timeout=2 * 3600)
except Exception as e: r = dict(tag=TAG, error=str(e)[:500])
r["wall_min"] = round((time.time() - t0) / 60, 1)
with open(LOG, "a") as fh: fh.write(json.dumps(r) + "\n")
print(time.strftime("%H:%M"), json.dumps(r), flush=True)
