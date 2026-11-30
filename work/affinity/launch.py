"""One affinity GPU job on chow (session rule: max 1 GPU job at a time; check `modal container list` first).
  python work/affinity/launch.py v2 <seed> [src=v2]       -> tag scaff_<src>_s<seed>
  python work/affinity/launch.py full <seed> <rounds> [src=full]   -> tag scaff_full_s<seed>  (Siddhant's OK only)
Appends the result to work/affinity/results/gpu_runs.jsonl, then fetch with fetch.ps1."""
import json, sys, time
from pathlib import Path
import modal
ROOT = Path(__file__).resolve().parents[2]
keep = json.load(open(ROOT / "out/timescreen/upload/keep630_of767.json")); core = [i for i, j in enumerate(keep) if j < 685]
mode, seed = sys.argv[1], int(sys.argv[2])
if mode == "v2":
    src = sys.argv[3] if len(sys.argv) > 3 else "v2"; kw = dict(mode="v2", src=src, core=core); tag = f"scaff_{src}_s{seed}"
else:
    src = sys.argv[4] if len(sys.argv) > 4 else "full"; kw = dict(mode="full", src=src, core=core, rounds=int(sys.argv[3])); tag = f"scaff_{src}_s{seed}"
import os
if os.environ.get("NOCNT"): kw["aff_cols"] = list(range(15)); tag = tag.replace("scaff_", "scaffz_")   # z-scores only
f = modal.Function.from_name("aff-chow-xgb", "run"); t0 = time.time(); print(time.strftime("%H:%M"), "spawn", tag, flush=True)
r = f.remote(tag, seed, **kw); r["wall_min"] = round((time.time() - t0) / 60, 1)
with open(ROOT / "work/affinity/results/gpu_runs.jsonl", "a") as fh: fh.write(json.dumps(r) + "\n")
print(time.strftime("%H:%M"), json.dumps(r), flush=True)
