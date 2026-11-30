"""Pull finished chow_xgb outputs (V2 + test preds + result json) from chow:ts-sharechat:/out.
driftall_* go to out/timescreen/pruned/ (joins the drift_pruned seed family), the rest to out/timescreen/chow/.
  python work/timescreen/fetch_chow.py
"""
import os, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
env = {**os.environ, "PYTHONIOENCODING": "utf-8", "MSYS_NO_PATHCONV": "1", "MODAL_PROFILE": "modal-acct-c"}
ls = subprocess.run(["modal", "volume", "ls", "ts-sharechat", "/out"], env=env, capture_output=True, text=True, encoding="utf-8",
                    errors="replace").stdout.split()
tags = sorted({Path(f).name[:-len("_result.json")] for f in ls if f.endswith("_result.json")})
for t in tags:
    d = ROOT / ("out/timescreen/pruned" if t.startswith("driftall") else "out/timescreen/chow"); d.mkdir(parents=True, exist_ok=True)
    for suf in ("_v2.npy", "_test.npy", "_result.json"):
        dst = d / (t + suf)
        if dst.exists(): continue
        r = subprocess.run(["modal", "volume", "get", "--force", "ts-sharechat", f"/out/{t}{suf}", str(dst)], env=env, capture_output=True,
                           text=True, encoding="utf-8", errors="replace")
        print(t + suf, "ok" if r.returncode == 0 else "FAIL " + r.stderr[-150:], flush=True)
