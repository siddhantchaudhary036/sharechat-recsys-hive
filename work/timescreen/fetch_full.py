"""Pull FULL refit test preds + results + model files from chow ts-sharechat:/out to out/timescreen/full/.
  python work/timescreen/fetch_full.py"""
import os, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; D = ROOT / "out/timescreen/full"; D.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "PYTHONIOENCODING": "utf-8", "MSYS_NO_PATHCONV": "1", "MODAL_PROFILE": "modal-acct-c"}
ls = subprocess.run(["modal", "volume", "ls", "ts-sharechat", "/out"], env=env, capture_output=True, text=True, encoding="utf-8",
                    errors="replace").stdout.split()
for f in sorted(Path(x).name for x in ls if Path(x).name.startswith("FULL_")):
    dst = D / f
    if dst.exists(): continue
    r = subprocess.run(["modal", "volume", "get", "--force", "ts-sharechat", f"/out/{f}", str(dst)], env=env, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    print(f, "ok" if r.returncode == 0 else "FAIL " + r.stderr[-150:], flush=True)
