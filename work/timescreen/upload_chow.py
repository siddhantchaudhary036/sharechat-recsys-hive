"""Upload the 630-col matrix parts to chow volume ts-sharechat with retries (single 6.5 GB puts got connection resets).
  MODAL_PROFILE=modal-acct-c python work/timescreen/upload_chow.py"""
import os, subprocess, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; U = ROOT / "out/timescreen/upload"
env = {**os.environ, "PYTHONIOENCODING": "utf-8", "MSYS_NO_PATHCONV": "1", "MODAL_PROFILE": "modal-acct-c"}
have = subprocess.run(["modal", "volume", "ls", "ts-sharechat", "/"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
for f in sorted(U.glob("X630_*_part*.npy")):
    if f.name in have: print("have", f.name, flush=True); continue
    for attempt in range(6):
        t = time.time()
        r = subprocess.run(["modal", "volume", "put", "-f", "ts-sharechat", str(f), "/" + f.name], env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode == 0: print(time.strftime("%H:%M:%S"), "ok", f.name, f"{time.time() - t:.0f}s", flush=True); break
        print("retry", f.name, attempt, r.stderr[-200:].strip(), flush=True); time.sleep(5)
    else: raise SystemExit(f"failed {f.name}")
print("ALL UPLOADED", flush=True)
