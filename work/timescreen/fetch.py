"""Pull finished outputs of ideas 3 + 6 from Modal volumes (skips anything not there yet).
  python work/timescreen/fetch.py
"""
import os, subprocess, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
base = {**os.environ, "PYTHONIOENCODING": "utf-8", "MSYS_NO_PATHCONV": "1"}


def get(profile, vol, rel, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["modal", "volume", "get", "--force", vol, rel, str(dst)], env={**base, "MODAL_PROFILE": profile},
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode == 0


for m in ("minitop250", "mini101", "d3_101", "miniraw101"):
    d = ROOT / f"out/arsen_v2_seeds/{m}"
    get("modal-acct-k", "tf-sharechat", f"/arsen_v2_seeds/{m}/summary.json", d / "summary.json")
    for s in (202, 303):
        for k in ("valid", "test"):
            ok = get("modal-acct-k", "tf-sharechat", f"/arsen_v2_seeds/{m}/predictions/{m}_s{s}_{k}.npy", d / f"predictions/{m}_s{s}_{k}.npy")
            print(m, s, k, "ok" if ok else "-")
for m, seeds in (("corrected_cat", (202,)),):
    d = ROOT / f"out/arsen_v1_seeds/{m}"
    for s in seeds:
        for k in ("valid", "test"):
            ok = get("modal-acct-k", "tf-sharechat", f"/arsen_v1_seeds/{m}/predictions/{m}_s{s}_{k}.npy", d / f"predictions/{m}_s{s}_{k}.npy")
            print(m, s, k, "ok" if ok else "-")
for arm in ("driftall_s0", "driftall_s1"):
    for k in ("v2", "test", "result"):
        ext = "json" if k == "result" else "npy"
        ok = get("modal-acct-b", "sid-sharechat", f"/timescreen/out/{arm}_{k}.{ext}", ROOT / f"out/timescreen/pruned/{arm}_{k}.{ext}")
        print(arm, k, "ok" if ok else "-")
