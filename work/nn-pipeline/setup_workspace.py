"""One-shot setup of a FRESH Modal workspace for nn-pipeline (when sid's volume is unreachable).
Usage (PowerShell):  $env:MODAL_PROFILE="<profile>"; $env:NN_VOL="nn-sharechat"; python setup_workspace.py
Steps: create volume -> upload raw parquet (5.9 GB) + sid's XGB fold-valid refs + labels check -> deploy app ->
build_cache (verbatim port of sid's) -> build_extra. Idempotent: skips files already on the volume.
"""
import os, sys, subprocess, time
from pathlib import Path
assert os.environ.get("MODAL_PROFILE") and os.environ.get("NN_VOL"), "set MODAL_PROFILE and NN_VOL"
import modal
HERE = Path(__file__).parent; ROOT = HERE.parents[1]
vol = modal.Volume.from_name(os.environ["NN_VOL"], create_if_missing=True)
def ls(p):
    try: return {Path(e.path).name for e in vol.listdir(p)}
    except Exception: return set()
t0 = time.time()
raw_have, ref_have = ls("raw"), ls("results/CV")
with vol.batch_upload() as b:
    for f in ["train.parquet", "test.parquet"]:
        if f not in raw_have:
            b.put_file(str(ROOT / "data" / "sharechat" / f), f"/raw/{f}"); print("upload", f, flush=True)
    for fold in ["K1", "V1", "K3", "V2"]:
        n = f"43ac4112__{fold}_va.npy"
        if n not in ref_have:
            b.put_file(str(ROOT / "out" / "nn" / "xgb_ref" / n), f"/results/CV/{n}")
print(f"uploads done in {(time.time()-t0)/60:.1f} min", flush=True)
env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
r = subprocess.run([sys.executable, "-m", "modal", "deploy", "nn_modal.py"], cwd=HERE, env=env, capture_output=True, text=True,
                   encoding="utf-8", errors="replace")
print(r.stdout[-400:], r.stderr[-1500:]); assert r.returncode == 0, "deploy failed"
print("build_cache:", str(modal.Function.from_name("nn-pipeline", "build_cache").remote())[:200], flush=True)
print("build_extra:", modal.Function.from_name("nn-pipeline", "build_extra").remote(), flush=True)
print(f"workspace ready in {(time.time()-t0)/60:.1f} min")
