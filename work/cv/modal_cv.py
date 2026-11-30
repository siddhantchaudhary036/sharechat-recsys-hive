"""Modal launcher for the shared CV harness — ShareChat RecSys.

Runs work/cv/cv_harness.py (the hive's single source of truth for folds,
loader and metrics) on Modal: 64GB / 16 CPU, data from the `sharechat-data`
volume. One config tag per invocation; launch several detached invocations
in parallel for a config wave.

Run (ALWAYS detached, per hive rule), from the Lenovo inside the repo:
    modal run --detach work/cv/modal_cv.py --tag FE_F1R_tepast

Outputs land in the volume under /out-cv (cv_results_<tag>.json,
oof_<tag>.npz). Fetch with:
    modal volume get sharechat-data /out-cv/cv_results_FE_F1R_tepast.json <dest>
"""
import os
import subprocess
import sys

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
VOLUME_NAME = "sharechat-data"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pyarrow", "pandas", "scikit-learn", "lightgbm")
    .add_local_file(os.path.join(HERE, "cv_harness.py"), "/root/cv_harness.py")
)

app = modal.App("sharechat-cv", image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(volumes={"/data": volume}, timeout=60 * 60 * 6,
              memory=65536, cpu=16.0)
def run_cv(tag: str):
    env = dict(os.environ, SC_BASE="/data", SC_OUT="/data/out-cv",
               CV_THREADS="16")
    os.makedirs("/data/out-cv", exist_ok=True)
    proc = subprocess.run(
        [sys.executable, "/root/cv_harness.py", tag],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(proc.stdout[-30000:])
    volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"cv run failed rc={proc.returncode}")
    return proc.stdout[-2000:]


@app.local_entrypoint()
def main(tag: str = "A_base_ids_geo"):
    print(run_cv.remote(tag))
