"""Modal launcher for the GBDT zoo-2 ensemble-spam grid — ShareChat RecSys.

Why Modal: 64GB / 16 CPU containers, no Kaggle session cap, Lenovo stays
free of heavy training (hive rules). Data is in the `sharechat-data` volume
(train.parquet + test.parquet at the root, put there by the NN line).

The runner imports the SHARED work/cv/cv_harness.py (copied into the image
as /root/cv_harness.py) — folds and feature semantics are the harness's.

Run (ALWAYS detached), from the Lenovo inside the repo:
    modal run --detach work/gbdt-zoo/modal_zoo2.py --tags lgb_f1_a,xgb_f1_a

Outputs land in the volume under /oof-pool (zoo2_<tag>.json, oof_<tag>.npy,
test_<tag>.npy, meta.npz, test_ids.csv). Fetch with:
    modal volume get sharechat-data /oof-pool/zoo2_lgb_f1_a.json <dest>
"""
import os
import subprocess
import sys

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
CV_DIR = os.path.join(HERE, "..", "cv")
VOLUME_NAME = "sharechat-data"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pyarrow", "pandas", "scikit-learn", "lightgbm",
                 "xgboost", "catboost")
    .add_local_file(os.path.join(HERE, "zoo2_runner.py"), "/root/zoo2_runner.py")
    .add_local_file(os.path.join(HERE, "zoo2_configs.py"), "/root/zoo2_configs.py")
    .add_local_file(os.path.join(CV_DIR, "cv_harness.py"), "/root/cv_harness.py")
)

app = modal.App("sharechat-gbdt-zoo2", image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(volumes={"/data": volume}, timeout=60 * 60 * 6,
              memory=65536, cpu=16.0)
def run_zoo2(tags: str):
    env = dict(os.environ, ZOO2_BASE="/data", ZOO2_OUT="/data/oof-pool",
               ZOO2_THREADS="16", ZOO2_HARNESS_DIR="/root",
               SC_BASE="/data", SC_OUT="/data/oof-pool")
    os.makedirs("/data/oof-pool", exist_ok=True)
    proc = subprocess.run(
        [sys.executable, "/root/zoo2_runner.py", tags],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(proc.stdout[-30000:])
    volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"zoo2 run failed rc={proc.returncode}")
    return proc.stdout[-2000:]


@app.local_entrypoint()
def main(tags: str = "lgb_f1_a"):
    print(run_zoo2.remote(tags))
