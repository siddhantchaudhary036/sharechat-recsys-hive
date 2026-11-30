"""Modal runner for NN v2 — same training script as the Kaggle GPU kernel
(kernel_nn_v2.py in this folder), executed on a Modal T4 GPU with the
competition data mounted from the `sharechat-data` volume.

Why this exists: Kaggle GPU kernels can sit in the queue; Modal gives the NN
line an on-demand GPU. The training code itself is shared verbatim — only
paths differ, passed via env (SC_BASE=/data, SC_OUT=/data/out_v2).

Data setup (once, from the Lenovo, inside the repo):
    modal volume create sharechat-data
    modal volume put sharechat-data data/sharechat/train.parquet /train.parquet
    modal volume put sharechat-data data/sharechat/test.parquet /test.parquet
    modal volume put sharechat-data data/sharechat/sample_submission.csv /sample_submission.csv

Run (ALWAYS detached, per hive rule):
    modal run --detach work/nn/modal_nn_v2.py

Outputs land in the volume under /out (submission.csv, nn_v2_metrics.txt):
    modal volume get sharechat-data /out/submission.csv <dest>
"""
import os
import subprocess
import sys

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
VOLUME_NAME = "sharechat-data"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pyarrow", "pandas", "scikit-learn")
    .run_commands(
        "pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121"
    )
    .add_local_file(os.path.join(HERE, "kernel_nn_v2.py"), "/root/kernel_nn_v2.py")
)

app = modal.App("sharechat-nn-v2", image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(gpu="T4", volumes={"/data": volume}, timeout=60 * 60 * 3,
              memory=32768, cpu=8.0)
def train():
    env = dict(os.environ, SC_BASE="/data", SC_OUT="/data/out_v2")
    os.makedirs("/data/out_v2", exist_ok=True)
    proc = subprocess.run(
        [sys.executable, "/root/kernel_nn_v2.py"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(proc.stdout[-20000:])
    volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"training failed rc={proc.returncode}")
    return proc.stdout[-2000:]


@app.local_entrypoint()
def main():
    print(train.remote())
