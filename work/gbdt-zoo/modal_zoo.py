"""Modal launcher for the GBDT zoo — ShareChat RecSys.

Why Modal: Kaggle CPU kernels OOM on the F3 matrix (~1050 feats) and cap at
5 concurrent sessions; the Lenovo must not run heavy training (user rule,
2026-11-23). Modal gives 64GB RAM + 16 CPUs on demand. Data is already in
the `sharechat-data` volume (put there by the NN line).

Run (ALWAYS detached, per hive rule), from the Lenovo inside the repo:
    modal run --detach work/gbdt-zoo/modal_zoo.py --tags lgb_f3_a,lgb_f3_c

Outputs land in the volume under /out-zoo (zoo_<tag>.json, oof_/tail_/test_
<tag>.npy, meta.npz). Fetch with:
    modal volume get sharechat-data /out-zoo/zoo_lgb_f3_a.json <dest>
"""
import os
import subprocess
import sys

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
VOLUME_NAME = "sharechat-data"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pyarrow", "pandas", "scikit-learn", "lightgbm",
                 "xgboost", "catboost")
    .add_local_file(os.path.join(HERE, "zoo_runner.py"), "/root/zoo_runner.py")
    .add_local_file(os.path.join(HERE, "zoo_configs.py"), "/root/zoo_configs.py")
)

app = modal.App("sharechat-gbdt-zoo", image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(volumes={"/data": volume}, timeout=60 * 60 * 6,
              memory=65536, cpu=16.0)
def run_zoo(tags: str):
    env = dict(os.environ, ZOO_BASE="/data", ZOO_OUT="/data/out-zoo",
               ZOO_THREADS="16")
    os.makedirs("/data/out-zoo", exist_ok=True)
    proc = subprocess.run(
        [sys.executable, "/root/zoo_runner.py", tags],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(proc.stdout[-20000:])
    volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"zoo run failed rc={proc.returncode}")
    return proc.stdout[-2000:]


@app.local_entrypoint()
def main(tags: str = "lgb_f3_a"):
    # spawn(), not remote(): a spawned call survives this client exiting.
    # (Modal kills remote() calls from a local entrypoint when the parent
    # process dies — that is what killed the first zoo launches.)
    call = run_zoo.spawn(tags)
    print(f"spawned {tags}: call_id={call.object_id}")
