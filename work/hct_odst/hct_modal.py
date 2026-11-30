# CIBMTR-HCT 11th-place NN port (hct_core.py) on the V2 fold, Modal workspace modal-acct-c, ONE GPU container.
# Data: volume realmlp-sharechat /v2/{X.npy, C.npy, y.npy, meta.json} (the RealMLP V2 matrix) + /hct/spec_v2.npz
# (feature spec from fit rows, built locally by launch.py spec). Arms run back to back in the same container (data loaded
# once); every epoch is checkpointed to /vol/hct/<arm>/ckpt.pt and committed, so a relaunch resumes where it stopped.
import modal

app = modal.App("hct-odst")
vol = modal.Volume.from_name("realmlp-sharechat")
image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.5.1", "numpy==2.2.6", "scikit-learn==1.6.1"
).add_local_python_source("hct_core", "odst_vendored")
V = "/vol"


@app.function(image=image, gpu=["L4", "A10G"], volumes={V: vol}, cpu=4, memory=49152, timeout=3 * 3600, max_containers=1)
def run(arms: list, sched: dict = None, fit_n: int = 0, va_n: int = 0, out_sub: str = "hct"):
    import hct_core
    vol.reload()
    res = hct_core.run_arms(arms, V, f"{V}/hct/spec_v2.npz", "cuda", fit_n, va_n, sched, f"{V}/{out_sub}",
                            commit=lambda: vol.commit())
    vol.commit()
    return res
