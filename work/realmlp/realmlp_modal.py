# RealMLP (Holzmueller et al., NeurIPS 2024; pytabkit RealMLP-TD) on the V2 fold, Modal workspace modal-acct-c, one L4.
# Data: volume realmlp-sharechat /v2/{X.npy, C.npy, y.npy, meta.json} (built by work/realmlp/prep_v2.py).
# One call = one model: fit rows [0, F), early stopping / best-epoch restore on the V2 valid rows [F, N) by AUC
# (same protocol as the sid XGB and nn-pipeline legs). Writes preds, result JSON and the fitted model to /vol/runs/<name>/.
import os, json, traceback
import modal

app = modal.App("realmlp")
vol = modal.Volume.from_name("realmlp-sharechat", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.5.1", "pytabkit==1.8.0", "numpy==2.2.6", "pandas==2.2.3", "scikit-learn==1.6.1"
).add_local_python_source("rmlp_core")
V = "/vol"
GPU = ["L4", "T4"]   # cheapest first; Modal falls back to T4 if no L4 is free (an L4-only call sat 8 min unscheduled)


@app.function(image=image, gpu=GPU, timeout=300, max_containers=1)
def ping():
    """Seconds-long GPU check: which card we got, and that torch sees it."""
    import torch, subprocess
    return dict(cuda=torch.cuda.is_available(), name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                smi=subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip())


@app.function(image=image, gpu=GPU, volumes={V: vol}, cpu=4, memory=32768, timeout=2 * 3600, max_containers=1)
def screen(cfgs: list, fit_n: int, va_n: int):
    """Cheap recipe screen: one row subset loaded once, configs back to back, each result committed as it lands."""
    import rmlp_core
    vol.reload()
    try:
        return rmlp_core.run_many(cfgs, V, "cuda", fit_n, va_n, done=lambda r: vol.commit())
    except Exception:
        err = traceback.format_exc(); print(err, flush=True); vol.commit()
        return [dict(status="error", error=err)]


@app.function(image=image, gpu=["L40S", "A10G", "L4"], volumes={V: vol}, cpu=4, memory=65536, timeout=3 * 3600,
              max_containers=1)   # 1.54M rows x 797 + n_ens 4 OOMs a 16 GB T4 (03:38); 24 GB+ only
def refit(cfg: dict, smoke: int = 0):
    """Full-train refit (FULL-scheme features in /vol/full/), fixed stop epoch, test predictions -> /vol/full/<name>/."""
    import rmlp_core
    vol.reload()
    try:
        res = rmlp_core.refit(cfg, V, "cuda", smoke)
    except Exception:
        res = dict(status="error", name=cfg.get("name"), error=traceback.format_exc()); print(res["error"], flush=True)
    vol.commit()
    return res


@app.function(image=image, gpu=GPU, volumes={V: vol}, cpu=4, memory=49152, timeout=3 * 3600, max_containers=1)
def train(cfg: dict):
    vol.reload()
    try:
        import rmlp_core
        res = rmlp_core.run(cfg, V, "cuda")
    except Exception:
        res = dict(status="error", name=cfg.get("name"), error=traceback.format_exc()); print(res["error"], flush=True)
        os.makedirs(f"{V}/runs/{cfg.get('name')}", exist_ok=True)
        json.dump(res, open(f"{V}/runs/{cfg.get('name')}/result.json", "w"), indent=1)
    vol.commit()
    return res
