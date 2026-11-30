"""Free CPU smoke test of rmlp_core.run on a tiny V2 slice (same code path as the Modal GPU run).
Run with the local torch venv:  out/rv/Scripts/python.exe work/realmlp/smoke_local.py"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import torch
torch.set_num_threads(2)          # the laptop is shared with other jobs
import rmlp_core

ROOT = Path(__file__).resolve().parents[2] / "out/realmlp"
res = rmlp_core.run({"name": "smoke_local", "smoke": 20_000, "params": {"n_epochs": 2, "batch_size": 512}}, str(ROOT), "cpu")
print(json.dumps({k: res[k] for k in ("auc", "n_fit", "n_va", "n_num", "n_cat", "fit_s", "fit_params", "model_saved")}, default=str))
assert 0.70 < res["auc"] < 0.90, res["auc"]
print("SMOKE OK")
