"""Pull Arsen-v2 outputs from tf-sharechat:/arsen_v2 and register them as merge legs (V2 fold + test).
- out/arsen_v2/predictions/<name>_valid.npy   V2 valid preds (rows [1.15M, N) in file order)
- out/arsen_v2/test/<name>.csv                 id,watched from <name>_test.npy + cache/test_meta.parquet ids
- work/merge/legs.json gets legs <name> with fold V2 only and the test CSV.
Usage (repo root): python work/arsen_port/fetch.py [state_dir=arsen_v2]
"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STATE = sys.argv[1] if len(sys.argv) > 1 else "arsen_v2"
OUT = ROOT / "out" / STATE; (OUT / "predictions").mkdir(parents=True, exist_ok=True); (OUT / "test").mkdir(exist_ok=True)
NAMES = (["corrected_d5", "corrected_d8", "corrected_cat", "tabm_ple", "tabm_ple32", "tabm_rawple", "tabm_raw42", "tabm_raw48"]
         if STATE.startswith("arsen_v1") else ["d3_101", "lgb31ord", "mini101", "miniraw101", "minitop250"])
env = {**os.environ, "MODAL_PROFILE": "modal-acct-k", "PYTHONIOENCODING": "utf-8", "MSYS_NO_PATHCONV": "1"}


def get(rel, dst):
    subprocess.run(["modal", "volume", "get", "--force", "tf-sharechat", f"/{os.environ.get('ARSEN_VOLDIR', STATE)}/{rel}", str(dst)], check=True, env=env,
                   capture_output=True)
    return dst


ids = pd.read_parquet(get("cache/test_meta.parquet", OUT / "test_meta.parquet"))["id"].to_numpy()
ss = pd.read_csv(ROOT / "data/sharechat/sample_submission.csv")
summary = json.loads(get("summary.json", OUT / "summary.json").read_text())
spec = json.loads((ROOT / "work/merge/legs.json").read_text())
for n in NAMES:
    if os.environ.get("ONLY") and n not in os.environ["ONLY"].split(","): continue
    get(f"predictions/{n}_valid.npy", OUT / "predictions" / f"{n}_valid.npy")
    p = np.load(get(f"predictions/{n}_test.npy", OUT / "predictions" / f"{n}_test.npy"))
    assert len(p) == len(ids) and np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all(), n
    d = pd.DataFrame({"id": ids, "watched": p})
    assert d["id"].is_unique and ("smoke" in STATE or set(d["id"]) == set(ss["id"])), n
    d.to_csv(OUT / "test" / f"{n}.csv", index=False)
    if STATE in ("arsen_v2", "arsen_v1"):
        spec[n] = {"what": f"Arsen {STATE[-2:]} {n} (his code unchanged, V2 cutoff; full refit for test)",
                   "fold": [[f"out/{STATE}/predictions/{n}_valid.npy".replace("{", "{{"), 1]], "test": f"out/{STATE}/test/{n}.csv",
                   "folds_available": ["V2"]}
    print(n, summary.get(n) if isinstance(summary, dict) else None, "test mean", round(float(p.mean()), 5))
if STATE in ("arsen_v2", "arsen_v1"):
    (ROOT / "work/merge/legs.json").write_text(json.dumps(spec, indent=1))
print("done:", OUT)
