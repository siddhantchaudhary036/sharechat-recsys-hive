"""Arsen Zakaryan's v2 five-model pipeline (MIT, others/arsen123/modules-v2-20261124/extracted/), run UNCHANGED on our
V2 fold, plus his own full-train refits for test predictions. Siddhant 2026-11-25: "Run all of arsens models on V2 only".

The only thing we add is `--cutoff 2026-10-28 04:47:06.843` (= exactly 1,150,000 fit rows, our V2) on each training
call; his scripts expose that flag. row_features.py runs as published (its category maps stay frozen at his
2026-10-27 18:00 cutoff: categories first seen after that are missing in fit, valid and test alike: a handicap, no leak).
Step order and arguments are his reproduce_mini.py. One container runs every step serially; after each step the
outputs are copied to the volume (tf-sharechat:/arsen_v2) and committed, so a restarted container skips finished steps.

Deploy + launch (from work/arsen_port/), profile modal-acct-k:
  modal deploy arsen_modal.py
  python -c "import modal; modal.Function.from_name('arsen-v2', 'run_all').spawn(False)"   # smoke=True for the tiny test
"""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import modal

APP_NAME = "arsen-v2"
_HERE = Path(__file__).resolve()          # local: repo/work/arsen_port/arsen_modal.py; container: /root/arsen_modal.py
SRC = (_HERE.parents[2] / "others/arsen123/modules-v2-20261124/extracted") if len(_HERE.parents) > 2 else Path("/arsen")
app = modal.App(APP_NAME)
vol = modal.Volume.from_name("tf-sharechat")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("numpy==1.26.4", "pandas==2.2.3", "pyarrow==19.0.1", "xgboost==2.1.4", "scikit-learn==1.6.1",
                      "torch==2.5.1", "tabm==0.0.3", "rtdl-num-embeddings==0.0.12", "joblib", "lightgbm==4.6.0")
         .add_local_dir(str(SRC), "/arsen"))

V2_CUT = "2026-10-28 04:47:06.843"
D3 = ["--name", "d3_101", "--block", "rich", "--nodate", "--depth", "3", "--lr", ".025", "--colsample", ".8", "--mcw", "20",
      "--seed", "101", "--rounds", "3500"]
LGB = ["--name", "lgb31ord", "--leaves", "31", "--ordinal"]
MINI = []
RAW = ["--name", "miniraw101", "--block", "raw", "--bins", "16", "--normalization", "quantile", "--k", "16", "--width", "256"]
TOP = ["--name", "minitop250", "--top", "250", "--bins", "32", "--k", "32", "--width", "256", "--dropout", ".25", "--wd", ".03"]


def steps(cut, smoke):
    quick = {"train.py": ["--rounds", "60"], "train_lgb.py": ["--rounds", "60"], "train_mini.py": ["--epochs", "2"]} if smoke else {}
    out = []
    for script, args, name in (("train.py", D3, "d3_101"), ("train_lgb.py", LGB, "lgb31ord"), ("train_mini.py", MINI, "mini101"),
                               ("train_mini.py", RAW, "miniraw101"), ("train_mini.py", TOP, "minitop250")):
        a = args + ["--cutoff", cut] + quick.get(script, [])
        out.append((name, script, a, f"artifacts/{name}_validation.json"))
        out.append((name + "_full", script, a + ["--full"], f"predictions/{name}_test.npy"))
    return out


def _sync(src, dst, dirs):
    for d in dirs:
        if (src / d).exists(): shutil.copytree(src / d, dst / d, dirs_exist_ok=True)


@app.function(image=image, gpu=["L40S", "A100-80GB", "H100"], cpu=8, memory=98304, timeout=6 * 3600,
              volumes={"/vol": vol}, retries=modal.Retries(max_retries=2, initial_delay=10.0))
def run_all(smoke: bool = False):
    state = Path("/vol/arsen_v2_smoke2" if smoke else "/vol/arsen_v2"); state.mkdir(parents=True, exist_ok=True)
    (state / "logs").mkdir(exist_ok=True)
    w = Path(f"/root/w_{state.name}")             # fresh per call: a warm container keeps /root from an earlier call
    shutil.rmtree(w, ignore_errors=True); w.mkdir(parents=True); os.chdir(w)
    for f in Path("/arsen").glob("*.py"): shutil.copy(f, w / f.name)
    vol.reload(); _sync(state, w, ["cache", "models", "artifacts", "predictions"])      # resume
    data, cut = "/vol/raw", V2_CUT
    if smoke:                                                    # tiny copy of the data: 1/25 of train, 1/100 of test
        import pyarrow.parquet as pq
        data = "/root/smoke"; Path(data).mkdir(exist_ok=True)
        import numpy as np                                       # every 25th row: the smoke valid window spans > 12h
        tr = pq.read_table("/vol/raw/train.parquet"); tr = tr.take(np.arange(0, tr.num_rows, 25)); pq.write_table(tr, f"{data}/train.parquet")
        te = pq.read_table("/vol/raw/test.parquet"); pq.write_table(te.take(np.arange(0, te.num_rows, 100)), f"{data}/test.parquet")
        cut = "2026-10-27 18:00:00.000"
    plan = [("features", "row_features.py", ["--data", data, "--out", "cache"], "cache/schema.json")] + steps(cut, smoke)
    t_all = time.time(); summary = json.loads((state / "summary.json").read_text()) if (state / "summary.json").exists() else {}
    for name, script, args, marker in plan:
        if (w / marker).exists():
            print(f"skip {name} (done)", flush=True); continue
        t = time.time(); print(f"=== {name}: python {script} {' '.join(args)}", flush=True)
        with open(state / "logs" / f"{name}.log", "w") as log:
            p = subprocess.Popen([sys.executable, "-u", script, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout: print(line, end="", flush=True); log.write(line); log.flush()
            rc = p.wait()
        vol.commit()
        if rc != 0: raise RuntimeError(f"{name} failed rc={rc}")
        _sync(w, state, ["models", "artifacts", "predictions"] + (["cache"] if name == "features" else []))
        summary[name] = dict(minutes=round((time.time() - t) / 60, 1))
        if (w / f"artifacts/{name}_validation.json").exists():
            v = json.loads((w / f"artifacts/{name}_validation.json").read_text())
            summary[name].update(auc=v.get("auc"), half_auc=v.get("half_auc"), rounds=v.get("rounds"), epochs=v.get("epochs"))
        (state / "summary.json").write_text(json.dumps(summary, indent=1)); vol.commit()
        print(f"--- {name} done in {summary[name]['minutes']} min {summary[name]}", flush=True)
    print(f"ALL DONE in {(time.time() - t_all) / 60:.1f} min", flush=True)
    return summary
