"""Arsen Zakaryan's v1 eight-model pipeline (MIT, others/arsen123/row-local-modules/; his public 0.83537), run UNCHANGED on
our V2 fold, plus his own full-train refits for test predictions. Siddhant 2026-11-25 02:35: "train them ... get us a higher
public LB". Sibling of arsen_modal.py (v2); same wrapper, v1 scripts and step list (his reproduce_tabm.py).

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

APP_NAME = "arsen-v1"
_HERE = Path(__file__).resolve()          # local: repo/work/arsen_port/arsen_modal.py; container: /root/arsen_modal.py
SRC = (_HERE.parents[2] / "others/arsen123/row-local-modules") if len(_HERE.parents) > 2 else Path("/arsen")
app = modal.App(APP_NAME)
vol = modal.Volume.from_name("tf-sharechat")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("numpy==1.26.4", "pandas==2.2.3", "pyarrow==19.0.1", "xgboost==2.1.4", "scikit-learn==1.6.1",
                      "torch==2.5.1", "tabm==0.0.3", "rtdl-num-embeddings==0.0.12", "catboost==1.2.8", "scipy==1.15.2")
         .add_local_dir(str(SRC), "/arsen"))

V2_CUT = "2026-10-28 04:47:06.843"
TREES = [("train.py", ["--name", "corrected_d5", "--block", "rich", "--depth", "5", "--lr", ".03", "--rounds", "1800", "--nodate"]),
         ("train.py", ["--name", "corrected_d8", "--block", "rich", "--depth", "8", "--lr", ".025", "--rounds", "1500", "--nodate", "--colsample", ".45"]),
         ("cat_train.py", ["--name", "corrected_cat", "--block", "rich", "--depth", "7", "--lr", ".04"])]
NEURAL = [["--name", "tabm_ple", "--ple", "--epochs", "16"],
          ["--name", "tabm_ple32", "--ple", "--k", "32", "--width", "384", "--dropout", ".25", "--wd", ".03", "--lr", ".0007", "--epochs", "18"],
          ["--name", "tabm_rawple", "--block", "raw", "--ple", "--no-activation", "--embedding-dim", "8", "--k", "16", "--width", "384", "--dropout", ".3", "--wd", ".03", "--lr", ".0007", "--epochs", "18", "--seed", "17"],
          ["--name", "tabm_raw42", "--block", "raw", "--ple", "--no-activation", "--embedding-dim", "8", "--k", "16", "--width", "384", "--dropout", ".3", "--wd", ".03", "--lr", ".0007", "--epochs", "18", "--seed", "42"],
          ["--name", "tabm_raw48", "--block", "raw", "--ple", "--bins", "48", "--no-activation", "--embedding-dim", "8", "--k", "16", "--width", "384", "--dropout", ".3", "--wd", ".05", "--lr", ".0005", "--epochs", "18", "--seed", "2026"]]


def steps(cut, smoke):
    out = []
    for script, args in TREES:
        n = args[1]; a = args + ["--cutoff", cut] + (["--rounds", "60"] if smoke and script == "train.py" else [])
        out += [(n, script, a, f"artifacts/{n}_validation.json"), (n + "_full", script, a + ["--full"], f"predictions/{n}_test.npy")]
    for args in NEURAL:
        n = args[1]; a = args + ["--cutoff", cut] + (["--epochs", "2"] if smoke else [])
        out += [(n, "tabm_train.py", a, f"artifacts/{n}_validation.json"),
                (n + "_verify_valid", "verify_tabm.py", [n, "valid"], f"artifacts/{n}_valid_verification.json"),
                (n + "_full", "tabm_train.py", a + ["--full"], f"predictions/{n}_test.npy"),
                (n + "_verify_full", "verify_tabm.py", [n, "full"], f"artifacts/{n}_full_verification.json")]
    order = ["corrected_d5", "tabm_ple", "tabm_ple32", "corrected_cat", "corrected_d8", "tabm_rawple", "tabm_raw42", "tabm_raw48"]
    return sorted(out, key=lambda st: order.index(next(n for n in order if st[0] == n or st[0].startswith(n + "_"))))   # stable: valid, verify, full per model


def _sync(src, dst, dirs):
    for d in dirs:
        if (src / d).exists(): shutil.copytree(src / d, dst / d, dirs_exist_ok=True)


@app.function(image=image, gpu=["L40S", "A100-80GB", "H100"], cpu=8, memory=98304, timeout=6 * 3600,
              volumes={"/vol": vol}, retries=modal.Retries(max_retries=2, initial_delay=10.0))
def run_all(smoke: bool = False, only: list = None):
    # NOTE: v1 shares the v2 state folder (a rename missed this line on 2026-11-25); v1 and v2 file names never collide,
    # and v1 reuses the identical feature cache. v1 outputs live in tf-sharechat:/arsen_v2 (fetch with ARSEN_VOLDIR=arsen_v2).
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
    if only: plan = [st for st in plan if st[0] == "features" or any(st[0] == n or st[0].startswith(n + "_") for n in only)]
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
