"""nn_mini path (Claude Code, 2026-11-25 22:50): Arsen's TabM-mini top-k recipe (minitop250, MIT, copied into this
folder from others/arsen123/modules-v2-20261124/extracted/) taken deep, one lever per arm.

Changes vs his code: train_mini.py/tabm_experiment.py gain --recency-hours/--recency-lr-mult (1 extra epoch on the last
H h of the fit window at lr/10, from the best weights; base AND fine-tuned preds saved, so each run reads lever 4 too).
Everything else is his: tabm-mini, k 32, 3 blocks, width 256, dropout .25, wd .03, PLE 32 bins, log norm, batch 1024,
lr 1e-3 x .8^(epoch-3), best V2 epoch reused for --full. feature57-59 are already dropped by his trainer (lever 2 = base).

Feature cache + d3_101_valid.ubj (gain source for --top) read-only from tf-sharechat:/arsen_v2 (same as the minitop250
seed runs). One container per arm; seeds serial inside; every step synced + committed to /nn_mini/<arm>/; a restarted
container skips finished steps (marker files).

  cd work/nn_mini; modal deploy nn_mini_modal.py            (profile modal-acct-k)
  python -c "import modal; f=modal.Function.from_name('nn-mini','run_arm'); f.spawn('k150',[202,303],True)"
"""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import modal

app = modal.App("nn-mini")
vol = modal.Volume.from_name("tf-sharechat")
HERE = Path(__file__).resolve().parent
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("numpy==1.26.4", "pandas==2.2.3", "pyarrow==19.0.1", "xgboost==2.1.4", "scikit-learn==1.6.1",
                      "torch==2.5.1", "tabm==0.0.3", "rtdl-num-embeddings==0.0.12", "joblib")
         .add_local_file(str(HERE / "train_mini.py"), "/nnmini/train_mini.py")
         .add_local_file(str(HERE / "tabm_experiment.py"), "/nnmini/tabm_experiment.py"))

V2_CUT = "2026-10-28 04:47:06.843"
BASE = ["--bins", "32", "--k", "32", "--width", "256", "--dropout", ".25", "--wd", ".03", "--recency-hours", "24"]
ARMS = {"k250": ["--top", "250"], "k150": ["--top", "150"], "k400": ["--top", "400"],
        "k250e25": ["--top", "250", "--epochs", "25"], "k400e25": ["--top", "400", "--epochs", "25"]}   # 22:59: 15-epoch cap binds
ARMS["k250t4"] = ["--top", "250", "--tree-mid", "1e-4"]; ARMS["k250t5"] = ["--top", "250", "--tree-mid", "1e-5"]   # 23:32 PLE-T
ARMS["k250f54x3"] = ["--top", "250", "--repeat-col", "feature54", "--repeat-n", "3"]                  # 23:10 Siddhant


def _sync(src, dst, dirs):
    for d in dirs:
        if (src / d).exists(): shutil.copytree(src / d, dst / d, dirs_exist_ok=True)


@app.function(image=image, gpu=["H100", "A100-80GB", "L40S"], cpu=8, memory=98304, timeout=3 * 3600, volumes={"/vol": vol},
              retries=modal.Retries(max_retries=2, initial_delay=10.0))
def run_arm(arm: str, seeds: list, full: bool = True):
    src, state = Path("/vol/arsen_v2"), Path(f"/vol/nn_mini/{arm}")
    (state / "logs").mkdir(parents=True, exist_ok=True)
    w = Path(f"/root/w_{arm}"); shutil.rmtree(w, ignore_errors=True); w.mkdir(parents=True); os.chdir(w)
    for f in Path("/nnmini").glob("*.py"): shutil.copy(f, w / f.name)
    vol.reload(); _sync(src, w, ["cache"])
    for d in ("models", "artifacts", "predictions"): (w / d).mkdir(exist_ok=True)
    shutil.copy(src / "models/d3_101_valid.ubj", w / "models/d3_101_valid.ubj")
    _sync(state, w, ["models", "artifacts", "predictions"])                                   # resume
    summary = json.loads((state / "summary.json").read_text()) if (state / "summary.json").exists() else {}
    for s in seeds:
        name = f"mini_{arm}_s{s}"
        steps = [(name, [], f"artifacts/{name}_validation.json")]
        if full: steps.append((name + "_full", ["--full"], f"predictions/{name}_test.npy"))
        for tag, extra, marker in steps:
            if (w / marker).exists(): print("skip", tag, flush=True); continue
            a = BASE + ARMS[arm] + ["--name", name, "--seed", str(s), "--cutoff", V2_CUT] + extra
            t = time.time(); print(f"=== {tag}: python train_mini.py {' '.join(a)}", flush=True)
            with open(state / "logs" / f"{tag}.log", "w") as log:
                p = subprocess.Popen([sys.executable, "-u", "train_mini.py", *a], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                for line in p.stdout: print(line, end="", flush=True); log.write(line); log.flush()
                rc = p.wait()
            if rc != 0: vol.commit(); raise RuntimeError(f"{tag} failed rc={rc}")
            _sync(w, state, ["models", "artifacts", "predictions"])
            summary[tag] = dict(minutes=round((time.time() - t) / 60, 1))
            if not extra:
                v = json.loads((w / marker).read_text())
                summary[tag].update(auc=v.get("auc"), rec_auc=v.get("rec_auc"), half_auc=v.get("half_auc"), epochs=v.get("epochs"))
            (state / "summary.json").write_text(json.dumps(summary, indent=1)); vol.commit()
            print(f"--- {tag} {summary[tag]}", flush=True)
    return summary
