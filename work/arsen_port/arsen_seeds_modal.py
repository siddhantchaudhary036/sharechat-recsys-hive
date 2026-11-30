"""Idea 6 (ai-deep-research, Siddhant 2026-11-25 16:45 "test em now and fast"; one-GPU rule lifted by him 16:50):
extra seeds for Arsen's single-seed v2 models, his scripts UNCHANGED (only --name/--seed/--cutoff passed), V2 cut +
full refit for test. One container per model (parallel spawns allowed now); each container does its seeds serially.

Inputs reused read-only from tf-sharechat:/arsen_v2 (feature cache + models/d3_101_valid.ubj, which minitop250's
--top 250 selection reads: same selected columns as his seed-101 run). Outputs go to /arsen_v2_seeds/<model>/ and are
committed after every step; a restarted container skips steps whose marker file exists (checkpoint per unit).

  modal deploy arsen_seeds_modal.py          (profile modal-acct-k)
  python -c "import modal; f=modal.Function.from_name('arsen-v2-seeds','run_model'); [f.spawn(m,[202,303]) for m in ('minitop250','mini101','d3_101','miniraw101')]"
"""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import modal

from arsen_modal import image, vol, D3, MINI, RAW, TOP, V2_CUT, _sync

app = modal.App("arsen-v2-seeds")
ARGS = {"d3_101": ("train.py", D3), "mini101": ("train_mini.py", MINI), "miniraw101": ("train_mini.py", RAW),
        "minitop250": ("train_mini.py", TOP)}


@app.function(image=image.add_local_python_source("arsen_modal"),
              gpu=["L40S", "A100-80GB", "H100"], cpu=8, memory=98304, timeout=3 * 3600, volumes={"/vol": vol},
              retries=modal.Retries(max_retries=2, initial_delay=10.0))
def run_model(model: str, seeds: list):
    src, state = Path("/vol/arsen_v2"), Path(f"/vol/arsen_v2_seeds/{model}")
    (state / "logs").mkdir(parents=True, exist_ok=True)
    w = Path(f"/root/w_{model}"); shutil.rmtree(w, ignore_errors=True); w.mkdir(parents=True); os.chdir(w)
    for f in Path("/arsen").glob("*.py"): shutil.copy(f, w / f.name)
    vol.reload(); _sync(src, w, ["cache"])
    (w / "models").mkdir(exist_ok=True); (w / "artifacts").mkdir(exist_ok=True); (w / "predictions").mkdir(exist_ok=True)
    shutil.copy(src / "models/d3_101_valid.ubj", w / "models/d3_101_valid.ubj")
    _sync(state, w, ["models", "artifacts", "predictions"])                                   # resume
    script, base = ARGS[model]; summary = {}
    if (state / "summary.json").exists(): summary = json.loads((state / "summary.json").read_text())
    for s in seeds:
        name = f"{model}_s{s}"
        for tag, extra, marker in ((name, [], f"artifacts/{name}_validation.json"), (name + "_full", ["--full"], f"predictions/{name}_test.npy")):
            if (w / marker).exists(): print("skip", tag, flush=True); continue
            a = base + ["--name", name, "--seed", str(s), "--cutoff", V2_CUT] + extra
            t = time.time(); print(f"=== {tag}: python {script} {' '.join(a)}", flush=True)
            with open(state / "logs" / f"{tag}.log", "w") as log:
                p = subprocess.Popen([sys.executable, "-u", script, *a], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                for line in p.stdout: print(line, end="", flush=True); log.write(line); log.flush()
                rc = p.wait()
            if rc != 0: vol.commit(); raise RuntimeError(f"{tag} failed rc={rc}")
            _sync(w, state, ["models", "artifacts", "predictions"])
            summary[tag] = dict(minutes=round((time.time() - t) / 60, 1))
            if not extra:
                v = json.loads((w / marker).read_text())
                summary[tag].update(auc=v.get("auc"), half_auc=v.get("half_auc"), rounds=v.get("rounds"), epochs=v.get("epochs"))
            (state / "summary.json").write_text(json.dumps(summary, indent=1)); vol.commit()
            print(f"--- {tag} {summary[tag]}", flush=True)
    return summary
